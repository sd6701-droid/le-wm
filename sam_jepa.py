

import torch
from torch import nn
from einops import rearrange
import torch.nn.functional as F

def detach_clone(v):
    return v.detach.clone()  if torch.is_tensor(v) else v
class JEPA(nn.Module):
    def __init__(
            self, 
            encoder,
            predictor,
            action_encoder,
            projector = None,
            pred_proj = None 
    ):
        
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encoder (self, info):
        """Encoder observations and action into embeddings"""

        pixels = info["pixels"].float() 

        b = pixels.size(0)

        pixels = rearrange(pixels, "b t ... -> (b t) ...") #flatten for encoding

        output = self.encoder(pixels, interpolate_pos_encodings=True)

        pixels_emb = output.last_hidden_state[:, 0] # cls token (note last )

        emb = self.projector(pixels_emb)

        info["emb"]  = rearrange(emb, "(b t) d -> b t d", b = b)


        if "action" in info: 
            info["act_emb"] = self.action_encoder(info["action"])

        return info
        

    def predictor(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """


        
        preds = self.predictor(emb, act_emb)
        preds = rearrange(preds, "b t d -> (b t) d")
        preds = self.pred_proj(preds)
        preds = rearrange(preds, "(b t) d -> b t d", b =emb.size(0))
        return preds


    ####################
    ## Inference only ##
    ####################


    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        # it should be self forcing right ?? 
        
        H = info["pixels"].size(2) # horizon

        B, S, T = action_sequence.shape[:3]

        act_0, act_future =  torch.split(action_sequence, [H, T - H], dim = 2)

        info["action"] = act_0

        n_steps = T - H

        # encoder initial actions 
        _init = {k :v[:, 0] for k, v in info.items() if torch.is_tensor(v) }
        _init = self.encoder(_init)
        emb = info["emb"] = info["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = { k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout 
        emb = rearrange(emb, "b s ... -> (b s) ..." ).clone()
        act = rearrange(act_0, "b s ... -> (b s) ..." )
        act_future = rearrange(act_future, "b s ... -> (b s) ..." )


        # roullout predictor must be a for loop whre the ouput previous step is 
        HS = history_size
        # append along with the input


        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]                # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]      
            pred_emb = self.predictor(emb_trunc, act_trunc)
            emb = torch.cat([emb, pred_emb],dim = 1) # (BS, T+1, D)

            next_act = act_future[:, t: t + 1, :] #(BS, 1, action_dim)
            act = torch.cat([act_emb, next_act], dim = 1)
        

        # predict the last state 
        act_emb = self.action_encoder(act)
        emb_trunc = emb[:, -HS:]
        act_trunc = act_emb[:, -HS:]
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:] #(BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)


        #unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ")
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """compute the cist between predicted embedding and goal embedding"""

        pred_emb = info_dict["predicted_emb"]
        goal_emb = info_dict["goal_emb"]


        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none"
        ).sum(dim=tuple(range(2, pred_emb.ndim))) #(B, S) sum across all dimensions right 

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state"""
    # this is teh function that used rollout nad cost and used in worl modelling to chech best suitable actions

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action")
        goal = self.encoder(goal)
        
        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)

        return cost

def run():
    




if __main__ == "__main__":
    run()
