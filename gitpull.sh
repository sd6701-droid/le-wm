#!/bin/bash
# Pull the current branch, replaying local commits on top of the remote ones.
# Uncommitted changes are stashed during the pull and restored afterwards.
# Usage: ./gitpull.sh

set -euo pipefail

cd "$(dirname "$0")"

git pull --rebase --autostash origin "$(git branch --show-current)"
git log --oneline -3
