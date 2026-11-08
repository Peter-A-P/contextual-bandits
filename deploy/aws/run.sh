#!/usr/bin/env bash
# A fairshare command on the rented machine, with ~/.fairshare.env loaded if it is there:
#   run.sh data fetch hillstrom
set -euo pipefail
. "$(dirname "$0")/common.sh"
args=$(printf '%q ' "$@")
on "cd ~/fairshare && if [ -f ~/.fairshare.env ]; then set -a; . ~/.fairshare.env; set +a; fi && .venv/bin/fairshare $args"
