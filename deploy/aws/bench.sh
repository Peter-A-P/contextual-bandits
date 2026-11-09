#!/usr/bin/env bash
# The online loop's latency on the rented machine: Docker and compose installed if missing,
# Redis and the service up from the committed tree, the bench run from the host, then down.
#   bench.sh "c6a.4xlarge, ca-central-1a" 0.2589 2026-11-08 [concurrency] [decisions]
set -euo pipefail
. "$(dirname "$0")/common.sh"
machine=$1 price=$2 date=$3 conc=${4:-16} n=${5:-20000}
on 'command -v docker >/dev/null || (sudo apt-get update -q && sudo apt-get install -y -q docker.io docker-compose-v2 && sudo usermod -aG docker ubuntu)'
on 'cd ~/fairshare && sudo docker compose -f deploy/online/compose.yaml up -d --build --wait 2>&1 | tail -3'
on "cd ~/fairshare && set -a && . ~/.fairshare.env && set +a && .venv/bin/fairshare bench --machine '$machine' --price $price --price-date $date --concurrency $conc --n $n"
on 'cd ~/fairshare && sudo docker compose -f deploy/online/compose.yaml down'
