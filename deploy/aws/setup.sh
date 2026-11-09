#!/usr/bin/env bash
# After provision.sh (it calls this): waits for cloud-init, copies the committed tree at HEAD
# (git archive, so nothing ignored travels: no .env, no data, no private notes), installs the
# CPU extras, and starts the watchdog as a service that comes back on every boot. Run it again
# after any commit the machine needs.
set -euo pipefail
. "$(dirname "$0")/common.sh"

for _ in $(seq 1 60); do
  if on true 2>/dev/null; then break; fi
  sleep 5
done
on 'cloud-init status --wait >/dev/null; mkdir -p ~/fairshare ~/fairshare-data'
git -C "$REPO" archive --format=tar HEAD | on 'tar -x -C ~/fairshare'
git -C "$REPO" rev-parse HEAD | on 'cat > ~/fairshare/COMMIT'
on 'echo FAIRSHARE_DATA=/home/ubuntu/fairshare-data > ~/.fairshare.env'
on 'cd ~/fairshare && ~/.local/bin/uv sync --frozen --extra policies --extra sweep --extra online -q'
on 'sudo tee /etc/systemd/system/fairshare-watchdog.service >/dev/null' < "$HERE/fairshare-watchdog.service"
on 'sudo systemctl daemon-reload && sudo systemctl enable -q fairshare-watchdog.service && sudo systemctl restart fairshare-watchdog.service'
on 'systemctl is-active fairshare-watchdog.service fairshare-lifetime.service; nproc; free -g | sed -n 2p'
echo "ready: $(git -C "$REPO" rev-parse --short HEAD) on $(host)"
