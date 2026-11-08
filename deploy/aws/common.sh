# Sourced by every script here. One project tag, one region, one named profile with only the
# rights in iam-policy.json (iam-user.sh makes it); the account's root login is never used to
# launch.
export AWS_PROFILE=${AWS_PROFILE:-fairshare}
export AWS_REGION=ca-central-1
export MSYS_NO_PATHCONV=1  # Git Bash would rewrite /aws/service/... and /home/... as paths
NAME=fairshare-cpu
TAG="Key=project,Value=fairshare"
KEY=${KEY:-$HOME/.ssh/fairshare_cpu}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# pwd -W gives C:/... in Git Bash: git.exe cannot read /c/... with path conversion off.
REPO=$(cd "$HERE/../.." && (pwd -W 2>/dev/null || pwd))

# The instance's id and public address, looked up by tag every time: the address changes
# whenever the instance stops and starts.
instance_id() {
  aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" \
    Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'Reservations[0].Instances[0].InstanceId' --output text
}
host() {
  local ip
  ip=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" \
    Name=instance-state-name,Values=running \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  if [ "$ip" = "None" ]; then
    echo "no running $NAME" >&2
    return 1
  fi
  echo "$ip"
}
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new
  -o "UserKnownHostsFile=$HOME/.ssh/known_hosts_fairshare" -o ConnectTimeout=10)
on() { ssh "${SSH_OPTS[@]}" "ubuntu@$(host)" "$@"; }
