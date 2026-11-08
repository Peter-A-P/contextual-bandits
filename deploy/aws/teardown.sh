#!/usr/bin/env bash
# At the end: cancel the spot request, terminate the instance (its disk goes with it), then
# remove the security group, the key pair and the budget. Pull what is to be kept first.
set -euo pipefail
. "$(dirname "$0")/common.sh"
REQS=$(aws ec2 describe-spot-instance-requests --filters Name=tag:project,Values=fairshare \
  --query 'SpotInstanceRequests[?State!=`cancelled`].SpotInstanceRequestId' --output text)
# shellcheck disable=SC2086
[ -n "$REQS" ] && aws ec2 cancel-spot-instance-requests --spot-instance-request-ids $REQS >/dev/null
IDS=$(aws ec2 describe-instances --filters Name=tag:project,Values=fairshare \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [ -n "$IDS" ]; then
  # shellcheck disable=SC2086
  aws ec2 terminate-instances --instance-ids $IDS >/dev/null
  # shellcheck disable=SC2086
  aws ec2 wait instance-terminated --instance-ids $IDS
fi
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$NAME" \
  --query 'SecurityGroups[0].GroupId' --output text)
[ "$SG" != "None" ] && aws ec2 delete-security-group --group-id "$SG"
aws ec2 delete-key-pair --key-name "$NAME" >/dev/null
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
aws budgets delete-budget --account-id "$ACCOUNT" --budget-name "$NAME" 2>/dev/null || true
aws ec2 describe-volumes --filters Name=tag:project,Values=fairshare --query 'Volumes[].VolumeId' --output text
echo "torn down (no volume ids above means no disk is left)"
