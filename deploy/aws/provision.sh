#!/usr/bin/env bash
# The rented CPU machine: one spot instance of the 32 vCPU compute-optimised class, in
# ca-central-1 (PLAN.md sections 2.7 and 7). Spot prices read 2026-11-07 with the CLI:
# c6a.8xlarge US$0.45 to 0.52 an hour, c6i.8xlarge US$0.48 to 0.52, c7i-flex.8xlarge US$0.48 to
# 0.56. Every timing reported names the type it ran on.
#
#   provision.sh          launch (or reuse) the machine, set the budget, then run setup.sh
#   provision.sh start    start it again after the watchdog or the lifetime cap stopped it
#   provision.sh stop     stop it now
#
# Spend controls, in the order they bite:
#   1. The watchdog powers it off after thirty minutes under half a core (setup.sh).
#   2. fairshare-lifetime.service powers it off 12 hours after every boot (cloud-init.yaml).
#   3. Spot price capped at MAX_PRICE_USD: above it AWS interrupts rather than charges more.
#   4. A budget on this machine's spot and disk usage emails at 50, 80 and 100 percent of US$30
#      a month (CA$40 at 1.35), the cap set on 2026-11-07.
# Powering off stops the instance (shutdown behaviour "stop", persistent request, interruption
# behaviour "stop"): stopped, it bills only its disk, about US$0.18 a day for 64 GB of gp3.
#
# Access: SSH key only, from this desktop's address, IMDSv2 only, no instance role.
set -euo pipefail
. "$(dirname "$0")/common.sh"

MODE=${1:-launch}
if [ "$MODE" = start ]; then
  ID=$(instance_id)
  aws ec2 start-instances --instance-ids "$ID" >/dev/null
  aws ec2 wait instance-running --instance-ids "$ID"
  host
  exit 0
elif [ "$MODE" = stop ]; then
  aws ec2 stop-instances --instance-ids "$(instance_id)" >/dev/null
  echo stopping
  exit 0
elif [ "$MODE" != launch ]; then
  echo "usage: provision.sh [start|stop]" >&2
  exit 2
fi

TYPES=${TYPES:-c6a.8xlarge c6i.8xlarge c7i-flex.8xlarge}
MAX_PRICE_USD=${MAX_PRICE_USD:-0.60}
VOLUME_GB=${VOLUME_GB:-64}
MY_IP=${MY_IP:-$(curl -s https://checkip.amazonaws.com | tr -d '[:space:]')}
EMAIL=${EMAIL:?set EMAIL to the address the budget alerts go to}

[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C fairshare-cpu -f "$KEY"
PUB="$(cygpath -m "$KEY.pub" 2>/dev/null || echo "$KEY.pub")"
aws ec2 describe-key-pairs --key-names "$NAME" >/dev/null 2>&1 \
  || aws ec2 import-key-pair --key-name "$NAME" --public-key-material "fileb://$PUB" \
       --tag-specifications "ResourceType=key-pair,Tags=[{$TAG}]" >/dev/null

VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$NAME" "Name=vpc-id,Values=$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name "$NAME" --vpc-id "$VPC" \
    --description "SSH from the build desktop only" \
    --tag-specifications "ResourceType=security-group,Tags=[{$TAG}]" --query GroupId --output text)
fi
# The desktop's address changes between sessions; a rule for the current one is added each time
# (an existing identical rule makes this a no-op).
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 \
  --cidr "$MY_IP/32" >/dev/null 2>&1 || true

ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
# shellcheck disable=SC2086
USAGE=$(python -c "import json,sys; print(json.dumps(['CAN1-SpotUsage:'+t for t in sys.argv[1:]] + ['CAN1-EBS:VolumeUsage.gp3']))" $TYPES)
ALERTS=$(python -c "import json,sys; print(json.dumps([{'Notification':{'NotificationType':'ACTUAL','ComparisonOperator':'GREATER_THAN','Threshold':t,'ThresholdType':'PERCENTAGE'},'Subscribers':[{'SubscriptionType':'EMAIL','Address':sys.argv[1]}]} for t in (50,80,100)]))" "$EMAIL")
aws budgets describe-budget --account-id "$ACCOUNT" --budget-name "$NAME" >/dev/null 2>&1 \
  || aws budgets create-budget --account-id "$ACCOUNT" \
    --budget "{\"BudgetName\":\"$NAME\",\"BudgetLimit\":{\"Amount\":\"30\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\",\"CostFilters\":{\"UsageType\":$USAGE}}" \
    --notifications-with-subscribers "$ALERTS"

ID=$(instance_id)
if [ "$ID" != "None" ]; then
  echo "reusing $ID" >&2
else
  AMI=$(aws ssm get-parameter \
    --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
    --query Parameter.Value --output text)
  USER_DATA="$(cygpath -m "$HERE" 2>/dev/null || echo "$HERE")/cloud-init.yaml"
  # Every (type, zone) under the cap, cheapest first; the first with capacity wins.
  # shellcheck disable=SC2086
  OFFERS=$(aws ec2 describe-spot-price-history --instance-types $TYPES --product-descriptions Linux/UNIX \
    --start-time "$(date -u +%FT%TZ)" \
    --query "sort_by(SpotPriceHistory[?to_number(SpotPrice) < \`$MAX_PRICE_USD\`], &SpotPrice)[].[InstanceType, AvailabilityZone, SpotPrice]" \
    --output text)
  ID=
  while read -r TYPE AZ PRICE; do
    [ -n "$TYPE" ] || continue
    SUBNET=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$VPC" "Name=availability-zone,Values=$AZ" \
      "Name=default-for-az,Values=true" --query 'Subnets[0].SubnetId' --output text </dev/null)
    echo "trying $TYPE in $AZ at US\$$PRICE" >&2
    ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$NAME" \
      --security-group-ids "$SG" --subnet-id "$SUBNET" --associate-public-ip-address \
      --instance-market-options "{\"MarketType\":\"spot\",\"SpotOptions\":{\"MaxPrice\":\"$MAX_PRICE_USD\",\"SpotInstanceType\":\"persistent\",\"InstanceInterruptionBehavior\":\"stop\"}}" \
      --instance-initiated-shutdown-behavior stop \
      --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
      --metadata-options HttpTokens=required,HttpEndpoint=enabled \
      --user-data "fileb://$USER_DATA" \
      --tag-specifications "ResourceType=instance,Tags=[{$TAG},{Key=Name,Value=$NAME}]" \
        "ResourceType=volume,Tags=[{$TAG}]" "ResourceType=spot-instances-request,Tags=[{$TAG}]" \
      --query 'Instances[0].InstanceId' --output text </dev/null) && break
  done <<< "$OFFERS"
  [ -n "$ID" ] || { echo "no capacity under US\$$MAX_PRICE_USD in any zone" >&2; exit 1; }
fi
aws ec2 wait instance-running --instance-ids "$ID"
aws ec2 describe-instances --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone,PublicIpAddress]' \
  --output text
"$HERE/setup.sh"
