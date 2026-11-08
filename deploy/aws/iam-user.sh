#!/usr/bin/env bash
# Run once, with the account's own login (`aws login`): makes the IAM user `fairshare` with only
# the rights in iam-policy.json (EC2 in ca-central-1, stop, start and terminate only what is
# tagged project=fairshare, and this project's budget) and stores its access key as the local
# profile `fairshare`. The key goes straight into ~/.aws/credentials and is never printed. The
# same pattern as project 19's `lede`. To remove it all:
#   aws iam list-access-keys --user-name fairshare, then delete-access-key for each,
#   aws iam delete-user-policy --user-name fairshare --policy-name fairshare,
#   aws iam delete-user --user-name fairshare
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export AWS_PROFILE=${ROOT_PROFILE:-default}
export MSYS_NO_PATHCONV=1
POLICY="$(cygpath -m "$HERE" 2>/dev/null || echo "$HERE")/iam-policy.json"
USER_NAME=fairshare

aws iam get-user --user-name "$USER_NAME" >/dev/null 2>&1 \
  || aws iam create-user --user-name "$USER_NAME" --tags Key=project,Value=fairshare >/dev/null
aws iam put-user-policy --user-name "$USER_NAME" --policy-name "$USER_NAME" \
  --policy-document "file://$POLICY"
# A profile missing either half is remade from a fresh key, parsed from JSON (text output read
# through a process substitution in Git Bash lost the secret in project 19), and any key the
# profile cannot use is deleted.
if ! aws configure get aws_secret_access_key --profile "$USER_NAME" >/dev/null 2>&1; then
  for old in $(aws iam list-access-keys --user-name "$USER_NAME" \
      --query 'AccessKeyMetadata[].AccessKeyId' --output text); do
    aws iam delete-access-key --user-name "$USER_NAME" --access-key-id "$old"
  done
  KEYJSON=$(aws iam create-access-key --user-name "$USER_NAME" --output json)
  KID=$(printf '%s' "$KEYJSON" | python -c "import json,sys; print(json.load(sys.stdin)['AccessKey']['AccessKeyId'])")
  SECRET=$(printf '%s' "$KEYJSON" | python -c "import json,sys; print(json.load(sys.stdin)['AccessKey']['SecretAccessKey'])")
  unset KEYJSON
  [ ${#SECRET} -ge 30 ] || { echo "no secret in the new key; nothing stored" >&2; exit 1; }
  aws configure set aws_access_key_id "${KID%$'\r'}" --profile "$USER_NAME"
  aws configure set aws_secret_access_key "${SECRET%$'\r'}" --profile "$USER_NAME"
  aws configure set region ca-central-1 --profile "$USER_NAME"
  unset SECRET
fi
AWS_PROFILE=$USER_NAME aws sts get-caller-identity --query Arn --output text
echo "profile $USER_NAME ready"
