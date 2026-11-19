#!/usr/bin/env bash
# Live end-to-end proof: synthetic producer -> edge reduce -> loopback socket
# -> receiver -> real S3 landing bucket.
#
# Credential handling is policy-clean: this script sets only the PROFILE NAME
# and the sandbox file LOCATIONS (never credential material). botocore inside
# the receiver resolves the profile itself, exactly as the aws CLI does.
#
# Usage: run_live_e2e.sh <bucket> [port] [windows]
set -euo pipefail

BUCKET="${1:?usage: run_live_e2e.sh <bucket> [port] [windows]}"
PORT="${2:-9060}"
WINDOWS="${3:-20}"

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/homebrew/bin/python3.12}"
RUN="live$(date +%s)"

# Profile name + file locations only. No credential values pass through here.
: "${AWS_PROFILE:?set AWS_PROFILE to the vended profile}"
: "${AWS_SHARED_CREDENTIALS_FILE:?set AWS_SHARED_CREDENTIALS_FILE to the sandbox creds path}"
: "${AWS_CONFIG_FILE:?set AWS_CONFIG_FILE to the sandbox config path}"
export AWS_REGION="${AWS_REGION:-us-west-2}"
export AWS_DEFAULT_REGION="$AWS_REGION"
export PYTHONPATH="$HERE/pylibs:$HERE"

echo "run_id=$RUN bucket=$BUCKET port=$PORT region=$AWS_REGION profile=$AWS_PROFILE"

"$PY" -m receiver.receiver --bucket "$BUCKET" --prefix runs --region "$AWS_REGION" \
    --bind 127.0.0.1 --port "$PORT" --run-id "$RUN" --sink cli --verbose > /tmp/daqiri_recv.log 2>&1 &
RECV_PID=$!

# Wait for the listener to bind.
sleep 2

set +e
"$PY" -m producer.producer --host 127.0.0.1 --port "$PORT" \
    --windows "$WINDOWS" --packets-per-window 64 --width 1024 --jitter 8 > /tmp/daqiri_prod.log 2>&1
PROD_RC=$?
wait "$RECV_PID"
RECV_RC=$?
set -e

echo "=== producer (rc=$PROD_RC) ==="
grep -E "sent " /tmp/daqiri_prod.log || tail -5 /tmp/daqiri_prod.log
echo "=== receiver (rc=$RECV_RC) ==="
grep -E "^run " /tmp/daqiri_recv.log || tail -5 /tmp/daqiri_recv.log

echo "RUN=$RUN"
