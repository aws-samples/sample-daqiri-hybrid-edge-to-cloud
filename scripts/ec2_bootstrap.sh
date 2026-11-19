#!/usr/bin/env bash
# EC2 receiver bootstrap for the DAQIRI closed-loop demo.
#
# Runs on the AWS Deep Learning AMI (Amazon Linux 2023, PyTorch preinstalled).
# Needs no internet and no pip: only boto3, numpy and torch from the DLAMI, plus
# the aws CLI and the instance role for S3.
#
#   sudo ./ec2_bootstrap.sh <bucket> <expected_sha256> [region] [port] [bind]
#
# 1. downloads s3://<bucket>/code/closed_loop_bundle.tgz
# 2. verifies its sha256 against <expected_sha256> (refuses to run on mismatch)
# 3. extracts to /opt/daqiri-poc
# 4. starts the receiver (--serve-forever --store boto3) under nohup, logs in
#    /var/log/daqiri-poc/.
#
# [bind] defaults to 127.0.0.1: in the default ingest_mode=ssm deployment the edge
# reaches the receiver only through an AWS Systems Manager port-forwarding session,
# which connects to localhost on the instance, so nothing listens on a network
# interface. Pass 0.0.0.0 only for the test-only ingest_mode=direct, where the
# security group (one operator CIDR, allowed_ingest_cidr) is the network boundary.
set -euo pipefail

BUCKET="${1:?usage: ec2_bootstrap.sh <bucket> <expected_sha256> [region] [port] [bind]}"
EXPECTED_SHA="${2:?expected sha256 of closed_loop_bundle.tgz required}"
REGION="${3:-us-west-2}"
PORT="${4:-9000}"
BIND="${5:-127.0.0.1}"
if [[ "$BIND" != "127.0.0.1" && "$BIND" != "0.0.0.0" ]]; then
  echo "bind must be 127.0.0.1 (ssm mode) or 0.0.0.0 (direct mode)" >&2
  exit 2
fi
APP_DIR=/opt/daqiri-poc
LOG_DIR=/var/log/daqiri-poc
TGZ_KEY="code/closed_loop_bundle.tgz"

if ! [[ "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]]; then
  echo "expected sha256 must be 64 lowercase hex chars" >&2
  exit 2
fi
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "port must be numeric, 1-65535" >&2
  exit 2
fi
# S3 bucket naming rules (lowercase, digits, dots, hyphens; 3-63 chars).
if ! [[ "$BUCKET" =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]]; then
  echo "bucket name is not a valid S3 bucket name" >&2
  exit 2
fi
if ! [[ "$REGION" =~ ^[a-z]{2}(-[a-z]+)+-[0-9]$ ]]; then
  echo "region must look like us-west-2" >&2
  exit 2
fi

# Pick the python that has torch. DLAMI layouts vary by release.
PY=""
for cand in /opt/pytorch/bin/python3 /opt/conda/envs/pytorch/bin/python3 \
            /opt/conda/bin/python3 /usr/local/bin/python3 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch, numpy, boto3" 2>/dev/null; then
    PY="$(command -v "$cand")"
    break
  fi
done
if [[ -z "$PY" ]]; then
  echo "no python with torch+numpy+boto3 found; falling back to python3" >&2
  PY="$(command -v python3)"
fi
echo "python: $PY"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || true

mkdir -p "$APP_DIR" "$LOG_DIR"
WORK="$(mktemp -d)"
trap '/bin/rm -f "$WORK/bundle.tgz"; rmdir "$WORK" 2>/dev/null || true' EXIT
aws s3 cp "s3://${BUCKET}/${TGZ_KEY}" "$WORK/bundle.tgz" --region "$REGION"

ACTUAL_SHA="$(sha256sum "$WORK/bundle.tgz" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "sha256 mismatch: expected $EXPECTED_SHA got $ACTUAL_SHA; refusing to run" >&2
  exit 3
fi
echo "sha256 verified: $ACTUAL_SHA"

# Reject archives with absolute paths or parent traversal before extracting.
if tar -tzf "$WORK/bundle.tgz" | grep -Eq '(^/|(^|/)\.\.(/|$))'; then
  echo "archive contains unsafe paths; refusing to extract" >&2
  exit 4
fi
tar -xzf "$WORK/bundle.tgz" -C "$APP_DIR" --no-same-owner
echo "$ACTUAL_SHA" > "$APP_DIR/BUNDLE_SHA256"

# Stop a previous receiver if one is running from this app dir.
if [[ -f "$LOG_DIR/receiver.pid" ]] && kill -0 "$(cat "$LOG_DIR/receiver.pid")" 2>/dev/null; then
  kill "$(cat "$LOG_DIR/receiver.pid")" || true
  sleep 1
fi

cd "$APP_DIR"
PYTHONPATH="$APP_DIR" nohup "$PY" -m receiver.receiver \
  --serve-forever --bind "$BIND" --port "$PORT" \
  --store boto3 --bucket "$BUCKET" --region "$REGION" --verbose \
  >>"$LOG_DIR/receiver.log" 2>&1 &
echo $! > "$LOG_DIR/receiver.pid"
sleep 2
if kill -0 "$(cat "$LOG_DIR/receiver.pid")" 2>/dev/null; then
  echo "receiver running pid $(cat "$LOG_DIR/receiver.pid") on $BIND:$PORT; log $LOG_DIR/receiver.log"
else
  echo "receiver failed to start; see $LOG_DIR/receiver.log" >&2
  tail -n 30 "$LOG_DIR/receiver.log" >&2 || true
  exit 5
fi

cat <<EOF
outer loop (run on this host):
  cd $APP_DIR && PYTHONPATH=$APP_DIR $PY -m cloud.outer_loop --store boto3 --bucket $BUCKET --region $REGION --bootstrap
  cd $APP_DIR && PYTHONPATH=$APP_DIR $PY -m cloud.outer_loop --store boto3 --bucket $BUCKET --region $REGION --run-ids <run_id> --live --epochs 15
EOF
