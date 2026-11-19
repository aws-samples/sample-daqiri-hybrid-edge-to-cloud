#!/usr/bin/env bash
# Edge smoke on the DGX Spark: emulator -> real DAQIRI UDP RX -> edge gate ->
# localhost fake cloud. Everything binds 127.0.0.1. Run INSIDE the container:
#
#   docker run --rm --gpus all --network=host \
#     -e PYTHONPATH=/opt/daqiri/lib/python:/work -v ~/daqiri-work/poc:/work \
#     daqiri:torch bash /work/scripts/spark_edge_smoke.sh <run-name> <offer-bundle>
#
# <offer-bundle>: bundle the fake cloud returns on MODEL_REQUEST (or "none").
# The fake cloud is NOT the real outer loop (no S3, no Claude, no training).
set -euo pipefail
cd /work
RUN=${1:-run1}
OFFER=${2:-none}
OUT=/work/out/$RUN
PORT=${CLOUD_PORT:-9100}
WINDOWS=${WINDOWS:-40}
SEED=${SEED:-7}
mkdir -p "$OUT"
rm -f "$OUT/ready"

python3 instrument/udp_emitter.py --labels-only --labels-out "$OUT/labels.json" \
  --windows "$WINDOWS" --seed "$SEED"

OFFER_ARGS=()
[ "$OFFER" != "none" ] && OFFER_ARGS=(--bundle "$OFFER")
python3 scripts/fake_cloud.py --port "$PORT" --connections 1 --log-dir "$OUT" \
  "${OFFER_ARGS[@]}" > "$OUT/fake_cloud.log" 2>&1 &
CLOUD=$!
sleep 1

python3 -m edge.edge_loop --source daqiri --daqiri-config configs/daqiri_spark_udp.yaml \
  --labels "$OUT/labels.json" --ready-file "$OUT/ready" --model-dir /work/model \
  --cloud-host 127.0.0.1 --cloud-port "$PORT" --run-id "$RUN-spark" \
  --windows "$WINDOWS" --seed "$SEED" --out-dir "$OUT" > "$OUT/edge.log" 2>&1 &
EDGE=$!

python3 instrument/udp_emitter.py --labels-out "$OUT/labels.json" --wait-for-file "$OUT/ready" \
  --windows "$WINDOWS" --seed "$SEED" > "$OUT/emitter.log" 2>&1

set +e
wait "$EDGE"; RC=$?
wait "$CLOUD"
set -e
echo "edge exit=$RC"
cat "$OUT/emitter.log"
cat "$OUT/fake_cloud.log"
tail -n 80 "$OUT/edge.log"
exit "$RC"
