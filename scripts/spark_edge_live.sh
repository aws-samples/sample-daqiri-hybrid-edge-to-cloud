#!/usr/bin/env bash
# Live edge run on the DGX Spark: emulator -> real DAQIRI UDP RX (127.0.0.1)
# -> edge gate on the GB10 -> escalations over the WAN to the EC2 receiver.
# Run INSIDE the daqiri:torch container:
#
#   docker run --rm --gpus all --network=host \
#     -e PYTHONPATH=/opt/daqiri/lib/python:/work -v ~/daqiri-work/poc:/work \
#     daqiri:torch bash /work/scripts/spark_edge_live.sh <run-name> <cloud-host> [fresh]
#
# "fresh" wipes the applied model so the edge pulls the cloud's current model
# first (use for run 1). Run 2 omits it and also pulls first, picking up the
# model the outer loop published after run 1.
set -euo pipefail
cd /work
RUN=${1:?run name}
CLOUD_HOST=${2:?cloud host}
FRESH=${3:-}
PORT=${CLOUD_PORT:-9000}
WINDOWS=${WINDOWS:-40}
SEED=${SEED:-7}
MODEL_DIR=/work/model_live
OUT=/work/out/$RUN
mkdir -p "$OUT"
rm -f "$OUT/ready"
if [ "$FRESH" = "fresh" ]; then rm -rf "$MODEL_DIR"; fi

python3 instrument/udp_emitter.py --labels-only --labels-out "$OUT/labels.json" \
  --windows "$WINDOWS" --seed "$SEED"

# GATE_ENGINE=decider runs Strands Decider 2B as the gate; it needs the decider
# venv's python (PY=/work/decider-venv/bin/python) and HF_HOME for cached weights.
"${PY:-python3}" -m edge.edge_loop --gate-engine "${GATE_ENGINE:-cnn}" \
  --source daqiri --daqiri-config configs/daqiri_spark_udp.yaml \
  --labels "$OUT/labels.json" --ready-file "$OUT/ready" --model-dir "$MODEL_DIR" \
  --pull-first --cloud-host "$CLOUD_HOST" --cloud-port "$PORT" --run-id "$RUN" \
  --windows "$WINDOWS" --seed "$SEED" --out-dir "$OUT" > "$OUT/edge.log" 2>&1 &
EDGE=$!

python3 instrument/udp_emitter.py --labels-out "$OUT/labels.json" --wait-for-file "$OUT/ready" \
  --windows "$WINDOWS" --seed "$SEED" > "$OUT/emitter.log" 2>&1

set +e
wait "$EDGE"; RC=$?
set -e
echo "edge exit=$RC"
cat "$OUT/emitter.log"
tail -n 40 "$OUT/edge.log"
exit "$RC"
