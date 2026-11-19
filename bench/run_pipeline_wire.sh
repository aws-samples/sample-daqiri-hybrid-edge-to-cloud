#!/usr/bin/env bash
# Sweep our edge pipeline over the ConnectX-7 loopback cable on a DGX Spark.
#
# Run INSIDE a privileged DAQIRI + torch container, as root, with the DAQIRI repo
# mounted at /nv (for NVIDIA's netns setup script) and this repo at /work:
#
#   docker run --rm --privileged --network=host --gpus all \
#     -e PYTHONPATH=/opt/daqiri/lib/python:/work -e HF_HOME=/work/hf \
#     -v ~/daqiri-work/poc:/work -v ~/daqiri-work/daqiri-bench:/nv \
#     daqiri:torchbench bash /work/bench/run_pipeline_wire.sh
#
# Cells (override with env): INGEST_RATES, CNN_RATES, DECIDER_RATES, BATCH_RATES, OPT_RATES,
# FFT_RATES, FFT_GATE_RATES (Gb/s, 0 = unpaced), SECONDS_PER_CELL. FFT_STAGE_BENCH=1 (default)
# also records the compute-only FFT ceiling (bench/fft_stage_bench.py). See bench/FFT_STAGE.md. Results: /work/out/pipeline_wire/<ts>/results.jsonl
set -uo pipefail
cd /work
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=/work/out/pipeline_wire/$TS
mkdir -p "$OUT"
SECS=${SECONDS_PER_CELL:-15}
# An empty variable skips that group (note "-" not ":-": empty means skip, unset means default).
INGEST_RATES=${INGEST_RATES-"0.5 1 2 4 0"}
CNN_RATES=${CNN_RATES-"0.1 0.25 0.5 1 1.5 2 0"}
DECIDER_RATES=${DECIDER_RATES-"0.002 0.005 0.01"}
BATCH_RATES=${BATCH_RATES-"0.5 1 1.5 2 2.5 3 0"}  # single thread, batched compiled bf16 gate
OPT_RATES=${OPT_RATES-""}   # receive thread + batched gate: GIL-bound, kept for the record
OPT_FLAGS=${OPT_FLAGS-"--fast-gate --gate-batch 8 --pad-batch 8"}
FFT_RATES=${FFT_RATES-"0.5 1 2 4 0"}      # window image assembly + batched GPU FFT
FFT_GATE_RATES=${FFT_GATE_RATES-""}        # FFT then the batched CNN gate
FFT_FLAGS=${FFT_FLAGS-"--rx-backend daqiri --fft-device cuda --fft-batch 32"}
FFT_GATE_FLAGS=${FFT_GATE_FLAGS-"--fast-gate --pad-batch 8 --fft-batch 8"}
FFT_STAGE_BENCH=${FFT_STAGE_BENCH:-1}
DECIDER_PY=${DECIDER_PY:-/work/decider-venv/bin/python}
CLIENT_NS=dq_wire_client
SERVER_NS=dq_wire_server

for n in enp1s0f0np0 enp1s0f1np1 enP2p1s0f0np0 enP2p1s0f1np1; do
  echo 9000 > "/sys/class/net/$n/mtu"
done
/nv/scripts/setup_cabled_loopback_netns.sh --platform dgx-spark up > "$OUT/netns_up.log" 2>&1 || {
  echo "netns setup failed"; cat "$OUT/netns_up.log"; exit 1; }
trap '/nv/scripts/setup_cabled_loopback_netns.sh --platform dgx-spark down > "$OUT/netns_down.log" 2>&1' EXIT

cell() {  # cell <name> <rate> <py> <receiver args...>
  local name=$1 rate=$2 py=$3; shift 3
  local d="$OUT/$name-r$rate"; mkdir -p "$d"; rm -f "$d/ready"
  ip netns exec "$SERVER_NS" "$py" -m bench.pipeline_wire receiver --seconds "$SECS" \
      --out "$d/receiver.json" --ready-file "$d/ready" "$@" > "$d/receiver.log" 2>&1 &
  local rx=$!
  # Start the sender only once DAQIRI is up; give up at once if the receiver died.
  local waited=0
  while [ ! -f "$d/ready" ] && kill -0 "$rx" 2>/dev/null && [ "$waited" -lt 1800 ]; do
    sleep 0.1; waited=$((waited + 1))
  done
  if [ -f "$d/ready" ]; then
    ip netns exec "$CLIENT_NS" python3 -m bench.pipeline_wire sender --seconds "$SECS" \
        --rate-gbps "$rate" --out "$d/sender.json" > "$d/sender.log" 2>&1
  else
    echo "receiver not ready; skipping sender" > "$d/sender.log"
  fi
  wait "$rx"
  python3 - "$d" "$name" "$rate" >> "$OUT/results.jsonl" <<'PY'
import json, sys, os
d, name, rate = sys.argv[1:4]
def load(p):
    try:
        return json.load(open(os.path.join(d, p)))
    except Exception as e:  # noqa: BLE001 - record the failure in the row
        return {"error": f"{p}: {e}"}
s, r = load("sender.json"), load("receiver.json")
sent, got = s.get("datagrams_sent", 0), r.get("datagrams", 0)
row = {"cell": name, "target_gbps": float(rate), "sender": s, "receiver": r,
       "loss_fraction": round(1 - got / sent, 6) if sent else None}
print(json.dumps(row))
PY
  tail -n 1 "$OUT/results.jsonl" | python3 -c "import json,sys; r=json.load(sys.stdin); s=r['sender']; x=r['receiver']; print(f\"{r['cell']:>12} target={r['target_gbps']:<6} offered={s.get('offered_gbps')} delivered={x.get('delivered_gbps')} loss={r['loss_fraction']} gate_p50={(x.get('gate_latency_ms') or {}).get('p50')}{(' processed=' + str(x['processed_gbps']) + ' win_s=' + str(x['windows_per_s'])) if 'processed_gbps' in x else ''} {x.get('error','')}{s.get('error','')}\")"
}

for rate in $INGEST_RATES; do cell ingest "$rate" python3 --mode ingest; done
for rate in $CNN_RATES; do cell gate-cnn "$rate" python3 --mode gate --gate-engine cnn; done
for rate in $BATCH_RATES; do
  # shellcheck disable=SC2086  # OPT_FLAGS is a deliberate word list
  cell gate-cnn-batch "$rate" python3 --mode gate-batch --gate-engine cnn $OPT_FLAGS
done
for rate in $OPT_RATES; do
  # shellcheck disable=SC2086  # OPT_FLAGS is a deliberate word list
  cell gate-cnn-opt "$rate" python3 --mode gate-opt --gate-engine cnn $OPT_FLAGS
done
for rate in $FFT_RATES; do
  # shellcheck disable=SC2086  # FFT_FLAGS is a deliberate word list
  cell fft "$rate" python3 --mode fft $FFT_FLAGS
done
for rate in $FFT_GATE_RATES; do
  # shellcheck disable=SC2086  # FFT_FLAGS / FFT_GATE_FLAGS are deliberate word lists
  cell fft-gate "$rate" python3 --mode fft-gate --gate-engine cnn $FFT_FLAGS $FFT_GATE_FLAGS
done
if [ "$FFT_STAGE_BENCH" = "1" ]; then
  python3 -m bench.fft_stage_bench --fft-device auto --batches 8 32 128 512 \
      --out "$OUT/fft_stage.json" > "$OUT/fft_stage.log" 2>&1 || echo "fft_stage_bench failed"
fi
if [ -x "$DECIDER_PY" ]; then
  for rate in $DECIDER_RATES; do cell gate-decider "$rate" "$DECIDER_PY" --mode gate --gate-engine decider; done
fi
echo "results: $OUT/results.jsonl"
