#!/usr/bin/env bash
# Presenter TUI for the DAQIRI closed-loop demo (Textual).
#
#   scripts/present.sh                       # opening screen: LIVE / OFFLINE / REPLAY / WARM UP
#   scripts/present.sh --mode replay         # straight into the recorded live run
#   scripts/present.sh --dry-run             # LIVE prints every command, runs nothing remote
#   scripts/present.sh --warmup              # no UI: check both tunnels (10 minutes before)
#   scripts/present.sh --warmup --bootstrap  # also publish a fresh v0 on EC2 ahead of time
#
# Keys: Enter/Space advance, b back, c callouts, n notes, d deep dives,
#       r switch to REPLAY, q quit. Best at about 160x45 with a large font.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/homebrew/bin/python3.12}"
export PYTHONPATH="$HERE:$HERE/pylibs"
cd "$HERE"
# Environment-specific values (instance id, Spark host, AWS profile). Git-ignored.
if [ -f "$HERE/.env.local" ]; then set -a; . "$HERE/.env.local"; set +a; fi
exec "$PY" -m demo.presenter "$@"
