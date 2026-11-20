#!/usr/bin/env bash
# One-command closed-loop demo: Instrument Registry intake -> run 1 -> outer loop -> run 2.
#
#   scripts/demo.sh --offline            # rehearsal, no network
#   scripts/demo.sh --dry-run            # print every live command, run nothing remote
#   scripts/demo.sh --gate decider       # live, Strands Decider 2B as the edge gate
#
# Live mode needs the Mac SSM tunnel on 127.0.0.1:19000, the Spark reverse
# tunnel to it, and credentials for --profile (DAQIRI_AWS_PROFILE in .env.local).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/homebrew/bin/python3.12}"
export PYTHONPATH="$HERE:$HERE/pylibs"
cd "$HERE"
# Environment-specific values (instance id, Spark host, AWS profile). Git-ignored.
if [ -f "$HERE/.env.local" ]; then set -a; . "$HERE/.env.local"; set +a; fi
exec "$PY" -m demo.run_demo "$@"
