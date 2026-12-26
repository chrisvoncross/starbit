#!/usr/bin/env bash
set -euo pipefail

# Draw one farm hour as the mid stream line, with the optimum entry and stop.
#
#   HORIZON_SYMBOL=187 \
#   HORIZON_FROM=2026-12-19T13:17:01Z \
#   HORIZON_TO=2026-12-19T14:17:01Z \
#   bash horizon/scripts/start_strom.sh

HORIZON_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${HORIZON_ROOT}/.." && pwd)"

if [[ -f "${WORKSPACE_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${WORKSPACE_ROOT}/.env"
  set +a
fi

: "${HORIZON_SYMBOL:?set HORIZON_SYMBOL, for example 187}"
: "${HORIZON_FROM:?set HORIZON_FROM, for example 2026-12-19T13:17:01Z}"
: "${HORIZON_TO:?set HORIZON_TO, for example 2026-12-19T14:17:01Z}"

export HORIZON_MODE="strom"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
PORT="${HORIZON_PORT:-8000}"

cd "${HORIZON_ROOT}"
echo "[horizon] strom | ${HORIZON_SYMBOL} ${HORIZON_FROM} .. ${HORIZON_TO} | http://0.0.0.0:${PORT}"
exec /usr/bin/python3 -m uvicorn websocket_server:app --host 0.0.0.0 --port "${PORT}"
