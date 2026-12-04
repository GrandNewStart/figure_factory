#!/usr/bin/env bash
# Deploy this checkout to the workstation that runs the console (vf-web) and the GPU service (vf-api).
# Never copies data: workspace/, playground/, models/ and logs/ stay where they are.
#
# Settings come from the environment or from a git-ignored .deploy.env next to this repo's README:
#   VF_DEPLOY_HOST   ssh host (alias) of the workstation           default: vf-ws
#   VF_CONSOLE_DIR   console folder on it, relative to ~           default: Desktop/vision_factory
#   VF_SERVICE_DIR   GPU service folder on it, relative to ~       default: Desktop/vision_factory_services
#   VF_CONSOLE_URL   the console's URL, for the "is anything running?" check   (required)
#   VF_API_URL       the GPU service's URL, for --restart-gpu      (required with --restart-gpu)
#
# Static files (JS/CSS/HTML) are served fresh, so a UI-only change needs no restart. A Python change restarts
# vf-web, but ONLY when no request is running (a restart kills the running step). The GPU service is restarted only
# with --restart-gpu, and only when it is idle too.
#   tools/deploy_ws.sh                 sync both, restart the console if its Python changed and nothing runs
#   tools/deploy_ws.sh --no-restart    sync only
#   tools/deploy_ws.sh --restart-gpu   also restart vf-api if the service code changed and it is idle
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .deploy.env ] && . ./.deploy.env
HOST=${VF_DEPLOY_HOST:-vf-ws}
CDIR=${VF_CONSOLE_DIR:-Desktop/vision_factory}
SDIR=${VF_SERVICE_DIR:-Desktop/vision_factory_services}
: "${VF_CONSOLE_URL:?set VF_CONSOLE_URL (e.g. in .deploy.env) to the console URL, e.g. http://10.0.0.2:8765}"
MODE=${1:-}

sync() {   # sync <dest dir> <commit label> <paths...>; prints the changed files
  local dest=$1 label=$2; shift 2
  local changed
  changed=$(rsync -ai --exclude __pycache__ --exclude '*.pyc' "$@" "$HOST:$dest/" | grep -E '^<f' || true)
  ssh "$HOST" "cd ~/$dest && git add -A $* >/dev/null 2>&1; (git diff --cached --quiet || \
    git -c user.name=deploy -c user.email=deploy@localhost commit -qm '$label deploy $(date +%F\ %T)') 2>/dev/null; true"
  echo "$changed"
}

console=$(sync "$CDIR" console vf requirements.txt DOCUMENTATION.md README.md tools)
service=$(sync "$SDIR" service services common tools deploy requirements-gpu.txt download_models.sh)
echo "console: ${console:-no changes}"
echo "service: ${service:-no changes}"
[[ "$MODE" == "--no-restart" ]] && exit 0

running() {   # prints the ids of running requests (exits non-zero if the console can't be asked)
  python3 - "$VF_CONSOLE_URL" <<'EOF'
import json, sys, urllib.request
reqs = json.load(urllib.request.urlopen(sys.argv[1] + "/api/requests", timeout=10))
print(" ".join(r["id"] for r in reqs if r.get("status") == "running"))
EOF
}

if grep -qE '\.py$|requirements\.txt$' <<<"$console"; then
  if grep -q 'requirements.txt' <<<"$console"; then ssh "$HOST" "cd ~/$CDIR && .venv/bin/pip install -q -r requirements.txt"; fi
  busy=$(running)
  if [ -n "$busy" ]; then echo "NOT restarting vf-web: running request(s) $busy. Deploy again when they finish."
  else echo "idle: restarting vf-web"; ssh "$HOST" 'systemctl --user restart vf-web && sleep 3 && systemctl --user is-active vf-web'; fi
else
  echo "no console Python change: no vf-web restart needed"
fi

if [[ "$MODE" == "--restart-gpu" ]] && grep -qE '\.py$|requirements-gpu\.txt$' <<<"$service"; then
  : "${VF_API_URL:?set VF_API_URL to the GPU service URL for --restart-gpu}"
  busy=$(running)
  gpu=$(python3 -c "import json,sys,urllib.request; print(json.load(urllib.request.urlopen(sys.argv[1]+'/health',timeout=10)).get('busy') or '')" "$VF_API_URL")
  if [ -n "$busy$gpu" ]; then echo "NOT restarting vf-api: busy (${busy}${gpu:+ gpu: $gpu}). Run again when idle."
  else echo "idle: restarting vf-api"; ssh "$HOST" 'systemctl --user restart vf-api && sleep 20 && systemctl --user is-active vf-api'; fi
elif grep -qE '\.py$' <<<"$service"; then
  echo "service code changed: restart vf-api when idle (tools/deploy_ws.sh --restart-gpu)"
fi
