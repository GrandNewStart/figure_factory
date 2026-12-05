#!/usr/bin/env bash
# Deploy this checkout: the console (ff-web) to one workstation, the GPU service (ff-api) to any number of them.
# Never copies data: workspace/, playground/, models/ and logs/ stay where they are.
#
# Settings come from the environment or from a git-ignored .deploy.env next to this repo's README:
#   FF_DEPLOY_HOST   ssh host (alias) of the workstation           default: ff-ws
#   FF_CONSOLE_DIR   console folder on it, relative to ~           default: figure_factory
#   FF_SERVICE_DIR   GPU service folder on it, relative to ~       default: figure_factory
#   FF_CONSOLE_URL   the console's URL, for the "is anything running?" check   (required)
#   FF_SERVICE_HOSTS GPU service machines as "sshalias=url ..." (space-separated)  default: FF_DEPLOY_HOST=FF_API_URL
#   FF_API_URL       the GPU service's URL when there is only one (used by the default above)
#
# Static files (JS/CSS/HTML) are served fresh, so a UI-only change needs no restart. A Python change restarts
# ff-web, but ONLY when no request is running (a restart kills the running step). The GPU service is restarted only
# with --restart-gpu, and only when it is idle too.
#   tools/deploy_ws.sh                 sync both, restart the console if its Python changed and nothing runs
#   tools/deploy_ws.sh --no-restart    sync only
#   tools/deploy_ws.sh --restart-gpu   also restart ff-api on each machine whose service code changed, when it is idle
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .deploy.env ] && . ./.deploy.env
HOST=${FF_DEPLOY_HOST:-ff-ws}
CDIR=${FF_CONSOLE_DIR:-figure_factory}
SDIR=${FF_SERVICE_DIR:-figure_factory}
: "${FF_CONSOLE_URL:?set FF_CONSOLE_URL (e.g. in .deploy.env) to the console URL, e.g. http://10.0.0.2:8765}"
MODE=${1:-}

SERVICE_HOSTS=${FF_SERVICE_HOSTS:-$HOST=${FF_API_URL:-}}

sync() {   # sync <ssh host> <dest dir> <commit label> <paths...>; prints the changed files
  local host=$1 dest=$2 label=$3; shift 3
  local changed
  changed=$(rsync -ai --exclude __pycache__ --exclude '*.pyc' "$@" "$host:$dest/" | grep -E '^<f' || true)
  ssh "$host" "cd ~/$dest && git add -A $* >/dev/null 2>&1; (git diff --cached --quiet || \
    git -c user.name=deploy -c user.email=deploy@localhost commit -qm '$label deploy $(date +%F\ %T)') 2>/dev/null; true"
  echo "$changed"
}

console=$(sync "$HOST" "$CDIR" console ff requirements.txt docs README.md tools)
echo "console ($HOST): ${console:-no changes}"
declare -a SVC_CHANGED=()
for pair in $SERVICE_HOSTS; do
  h=${pair%%=*}
  changed=$(sync "$h" "$SDIR" service services common tools deploy requirements-gpu.txt download_models.sh)
  echo "service ($h): ${changed:-no changes}"
  grep -qE '\.py$|requirements-gpu\.txt$' <<<"$changed" && SVC_CHANGED+=("$pair")
done
[[ "$MODE" == "--no-restart" ]] && exit 0

running() {   # prints the ids of running requests (exits non-zero if the console can't be asked)
  python3 - "$FF_CONSOLE_URL" <<'EOF'
import json, sys, urllib.request
reqs = json.load(urllib.request.urlopen(sys.argv[1] + "/api/requests", timeout=10))
print(" ".join(r["id"] for r in reqs if r.get("status") == "running"))
EOF
}

if grep -qE '\.py$|requirements\.txt$' <<<"$console"; then
  if grep -q 'requirements.txt' <<<"$console"; then ssh "$HOST" "cd ~/$CDIR && .venv/bin/pip install -q -r requirements.txt"; fi
  busy=$(running)
  if [ -n "$busy" ]; then echo "NOT restarting ff-web: running request(s) $busy. Deploy again when they finish."
  else echo "idle: restarting ff-web"; ssh "$HOST" 'systemctl --user restart ff-web && sleep 3 && systemctl --user is-active ff-web'; fi
else
  echo "no console Python change: no ff-web restart needed"
fi

for pair in "${SVC_CHANGED[@]:-}"; do
  [ -z "$pair" ] && continue
  h=${pair%%=*} url=${pair#*=}
  if [[ "$MODE" != "--restart-gpu" ]]; then echo "service code changed on $h: restart its ff-api when idle (--restart-gpu)"; continue; fi
  [ -n "$url" ] || { echo "no URL for $h in FF_SERVICE_HOSTS: not restarting it"; continue; }
  busy=$(running)
  gpu=$(python3 -c "import json,sys,urllib.request; print(json.load(urllib.request.urlopen(sys.argv[1]+'/health',timeout=10)).get('busy') or '')" "$url" 2>/dev/null || echo unreachable)
  if [ -n "$busy$gpu" ]; then echo "NOT restarting ff-api on $h: busy (${busy}${gpu:+ gpu: $gpu}). Run again when idle."
  else echo "idle: restarting ff-api on $h"; ssh "$h" 'systemctl --user restart ff-api && sleep 20 && systemctl --user is-active ff-api'; fi
done
