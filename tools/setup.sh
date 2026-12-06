#!/usr/bin/env bash
# Set up this checkout for one role: the GPU service, the console, or both on one machine.
#
#   tools/setup.sh --role all                                         # everything on this machine
#   tools/setup.sh --role gpu --listen 10.0.0.2 --token new           # GPU service, reachable from the console machine
#   tools/setup.sh --role console --gpu ws1=http://10.0.0.2:8000 --token <the token printed by the GPU machine>
#
# Options:
#   --role all|gpu|console   what this machine runs (required)
#   --gpu label=url[,…]      console: the GPU service(s) to use (required for --role console); any number
#   --listen ADDR            gpu: the address the service listens on, i.e. the one the console will use (a LAN/VPN
#                            IP, or 0.0.0.0) (required for --role gpu); all/console: the console's address
#                            (default 127.0.0.1 = this machine only)
#   --port N                 gpu: service port (default 8000); all/console: console port (default 8765)
#   --token new|VALUE        shared secret between console and GPU service(s) (FF_API_TOKEN). "new" makes one and
#                            prints it once: pass it to the other machine(s) with --token VALUE
#   --no-systemd             don't install systemd user units; print the start command instead
#   --force-units            replace existing ff-api/ff-web units that differ (a .bak copy is kept)
#   --skip-install           keep .venv as it is (e.g. to change only the settings)
#
# It writes only the settings of this role to ~/.config/figure_factory.env (or $FF_ENV_FILE; other lines are kept,
# the old file is saved as .bak), never runs sudo, and never downloads model weights (that's ./download_models.sh).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

ROLE="" GPU="" LISTEN="" PORT="" TOKEN="" SYSTEMD=1 FORCE=0 INSTALL=1
while [ $# -gt 0 ]; do
  case "$1" in
    --role) ROLE=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --listen) LISTEN=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --token) TOKEN=$2; shift 2 ;;
    --no-systemd) SYSTEMD=0; shift ;;
    --force-units) FORCE=1; shift ;;
    --skip-install) INSTALL=0; shift ;;
    -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
die() { echo "setup: $*" >&2; exit 1; }
say() { printf '\n== %s\n' "$*"; }
case "$ROLE" in all|gpu|console) ;; *) die "--role all|gpu|console is required (see --help)" ;; esac
[ "$ROLE" = gpu ] && [ -z "$LISTEN" ] && die "--role gpu needs --listen ADDR: the address the console machine will use (or 0.0.0.0)"
[ "$ROLE" = console ] && [ -z "$GPU" ] && die "--role console needs --gpu label=url[,label=url…] (e.g. --gpu ws1=http://10.0.0.2:8000)"
if [ -n "$GPU" ]; then
  IFS=',' read -ra _pairs <<<"$GPU"
  for p in "${_pairs[@]}"; do [[ "$p" =~ ^[A-Za-z0-9_.-]+=https?://[^,]+$ ]] || die "--gpu: '$p' is not label=http://host:port"; done
fi

# ---- 1. checks ---------------------------------------------------------------------------------------------------
say "checks"
PY=${PYTHON:-}
if [ -z "$PY" ]; then for c in python3.12 python3.13 python3; do command -v "$c" >/dev/null && { PY=$c; break; }; done; fi
[ -n "$PY" ] || die "Python 3.12+ not found (set PYTHON=/path/to/python3.12)"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || die "$PY is $("$PY" -V 2>&1); Python 3.12+ is needed"
echo "python: $("$PY" -V 2>&1) ($PY)"
if [ "$ROLE" != console ]; then
  [ "$(uname -s)" = Linux ] || die "the GPU service needs Linux with an NVIDIA GPU (use --role console on this machine)"
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver first"
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${vram} MiB"
  [ "${vram:-0}" -ge 15000 ] || echo "WARNING: less than 16 GB of VRAM; the models are sized for a 16 GB card"
fi

# ---- 2. venv -----------------------------------------------------------------------------------------------------
say "Python environment (.venv)"
if [ "$INSTALL" = 0 ]; then
  [ -x .venv/bin/python ] || die "--skip-install, but there is no .venv yet"
  echo "kept as it is (--skip-install)"
else
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
if [ "$ROLE" = console ]; then
  .venv/bin/pip install -q -r requirements.txt
else   # the GPU requirements include everything the console needs
  .venv/bin/pip install -q -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu130
fi
echo "installed: $([ "$ROLE" = console ] && echo requirements.txt || echo requirements-gpu.txt)"
fi

# ---- 3. settings -------------------------------------------------------------------------------------------------
say "settings"
if [ "$TOKEN" = new ]; then TOKEN=$("$PY" -c 'import secrets; print(secrets.token_urlsafe(32))'); NEW_TOKEN=1; else NEW_TOKEN=0; fi
declare -a KV=()
case "$ROLE" in
  all) KV+=("FF_HOST=127.0.0.1" "FF_API_URLS=${GPU:-local=http://127.0.0.1:8000}" "FF_WEB_HOST=${LISTEN:-127.0.0.1}" "FF_WEB_PORT=${PORT:-8765}") ;;
  gpu) KV+=("FF_HOST=$LISTEN" "FF_PORT=${PORT:-8000}") ;;
  console) KV+=("FF_API_URLS=$GPU" "FF_WEB_HOST=${LISTEN:-127.0.0.1}" "FF_WEB_PORT=${PORT:-8765}") ;;
esac
[ -n "$TOKEN" ] && KV+=("FF_API_TOKEN=$TOKEN")
ENV_FILE=${FF_ENV_FILE:-$HOME/.config/figure_factory.env}
"$PY" - "$ENV_FILE" "$ROOT/deploy/figure_factory.env.example" "${KV[@]}" <<'EOF'
import os, re, shutil, sys
path, example, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(os.path.dirname(path), exist_ok=True)
if os.path.exists(path):
    shutil.copy2(path, path + ".bak")
    lines = open(path).read().splitlines()
else:
    lines = open(example).read().splitlines()
for kv in pairs:
    key = kv.split("=", 1)[0]
    pat = re.compile(rf"^\s*#?\s*{re.escape(key)}=")
    hits = [i for i, l in enumerate(lines) if pat.match(l)]
    if hits:
        lines[hits[0]] = kv
        for i in reversed(hits[1:]):   # one active line per key
            if not lines[i].lstrip().startswith("#"):
                lines[i] = "# " + lines[i]
    else:
        lines.append(kv)
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    f.write("\n".join(lines) + "\n")
os.chmod(path, 0o600)
for kv in pairs:
    k, v = kv.split("=", 1)
    print(f"  {k}={'(set)' if k == 'FF_API_TOKEN' else v}")
EOF
echo "written to $ENV_FILE (previous version: $ENV_FILE.bak if there was one)"
if [ "$ROLE" = gpu ] && [ -z "$TOKEN" ] && [ "$LISTEN" != 127.0.0.1 ] && ! grep -q '^FF_API_TOKEN=.' "$ENV_FILE"; then
  echo "WARNING: the GPU service will listen on $LISTEN without a token: anyone who can reach it can use it."
  echo "         Use a private network or VPN, or run again with --token new."
fi

# ---- 4. services -------------------------------------------------------------------------------------------------
case "$ROLE" in all) UNITS="ff-api ff-web" ;; gpu) UNITS="ff-api" ;; console) UNITS="ff-web" ;; esac
start_cmd() { [ "$1" = ff-api ] && echo ".venv/bin/python -m services.api" || echo ".venv/bin/python -m ff.web"; }
if [ "$SYSTEMD" = 1 ] && [ "$(uname -s)" = Linux ] && systemctl --user show-environment >/dev/null 2>&1; then
  say "systemd user units: $UNITS"
  UDIR=$HOME/.config/systemd/user
  mkdir -p "$UDIR"
  declare -a START=()
  for u in $UNITS; do
    new=$(sed "s#%h/figure_factory#$ROOT#g" "deploy/$u.service")
    if [ -f "$UDIR/$u.service" ] && [ "$new" != "$(cat "$UDIR/$u.service")" ] && [ "$FORCE" != 1 ]; then
      echo "$u: a different $UDIR/$u.service exists; kept it (run with --force-units to replace it)"
      continue
    fi
    [ -f "$UDIR/$u.service" ] && cp "$UDIR/$u.service" "$UDIR/$u.service.bak"
    printf '%s\n' "$new" >"$UDIR/$u.service"
    START+=("$u")
  done
  systemctl --user daemon-reload
  for u in "${START[@]:-}"; do
    [ -z "$u" ] && continue
    systemctl --user enable -q "$u" && systemctl --user restart "$u"
    sleep 3; echo "$u: $(systemctl --user is-active "$u")"
  done
  if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != yes ]; then
    echo "To keep them running after you log out (and start them at boot), run once:  sudo loginctl enable-linger $USER"
  fi
else
  say "start it (no systemd units installed)"
  for u in $UNITS; do echo "  cd $ROOT && set -a && . $ENV_FILE && set +a && $(start_cmd "$u")"; done
fi

# ---- 5. next steps -----------------------------------------------------------------------------------------------
if [ "$ROLE" != console ]; then
  say "model weights (not downloaded by this script)"
  if [ -d models/Qwen__Qwen-Image-2.1-Turbo ]; then echo "models/ already has Qwen-Image-2.1; ./download_models.sh fills in anything missing"
  else echo "  .venv/bin/hf auth login     # FLUX.2 klein: accept its terms on Hugging Face first (optional model)"
       echo "  ./download_models.sh        # ~110 GB into models/, resumable"; fi
fi
if [ "$ROLE" != gpu ]; then
  say "GPU service check"
  (set -a; . "$ENV_FILE"; set +a; .venv/bin/python - <<'EOF'
from ff import client
for label, h in client.health().items():
    if "error" in h:
        print(f"  {label}: NOT usable: {h['error']}")
    else:
        print(f"  {label}: ok · {len(h.get('models') or [])} models · token {'accepted' if (h.get('auth') or {}).get('ok') else 'not needed'}")
EOF
  ) || true
  echo "(a GPU service that was just started may need a minute; check again with: .venv/bin/python -m ff health)"
  web_host=$(grep -E '^FF_WEB_HOST=' "$ENV_FILE" | tail -1 | cut -d= -f2); web_port=$(grep -E '^FF_WEB_PORT=' "$ENV_FILE" | tail -1 | cut -d= -f2)
  say "console: http://${web_host:-127.0.0.1}:${web_port:-8765}"
fi
if [ "$NEW_TOKEN" = 1 ]; then
  say "new access token (shown once; it is also in $ENV_FILE)"
  echo "  $TOKEN"
  [ "$ROLE" = gpu ] && echo "  On the console machine: tools/setup.sh --role console --gpu <label>=http://$LISTEN:${PORT:-8000} --token $TOKEN"
  [ "$ROLE" = console ] && echo "  On each GPU machine: tools/setup.sh --role gpu --listen <its address> --token $TOKEN"
fi
