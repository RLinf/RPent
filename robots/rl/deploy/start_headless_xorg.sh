#!/usr/bin/env bash
# Launch or stop per-GPU headless NVIDIA Xorg displays (:100..:107) for RoboPaint Unity workers.
#
# Usage:
#   start_headless_xorg.sh start [gpu_list] [display_base]   # e.g. start "0 1 2 3 4 5 6 7" 100
#   start_headless_xorg.sh stop  [gpu_list] [display_base]
#   start_headless_xorg.sh status [gpu_list] [display_base]
set -euo pipefail

ACTION="${1:-start}"
GPUS="${2:-0 1 2 3 4 5 6 7}"
DISPLAY_BASE="${3:-100}"
STATE_DIR="${RPENT_XORG_STATE_DIR:-/tmp/rpent-xorg}"
XORG_BIN="${XORG_BIN:-/usr/lib/xorg/Xorg}"

mkdir -p "$STATE_DIR"

pci_bus_id() {
  local gpu="$1"
  local raw dom bus devfunc dev func
  raw="$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$gpu" | tr -d '[:space:]')"
  IFS=":" read -r dom bus devfunc <<< "$raw"
  dev="${devfunc%.*}"
  func="${devfunc#*.}"
  printf 'PCI:%d:%d:%d' "$((16#$bus))" "$((16#$dev))" "$((16#$func))"
}

stop_gpu() {
  local gpu="$1"
  local disp=$((DISPLAY_BASE + gpu))
  local pidfile="$STATE_DIR/xorg-gpu${gpu}.pid"
  if [ -f "$pidfile" ]; then
    local pid
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  fi
  rm -f "/tmp/.X${disp}-lock" "/tmp/.X11-unix/X${disp}"
}

start_gpu() {
  local gpu="$1"
  local disp=$((DISPLAY_BASE + gpu))
  local pidfile="$STATE_DIR/xorg-gpu${gpu}.pid"
  local conf="$STATE_DIR/xorg-gpu${gpu}.conf"
  local log="$STATE_DIR/xorg-gpu${gpu}.log"

  if [ -f "$pidfile" ]; then
    local old_pid
    old_pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null && [ -S "/tmp/.X11-unix/X${disp}" ]; then
      echo "[xorg] GPU ${gpu} display :${disp} already running (pid=${old_pid})"
      return 0
    fi
  fi

  stop_gpu "$gpu"
  local pci
  pci="$(pci_bus_id "$gpu")"

  cat > "$conf" <<EOF
Section "ServerFlags"
    Option "AutoAddDevices" "false"
    Option "AutoEnableDevices" "false"
    Option "AutoAddGPU" "false"
    Option "DontVTSwitch" "true"
EndSection
Section "Device"
    Identifier "GPU${gpu}"
    Driver "nvidia"
    BusID "${pci}"
    Option "AllowEmptyInitialConfiguration" "True"
    Option "HardDPMS" "false"
    Option "Interactive" "0"
EndSection
Section "Screen"
    Identifier "Screen${gpu}"
    Device "GPU${gpu}"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Modes "1280x960"
    EndSubSection
EndSection
EOF

  python3 - "$XORG_BIN" ":${disp}" "$conf" "$log" "$pidfile" <<'PY'
import subprocess, sys
xorg_bin, disp, conf, log, pidfile = sys.argv[1:6]
proc = subprocess.Popen(
    [
        xorg_bin,
        disp,
        "-config", conf,
        "-noreset",
        "+extension", "GLX",
        "+extension", "RANDR",
        "+extension", "RENDER",
        "-logfile", log,
        "-novtswitch",
        "-sharevts",
    ],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
with open(pidfile, "w", encoding="utf-8") as fh:
    fh.write(f"{proc.pid}\n")
PY

  local pid
  pid="$(cat "$pidfile")"
  for _ in $(seq 1 50); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[xorg] ERROR: Xorg :${disp} on GPU ${gpu} (${pci}) exited early; see ${log}" >&2
      return 1
    fi
    if [ -S "/tmp/.X11-unix/X${disp}" ]; then
      echo "[xorg] GPU ${gpu} (${pci}) -> :${disp} ready (pid=${pid})"
      return 0
    fi
    sleep 0.1
  done
  echo "[xorg] ERROR: Timed out waiting for /tmp/.X11-unix/X${disp}" >&2
  return 1
}

status_gpu() {
  local gpu="$1"
  local disp=$((DISPLAY_BASE + gpu))
  local pidfile="$STATE_DIR/xorg-gpu${gpu}.pid"
  local pid=""
  [ -f "$pidfile" ] && pid="$(cat "$pidfile" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && [ -S "/tmp/.X11-unix/X${disp}" ]; then
    local renderer="ok"
    if command -v glxinfo >/dev/null 2>&1; then
      renderer="$(DISPLAY=":${disp}" glxinfo -B 2>/dev/null | awk -F': ' '/OpenGL renderer string/{print $2; exit}' || echo 'glxinfo-err')"
    fi
    echo "[xorg] GPU ${gpu} :${disp} UP (pid=${pid}, renderer=${renderer})"
  else
    echo "[xorg] GPU ${gpu} :${disp} DOWN"
    return 1
  fi
}

case "$ACTION" in
  start)
    for g in $GPUS; do start_gpu "$g"; done
    ;;
  stop)
    for g in $GPUS; do stop_gpu "$g"; done
    ;;
  status)
    rc=0
    for g in $GPUS; do status_gpu "$g" || rc=1; done
    exit "$rc"
    ;;
  *)
    echo "Usage: $0 {start|stop|status} [gpu_list] [display_base]" >&2
    exit 2
    ;;
esac
