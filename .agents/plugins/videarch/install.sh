#!/usr/bin/env bash
set -u

usage() {
  echo "Usage: $0 [--check] [--config PATH]" >&2
}

check_only=0
config_path=
while (($#)); do
  case "$1" in
    --check) check_only=1; shift ;;
    --config)
      if (($# < 2)); then usage; exit 2; fi
      config_path=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
  esac
done

find_python() {
  local candidate version
  for candidate in python python3; do
    command -v "$candidate" >/dev/null 2>&1 || continue
    version=$("$candidate" -B -c 'import sys,venv,ensurepip; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null) || continue
    if [[ "$version" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] && (( BASH_REMATCH[1] > 3 || (BASH_REMATCH[1] == 3 && BASH_REMATCH[2] >= 12) )); then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

find_tool() {
  local candidate
  candidate=$(command -v "$1" 2>/dev/null) || return 1
  "$candidate" -version >/dev/null 2>&1 || return 1
  printf '%s\n' "$candidate"
}

has_encoder() {
  "$1" -hide_banner -encoders 2>/dev/null | grep -Eq "[[:space:]]$2([[:space:]]|$)"
}

python_path=$(find_python || true)
python_version=
if [[ -n "$python_path" ]]; then
  python_version=$("$python_path" -B -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
fi
ffmpeg_path=$(find_tool ffmpeg || true)
ffprobe_path=$(find_tool ffprobe || true)
python_command=$(command -v python 2>/dev/null || true)
if [[ -n "$python_command" ]]; then
  python_version=$(python -B -c 'import sys,venv,ensurepip; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || true)
  if [[ "$python_version" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] && (( BASH_REMATCH[1] > 3 || (BASH_REMATCH[1] == 3 && BASH_REMATCH[2] >= 12) )); then python_path=$python_command; else python_path=; fi
else
  python_path=
fi
has_h264=0
has_opus=0
if [[ -n "$ffmpeg_path" ]]; then
  has_encoder "$ffmpeg_path" libx264 && has_h264=1
  has_encoder "$ffmpeg_path" libopus && has_opus=1
fi
missing_python=0
missing_ffmpeg=0
[[ -n "$python_path" ]] || missing_python=1
[[ -n "$ffmpeg_path" && -n "$ffprobe_path" && $has_h264 -eq 1 && $has_opus -eq 1 ]] || missing_ffmpeg=1

json_escape() {
  local s=${1//\\/\\\\}
  s=${s//\"/\\\"}
  printf '%s' "$s"
}

if ((check_only)); then
  printf '{"ok":%s,"platform":"linux","python":' "$([[ $missing_python -eq 0 && $missing_ffmpeg -eq 0 ]] && echo true || echo false)"
  if [[ -n "$python_version" ]]; then printf '"%s"' "$(json_escape "$python_version")"; else printf 'null'; fi
  printf ',"ffmpeg":%s,"ffprobe":%s,"libx264":%s,"libopus":%s,"missing":[' "$([[ -n "$ffmpeg_path" ]] && echo true || echo false)" "$([[ -n "$ffprobe_path" ]] && echo true || echo false)" "$([[ $has_h264 -eq 1 ]] && echo true || echo false)" "$([[ $has_opus -eq 1 ]] && echo true || echo false)"
  separator=
  if ((missing_python)); then printf '"python"'; separator=,; fi
  if ((missing_ffmpeg)); then printf '%s"ffmpeg"' "$separator"; fi
  printf ']}\n'
  ((missing_python == 0 && missing_ffmpeg == 0))
  exit $?
fi

need_python=$missing_python
need_ffmpeg=$missing_ffmpeg
if ((need_python || need_ffmpeg)); then
  if [[ ! -r /etc/os-release ]]; then
    echo 'Cannot identify this Linux distribution (/etc/os-release is missing); install Python 3.12+ with venv/ensurepip and FFmpeg with the system package manager.' >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  . /etc/os-release
  manager=
  case "${ID:-} ${ID_LIKE:-}" in
    *debian*|*ubuntu*|*linuxmint*|*raspbian*) command -v apt-get >/dev/null 2>&1 && manager=apt-get ;;
    *fedora*|*rhel*|*centos*|*rocky*|*alma*) command -v dnf >/dev/null 2>&1 && manager=dnf ;;
    *arch*|*manjaro*) command -v pacman >/dev/null 2>&1 && manager=pacman ;;
  esac
  if [[ -z "$manager" ]]; then
    echo "Unsupported Linux distribution or missing package manager (${ID:-unknown}). Install Python 3.12+ with venv/ensurepip and FFmpeg using your system package manager, then rerun." >&2
    exit 1
  fi
  if (( EUID != 0 )) && ! command -v sudo >/dev/null 2>&1; then
    echo "${manager} requires root privileges; rerun as root or install sudo and retry." >&2
    exit 1
  fi
  run_manager() {
    if (( EUID == 0 )); then "$@"; else sudo "$@"; fi
  }
  packages=()
  if ((need_python)); then
    case "$manager" in
      apt-get) packages+=(python3 python3-venv python3-pip python-is-python3) ;;
      dnf) packages+=(python3 python3-pip python-unversioned-command) ;;
      pacman) packages+=(python python-pip) ;;
    esac
  fi
  if ((need_ffmpeg)); then
    case "$manager" in
      apt-get|pacman) packages+=(ffmpeg) ;;
      dnf) packages+=(ffmpeg-free) ;;
    esac
  fi
  if [[ "$manager" == apt-get ]]; then run_manager apt-get update || { echo 'apt-get update failed; check network and permissions, then retry.' >&2; exit 1; }; fi
  if [[ "$manager" == pacman ]]; then
    run_manager pacman -S --needed --noconfirm "${packages[@]}" || { echo "pacman could not install ${packages[*]}; check package availability and permissions, then retry." >&2; exit 1; }
  else
    run_manager "$manager" install -y "${packages[@]}" || { echo "$manager could not install ${packages[*]}; check package availability and permissions, then retry." >&2; exit 1; }
  fi
  python_path=$(find_python || true)
  if [[ -n "$python_path" ]]; then python_version=$("$python_path" -B -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])'); fi
  ffmpeg_path=$(find_tool ffmpeg || true)
  ffprobe_path=$(find_tool ffprobe || true)
  python_command=$(command -v python 2>/dev/null || true)
  if [[ -n "$python_command" ]]; then
    python_version=$(python -B -c 'import sys,venv,ensurepip; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || true)
    if [[ "$python_version" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] && (( BASH_REMATCH[1] > 3 || (BASH_REMATCH[1] == 3 && BASH_REMATCH[2] >= 12) )); then python_path=$python_command; else python_path=; fi
  else
    python_path=
  fi
  has_h264=0
  has_opus=0
  if [[ -n "$ffmpeg_path" ]]; then
    has_encoder "$ffmpeg_path" libx264 && has_h264=1
    has_encoder "$ffmpeg_path" libopus && has_opus=1
  fi
fi

if [[ -z "$python_path" ]]; then
  echo "Python 3.12+ with venv and ensurepip is still unavailable after using ${manager:-the package manager}. The distribution may ship an older system Python; install a supported version with its package manager and retry." >&2
  exit 1
fi
if [[ -z "$ffmpeg_path" || -z "$ffprobe_path" ]]; then
  echo 'FFmpeg and ffprobe are still unavailable after installation; check the package manager result and retry.' >&2
  exit 1
fi
if ((has_h264 == 0 || has_opus == 0)); then
  echo 'This FFmpeg build lacks the required libx264 and/or libopus encoder. Install a codec-enabled FFmpeg package from your system package manager.' >&2
  exit 1
fi

export VT_PLUGIN_PYTHON="$python_path"
export FFMPEG="$ffmpeg_path"
export FFPROBE="$ffprobe_path"
export PATH="$(dirname "$ffmpeg_path"):$(dirname "$ffprobe_path"):$PATH"
plugin_dir=$(cd -- "$(dirname -- "$0")" && pwd)
bootstrap=("$plugin_dir/server.py" --install)
if [[ -n "$config_path" ]]; then bootstrap+=(--config "$config_path"); fi
"$python_path" "${bootstrap[@]}" || { echo 'Plugin bootstrap failed.' >&2; exit 1; }
printf '{"ok":true,"platform":"linux","python":"%s","python_path":"%s","ffmpeg":"%s","ffprobe":"%s","installed":[' "$(json_escape "$python_version")" "$(json_escape "$python_path")" "$(json_escape "$ffmpeg_path")" "$(json_escape "$ffprobe_path")"
separator=
((need_python)) && { printf '"python"'; separator=,; }
((need_ffmpeg)) && printf '%s"ffmpeg"' "$separator"
printf '],"reused":['
separator=
((need_python == 0)) && { printf '"python"'; separator=,; }
((need_ffmpeg == 0)) && printf '%s"ffmpeg"' "$separator"
printf ']}\n'
