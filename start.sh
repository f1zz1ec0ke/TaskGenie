#!/usr/bin/env bash
# TaskGenie launcher for Linux and macOS: starts Docker if it isn't running
# (macOS), sets TaskGenie up on the first run, builds and starts its
# container (agents' code runs in there, not on your machine) and opens the
# web UI.
#
#   ./start.sh              start TaskGenie and open the web UI
#   ./start.sh update       rebuild it with the latest code, restart it
#   ./start.sh stop         stop it (sessions are kept)
#   ./start.sh logs         follow the server's output
#   ./start.sh link         open the web UI again (and print its link)
#   ... --no-browser        print the link, don't open it
no_browser=false

fail() { printf '\n\033[31m%s\033[0m\n' "$1" >&2; exit 1; }
ok() { printf '\033[32m%s\033[0m\n' "$1"; }
warn() { printf '\033[33m%s\033[0m\n' "$1"; }

docker_up() { docker info >/dev/null 2>&1; }

start_docker() {
  command -v docker >/dev/null 2>&1 ||
    fail "Docker isn't installed. Install it (https://docs.docker.com/get-docker/), then run this again."
  if ! docker_up; then
    if [ "$(uname -s)" = Darwin ]; then
      echo "Starting Docker Desktop (this can take a minute)..."
      open -a Docker || fail "Docker isn't running. Start Docker Desktop, then run this again."
    else
      fail "Docker isn't running, or you can't use it. Start it (sudo systemctl start docker); if it's running, add yourself to the docker group (sudo usermod -aG docker \$USER, then log in again)."
    fi
    local i
    for i in $(seq 60); do
      docker_up && break
      [ "$i" = 60 ] && fail "Docker didn't come up within 3 minutes. Start it yourself, then run this again."
      sleep 3
    done
    echo "Docker is running."
  fi
  docker compose version >/dev/null 2>&1 ||
    fail "This needs Docker Compose v2 (the 'docker compose' command): update Docker."
}

# Running: all three of its containers (one down -- the runner, say --
# and `start` starts it again).
running() { [ "$(docker compose ps --status running -q taskgenie runner mcp 2>/dev/null | wc -l)" -eq 3 ]; }
# Any of them running (stop stops what there is).
any_running() { [ -n "$(docker compose ps --status running -q 2>/dev/null)" ]; }

# The server's HTTP status for its model list (000: no answer), then its
# models, one per line.
probe_models() {
  local url=$1 key=$2 body status
  local auth=()
  [ -n "$key" ] && auth=(-H "Authorization: Bearer $key")
  body=$(mktemp)
  status=$(curl -s -m 5 -o "$body" -w '%{http_code}' ${auth[@]+"${auth[@]}"} "$url/models" 2>/dev/null) || status=000
  echo "${status:-000}"
  [ "$status" = 200 ] && grep -o '"id" *: *"[^"]*"' "$body" | sed 's/.*: *"\(.*\)"$/\1/'
  rm -f "$body"
}

# A URL's body when it answers 200 (nothing otherwise). $2: the API key.
fetch() {
  local auth=()
  [ -n "$2" ] && auth=(-H "Authorization: Bearer $2")
  curl -sf -m 5 ${auth[@]+"${auth[@]}"} "$1" 2>/dev/null
}

# A whole-number field of the JSON on stdin: the first "name": 123.
json_number() { grep -o "\"$1\" *: *[0-9][0-9]*" | head -n 1 | grep -o '[0-9]*$'; }

# How many tokens one request can hold, how many requests the server runs
# at once, and whether it takes pictures, as far as it says (0 / unknown:
# it didn't): llama.cpp's /props (and servers like it: context, slots,
# modalities), the model list (vLLM's max_model_len, n_ctx), LM Studio's
# loaded model (context, and "vlm" for one that sees), Ollama's running one.
server_limits() {
  local url=$1 key=$2 root=${1%/v1} body context="" slots="" vision="" kind
  body=$(fetch "$root/props" "$key")
  if [ -n "$body" ]; then
    context=$(printf '%s' "$body" | json_number n_ctx)
    slots=$(printf '%s' "$body" | json_number total_slots)
    vision=$(printf '%s' "$body" | grep -oE '"vision" *: *(true|false)' | head -n 1 | grep -oE '(true|false)$')
  fi
  if [ -z "$context" ]; then
    body=$(fetch "$url/models" "$key")
    context=$(printf '%s' "$body" | json_number max_model_len)
    [ -z "$context" ] && context=$(printf '%s' "$body" | json_number n_ctx)
  fi
  if [ -z "$context" ] || [ -z "$vision" ]; then
    body=$(fetch "$root/api/v0/models" "$key")
    [ -z "$context" ] && context=$(printf '%s' "$body" | json_number loaded_context_length)
    kind=$(printf '%s' "$body" | grep -oE '"type" *: *"[a-z]+"[^{}]*"state" *: *"loaded"' |
      head -n 1 | grep -oE '"(vlm|llm)"' | tr -d '"')
    if [ -z "$vision" ] && [ -n "$kind" ]; then
      if [ "$kind" = vlm ]; then vision=true; else vision=false; fi
    fi
  fi
  [ -z "$context" ] && context=$(fetch "$root/api/ps" "$key" | json_number context_length)
  echo "${context:-0} ${slots:-0} ${vision:-unknown}"
}

# read_number QUESTION DEFAULT [MINIMUM]: a whole number (32768, or 32k),
# at least MINIMUM (1 if not given).
read_number() {
  local reply number min=${3:-1} default=$2
  [ "$default" -lt "$min" ] && default=$min
  while :; do
    read -r -p "$1 [$default] " reply
    reply=${reply:-$default}
    number=""
    case "$reply" in
      *[kK])
        reply=${reply%[kK]}
        reply=${reply% }
        case "$reply" in '' | *[!0-9]*) ;; *) number=$((10#$reply * 1024)) ;; esac ;;
      '' | *[!0-9]*) ;;
      *) number=$((10#$reply)) ;;
    esac
    if [ -n "$number" ] && [ "$number" -ge "$min" ]; then
      echo "$number"
      return
    fi
    if [ -n "$number" ]; then
      echo "At least $min, please (tokens: 32k is 32768)." >&2
    else
      echo "A whole number, please (32768, or 32k)." >&2
    fi
  done
}

# Inside the container "localhost" is the container itself: this machine is
# host.docker.internal.
container_url() {
  printf '%s' "$1" | sed -E 's#^(https?://)(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])([:/]|$)#\1host.docker.internal\3#'
}

# A value as .env holds it. docker compose expands `$` in a plain value and
# stops at " #": anything but plain characters goes in single quotes, which
# it (and python-dotenv) read as written. (A value with a ' in it is asked
# for again: single quotes can't hold one.)
env_value() {
  case "$1" in
    *[!A-Za-z0-9._:/@%+=,-]*) printf "'%s'" "$1" ;;
    *) printf '%s' "$1" ;;
  esac
}

# .env from .env.example, with the answers filled in: url, key, vision,
# context window, parallel slots.
write_env() {
  local url=$1 key=$2 vision=$3 context=$4 slots=$5 line
  [ -f .env.example ] || fail "No .env.example here: run this from TaskGenie's folder."
  {
    while IFS= read -r line || [ -n "$line" ]; do
      line=${line%$'\r'}
      case "$line" in
        TASKGENIE_BASE_URL=*) printf 'TASKGENIE_BASE_URL=%s\n' "$(env_value "$url")" ;;
        TASKGENIE_API_KEY=*) printf 'TASKGENIE_API_KEY=%s\n' "$(env_value "$key")" ;;
        TASKGENIE_VISION=*) printf 'TASKGENIE_VISION=%s\n' "$vision" ;;
        TASKGENIE_CTX_WINDOW=*) printf 'TASKGENIE_CTX_WINDOW=%s\n' "$context" ;;
        TASKGENIE_MAX_CONCURRENT_LLM=*) printf 'TASKGENIE_MAX_CONCURRENT_LLM=%s\n' "$slots" ;;
        *) printf '%s\n' "$line" ;;
      esac
    done < .env.example
    echo
    echo "# Where TaskGenie's container reaches the model server (the launcher wrote this)."
    printf 'TASKGENIE_CONTAINER_BASE_URL=%s\n' "$(env_value "$(container_url "$url")")"
  } > .env
}

write_override() {
  local flag='"false"'
  [ "$1" = true ] && flag='"true"'
  cat > compose.override.yaml <<EOF
# This machine's additions to compose.yaml (the launcher wrote this; docker
# compose merges it in, git ignores it). Change a line, then: ./start.sh update
services:
  taskgenie:
    build:
      args:
        # Node.js for the agents, and a real browser to test web pages in.
        WITH_NODE: $flag
        WITH_BROWSER: $flag
        # More for the agents (when one asks for a tool: a TOOL REQUEST):
        # EXTRA_APT: "ffmpeg imagemagick pandoc golang default-jdk-headless"
        # EXTRA_PIP: "scipy scikit-learn"
        # EXTRA_NPM: "vite eslint"
  # What all agents' code together may use (the runner: snippets, builds,
  # browsers). Defaults: 8g and 2048 processes.
  # runner:
  #   mem_limit: 16g
  #   pids_limit: 4096
EOF
}

# yes_no QUESTION DEFAULT(y|n)
yes_no() {
  local hint="[y/N]" reply
  [ "$2" = y ] && hint="[Y/n]"
  read -r -p "$1 $hint " reply
  case "${reply:-$2}" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

setup() {
  [ -f .env ] && return
  echo "First run: a few questions (the answers go into .env; edit it any time)."
  echo
  echo "TaskGenie needs a model server with an OpenAI-compatible API (LM Studio,"
  echo "llama.cpp's server, vLLM, Ollama...), with a model that calls tools."
  local url key="" vision=false result status="" models limits context slots seen said=""
  read -r -p "Its address [http://localhost:1234/v1]: " url
  url=${url:-http://localhost:1234/v1}
  url=${url%/}
  case "$url" in http://* | https://*) ;; *) url="http://$url" ;; esac
  if [ "$(uname -s)" = Linux ] && [ "$(container_url "$url")" != "$url" ]; then
    warn "On Linux, TaskGenie's container reaches this machine through Docker's network, not its localhost: the model server has to listen there too (llama-server --host 0.0.0.0; Ollama: OLLAMA_HOST=0.0.0.0; LM Studio: Serve on Local Network)."
  fi
  if command -v curl >/dev/null 2>&1; then
    result=$(probe_models "$url" "")
    status=$(printf '%s\n' "$result" | head -n 1)
    if [ "$status" = 401 ] || [ "$status" = 403 ]; then
      read -r -p "It asks for an API key: " key
      while case "$key" in *"'"*) true ;; *) false ;; esac; do
        read -r -p "A key with ' in it can't go in .env as is -- the key (or Enter, and add it to .env by hand): " key
      done
      result=$(probe_models "$url" "$key")
      status=$(printf '%s\n' "$result" | head -n 1)
    fi
    models=$(printf '%s\n' "$result" | tail -n +2 | paste -sd, - | sed 's/,/, /g')
    if [ -n "$models" ]; then
      ok "Found it. Models: $models"
    elif [ "$status" = 000 ]; then
      warn "No answer from $url right now: fine if it isn't running yet (TaskGenie waits for it)."
    else
      warn "$url answered with HTTP $status: check the address (it usually ends in /v1)."
    fi
  fi
  # TaskGenie compacts an agent's history before it outgrows a request, and
  # never sends more requests at once than the server runs: too high, and
  # requests fail (or queue behind workers); too low only costs speed.
  echo
  limits="0 0 unknown"
  [ "$status" = 200 ] && limits=$(server_limits "$url" "$key")
  read -r context slots seen <<<"$limits"
  [ "$context" != 0 ] && said="$context tokens per request"
  [ "$slots" != 0 ] && said="${said:+$said, }$slots requests at once"
  [ "$seen" = true ] && said="${said:+$said, }it takes pictures"
  [ "$seen" = false ] && said="${said:+$said, }no pictures"
  [ -n "$said" ] && ok "The server says: $said."
  if [ "$context" = 0 ]; then
    echo "How much one request can hold is your server's setting for the model (LM Studio: Context Length)."
    context=32768
  fi
  [ "$slots" = 0 ] && slots=2
  context=$(read_number "Context window: tokens one request can hold" "$context" 1000)
  slots=$(read_number "Requests the server runs at once (its parallel slots)" "$slots")
  # (Unknown: yes. A server that refuses one, TaskGenie stops sending them.)
  local see=y
  [ "$seen" = false ] && see=n
  yes_no "Can the model see pictures (a vision model)? Agents can then look at their screenshots." "$see" && vision=true
  write_env "$url" "$key" "$vision" "$context" "$slots"
  echo "Saved to .env."
}

toolbox() {
  [ -f compose.override.yaml ] && return
  echo
  if yes_no "Give agents Node.js and a real browser (Chromium) to test web pages in? About 1.5 GB more to download, once." y; then
    write_override true
  else
    write_override false
  fi
}

# The sign-in link the server printed (its token is kept between restarts),
# on the port this machine reaches it at. $1: seconds to wait for it. (Only
# what it said since it started: a restarted container's log still has the
# last run's line, and the browser opened before the server was up.)
get_link() {
  local deadline=$((SECONDS + ${1:-120})) token="" mapped port=8765 since
  while [ -z "$token" ]; do
    since=$(docker inspect -f '{{.State.StartedAt}}' \
      "$(docker compose ps -q taskgenie 2>/dev/null)" 2>/dev/null)
    [ -n "$since" ] && token=$(
      docker compose logs --no-log-prefix --since "$since" taskgenie 2>/dev/null |
      grep -m 1 -oE 'Web UI: +https?://[^ ]*\?token=[A-Za-z0-9_-]+' | sed -E 's/.*token=//')
    if [ -z "$token" ]; then
      [ "$SECONDS" -ge "$deadline" ] && return 1
      sleep 2
    fi
  done
  mapped=$(docker compose port taskgenie 8765 2>/dev/null | head -n 1 | tr -d '\r')
  [ -n "$mapped" ] && port=${mapped##*:}
  printf 'http://127.0.0.1:%s/?token=%s\n' "$port" "$token"
}

open_ui() {
  local link
  link=$(get_link "${1:-120}") || fail "TaskGenie didn't start. See what it said:  ./start.sh logs"
  echo
  ok "TaskGenie is running: $link"
  $no_browser && return
  if [ "$(uname -s)" = Darwin ]; then
    open "$link"
  elif command -v xdg-open >/dev/null 2>&1 && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    xdg-open "$link" >/dev/null 2>&1 &
  fi
}

projects_dir() {
  local dir
  # (Quoted or not, as compose reads it.)
  dir=$(grep -E '^[[:space:]]*TASKGENIE_PROJECTS_HOST_DIR=' .env 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r' |
    sed -e 's/[[:space:]]*$//' -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'\$/\1/")
  dir=${dir:-TaskGenie-projects}
  case "$dir" in /*) echo "$dir" ;; *) echo "$PWD/${dir#./}" ;; esac
}

# On Linux the containers' user (uid 1000) writes the projects folder as is:
# made by another uid, TaskGenie can't start a session in it (Docker Desktop
# maps users; Linux doesn't).
check_projects_owner() {
  local dir owner
  dir=$(projects_dir)
  [ "$(uname -s)" = Linux ] || return 0
  owner=$(stat -c %u "$dir" 2>/dev/null) || return 0
  [ "$owner" = 1000 ] && return 0
  # Others may write it (777, 1777): so may uid 1000.
  [ $((8#$(stat -c %a "$dir") & 2)) -ne 0 ] && return 0
  echo
  echo "Note: TaskGenie runs as uid 1000 in its containers, and $dir is uid $owner's:"
  echo "  it can't write there. Give it the folder:  sudo chown 1000:1000 \"$dir\""
  echo "  (or set TASKGENIE_PROJECTS_HOST_DIR to a folder uid 1000 owns)."
}

start_taskgenie() {
  start_docker
  setup
  toolbox
  if running && [ "${1:-}" != rebuild ]; then
    echo "TaskGenie is already running (./start.sh update rebuilds it with the latest code)."
  else
    echo
    echo "Building and starting TaskGenie (the first build takes a few minutes)..."
    # Made here, as you: one Docker made for the mount would be root's, and
    # TaskGenie (uid 1000) couldn't start a session in it.
    mkdir -p "$(projects_dir)"
    check_projects_owner
    docker compose up -d --build || fail "docker compose couldn't start TaskGenie (see above)."
  fi
  open_ui
  echo "Your projects land in: $(projects_dir)"
  echo "Stop it with ./start.sh stop (sessions are kept). ./start.sh opens it again."
}

main() {
  local action=start arg
  for arg in "$@"; do
    case "$arg" in
      --no-browser) no_browser=true ;;
      start | update | stop | logs | link) action=$arg ;;
      *) echo "usage: ./start.sh [start|update|stop|logs|link] [--no-browser]" >&2; exit 2 ;;
    esac
  done
  case "$action" in
    start) start_taskgenie ;;
    update) start_taskgenie rebuild ;;
    link)
      { docker_up && running; } || fail "TaskGenie isn't running: ./start.sh starts it."
      open_ui 5 ;;
    logs) docker compose logs -f --tail 200 taskgenie ;;
    stop)
      if docker_up && any_running; then
        docker compose stop
        echo "Stopped. Sessions are kept: ./start.sh starts it again (and resumes them from the UI)."
      else
        echo "TaskGenie isn't running."
      fi ;;
  esac
}

# Sourced (tests): the functions only.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -uo pipefail
  cd "$(dirname "$0")" || exit 1
  main "$@"
fi
