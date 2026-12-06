# TaskGenie's image, for both of compose.yaml's containers: TaskGenie itself,
# and the runner its agents' code (exec_code / exec_workspace, MCP servers)
# runs in -- with only the projects folder from your machine, not your files,
# credentials or accounts. See compose.yaml to run it, and README.md
# (Safety) for what this does and doesn't protect.
#
#   docker build -t taskgenie .
#   docker build -t taskgenie --build-arg WITH_NODE=true .     # agents get Node.js too
#   docker build -t taskgenie --build-arg WITH_BROWSER=true .  # and a real headless
#                                      browser (Playwright + Chromium, ~1.1 GB more)
#
# Agents can't install system programs (they aren't root, and the system is
# read-only): what they need is installed here. Add your own with
#   EXTRA_APT  Debian packages, e.g. "ffmpeg imagemagick pandoc golang
#              default-jdk-headless rustc cargo"
#   EXTRA_PIP  Python packages, e.g. "scipy scikit-learn"
#   EXTRA_NPM  global Node packages (needs WITH_NODE), e.g. "vite eslint"
# set as build args in a compose.override.yaml -- when an agent files a
# TOOL REQUEST, this is where it goes. Workers are told what's installed.
FROM python:3.12-slim

ARG WITH_NODE=false
ARG WITH_BROWSER=false
ARG PLAYWRIGHT_VERSION=1.65.3
# Node's test runner, on the same browser build as the Python package.
ARG PLAYWRIGHT_NODE_VERSION=1.65.2
ARG UV_VERSION=0.13.13
# Node.js's current long-term release, from nodejs.org (Debian's has reached
# its end of life), checked against these checksums (its SHASUMS256.txt).
ARG NODE_VERSION=26.14.0
ARG NODE_SHA256_X64=9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1
ARG NODE_SHA256_ARM64=99064162db575e6a4cf77a6c34ea278b41d535808078766ec6ebd833915e872b
ARG EXTRA_APT=""
ARG EXTRA_PIP=""
ARG EXTRA_NPM=""

# What snippets use day to day: fetching (curl, wget), data (jq, sqlite3),
# archives, search, processes, a look around (file, tree); a C toolchain (a
# package without a prebuilt wheel, or with native code, builds from
# source); and Tk with a virtual display, so a desktop program (tkinter,
# pygame) runs under xvfb-run.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ca-certificates curl wget jq sqlite3 zip unzip xz-utils ripgrep procps \
      file tree build-essential cmake pkg-config libtk8.6 xvfb xauth \
 && if [ -n "$EXTRA_APT" ]; then apt-get install -y --no-install-recommends $EXTRA_APT; fi \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system init.defaultBranch main

RUN if [ "$WITH_NODE" = "true" ]; then \
      case "$(dpkg --print-architecture)" in \
        amd64) arch=x64; sum="$NODE_SHA256_X64" ;; \
        arm64) arch=arm64; sum="$NODE_SHA256_ARM64" ;; \
        *) echo "no Node.js build for $(dpkg --print-architecture)" >&2; exit 1 ;; \
      esac \
      && tarball="node-v${NODE_VERSION}-linux-${arch}.tar.xz" \
      && curl -fsSLo "/tmp/$tarball" "https://nodejs.org/dist/v${NODE_VERSION}/$tarball" \
      && echo "$sum  /tmp/$tarball" | sha256sum -c - \
      && tar -xJf "/tmp/$tarball" -C /usr/local --strip-components=1 --no-same-owner \
           --exclude CHANGELOG.md --exclude LICENSE --exclude README.md \
      && rm "/tmp/$tarball" \
      && node --version; \
    fi

# The Python packages' versions, as tested: the image builds the same every
# time (an unpinned rebuild once brought a new HTTP library under the model
# client). While building only -- an ARG, not an ENV: agents' own installs in
# a session aren't held to it.
COPY docker/constraints.txt /usr/local/share/taskgenie/constraints.txt
ARG PIP_CONSTRAINT=/usr/local/share/taskgenie/constraints.txt

# A real browser for testing web deliverables: Python Playwright (and its
# pytest plugin) and Chromium (with the system libraries it needs), where
# every user can run it. Snippets get PLAYWRIGHT_BROWSERS_PATH, so they find
# it.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright
RUN if [ "$WITH_BROWSER" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends libatomic1 \
      && pip install --no-cache-dir "playwright==${PLAYWRIGHT_VERSION}" pytest-playwright \
      && playwright install --with-deps --only-shell chromium \
      && chmod -R a+rX /opt/playwright \
      && rm -rf /var/lib/apt/lists/*; \
    fi
# Workers are told they can test in it (TASKGENIE_EXEC_BROWSER).
ENV TASKGENIE_EXEC_BROWSER=$WITH_BROWSER

# Libraries agents reach for, so they don't install them in every session
# (a `pip install` of their own goes to the session), and uv.
RUN pip install --no-cache-dir "uv==${UV_VERSION}" \
      pytest requests numpy pandas pillow matplotlib pyyaml jinja2 \
      beautifulsoup4 lxml pygame $EXTRA_PIP

# Node: TypeScript, and Playwright's test runner on the browser above (its
# `playwright` command replaces the Python package's; that one stays as
# `python -m playwright`). The global packages load from any folder:
# NODE_PATH for `require`, and a resolve hook for `import` (which ignores
# NODE_PATH): node-globals.mjs, loaded into every node process. (Not a
# node_modules at / -- npm would take / for every folder's project, and
# `npm install` there fails.) npx finds their commands through a snippet's
# own npm folder: TaskGenie links them in (tools/work.py).
ENV NODE_PATH=/usr/local/lib/node_modules \
    NODE_OPTIONS=--import=/usr/local/lib/taskgenie-node-globals.mjs
COPY docker/node-globals.mjs /usr/local/lib/taskgenie-node-globals.mjs
RUN if [ "$WITH_NODE" = "true" ]; then \
      if [ "$WITH_BROWSER" = "true" ]; then \
        rm -f /usr/local/bin/playwright; \
        runner="@playwright/test@${PLAYWRIGHT_NODE_VERSION}"; \
      fi \
      && npm install -g --no-fund --no-audit typescript $runner $EXTRA_NPM \
      && npm cache clean --force; \
    fi

# Nothing runs as root but the runner's and mcp's daemons (compose.yaml).
# The volumes' folders: a volume takes its owner from the image's folder --
# the sockets' are root's (agents' code can't replace a socket there).
RUN useradd --create-home --uid 1000 taskgenie \
 && mkdir -p /data /work /mcp /run/taskgenie /run/taskgenie-mcp /projects /config \
 && chown taskgenie:taskgenie /data /work /mcp /projects \
 && chmod 0755 /run/taskgenie /run/taskgenie-mcp

COPY pyproject.toml README.md /tmp/taskgenie/
COPY taskgenie /tmp/taskgenie/taskgenie
RUN pip install --no-cache-dir /tmp/taskgenie && rm -rf /tmp/taskgenie

USER taskgenie
WORKDIR /home/taskgenie

# The model server runs on your machine (host.docker.internal from here).
# Sessions live in the /data volume (TaskGenie's alone), agents' scratch and
# the sessions' homes in /work (shared with the runner), deliverables in
# /projects (mount a folder of yours there).
ENV TASKGENIE_BASE_URL=http://host.docker.internal:1234/v1 \
    TASKGENIE_DATA_DIR=/data/.taskgenie \
    TASKGENIE_WORK_DIR=/work \
    TASKGENIE_EXEC_SOCKET=/run/taskgenie/exec.sock \
    TASKGENIE_MCP_SOCKET=/run/taskgenie-mcp/exec.sock \
    TASKGENIE_MCP_HOME=/mcp \
    TASKGENIE_PROJECTS_DIR=/projects \
    TASKGENIE_MCP_CONFIG=/config/mcp.json \
    TASKGENIE_WEB_HOST=0.0.0.0 \
    TASKGENIE_WEB_PORT=8765 \
    TASKGENIE_WEB_OPEN_BROWSER=false \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8765
ENTRYPOINT ["python", "-m", "taskgenie"]
CMD ["--serve", "--no-browser"]
