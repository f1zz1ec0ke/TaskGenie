# TaskGenie in a container: its agents' code (exec_code / exec_workspace,
# MCP servers) runs in here, with only the projects folder from your machine
# -- not your files, credentials or accounts. See compose.yaml to run it, and
# README.md (Safety) for what this does and doesn't protect.
#
#   docker build -t taskgenie .
#   docker build -t taskgenie --build-arg WITH_NODE=true .     # agents get node/npm too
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
ARG EXTRA_APT=""
ARG EXTRA_PIP=""
ARG EXTRA_NPM=""

# What snippets use day to day: fetching (curl, wget), data (jq, sqlite3),
# archives, search, processes; a C toolchain (a package without a prebuilt
# wheel, or with native code, builds from source); and Tk with a virtual
# display, so a desktop program (tkinter, pygame) runs under xvfb-run.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ca-certificates curl wget jq sqlite3 zip unzip xz-utils ripgrep procps \
      build-essential cmake pkg-config libtk8.6 xvfb xauth \
 && if [ "$WITH_NODE" = "true" ]; then apt-get install -y --no-install-recommends nodejs npm; fi \
 && if [ -n "$EXTRA_APT" ]; then apt-get install -y --no-install-recommends $EXTRA_APT; fi \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system init.defaultBranch main

# A real browser for testing web deliverables: Python Playwright and its
# Chromium (with the system libraries it needs), where every user can run it.
# Snippets get PLAYWRIGHT_BROWSERS_PATH, so they find it.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright
RUN if [ "$WITH_BROWSER" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends libatomic1 \
      && pip install --no-cache-dir "playwright==${PLAYWRIGHT_VERSION}" \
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
# `python -m playwright`). NODE_PATH: `require` finds them from any folder.
ENV NODE_PATH=/usr/local/lib/node_modules
RUN if [ "$WITH_NODE" = "true" ]; then \
      if [ "$WITH_BROWSER" = "true" ]; then \
        rm -f /usr/local/bin/playwright; \
        runner="@playwright/test@${PLAYWRIGHT_NODE_VERSION}"; \
      fi \
      && npm install -g --no-fund --no-audit typescript $runner $EXTRA_NPM \
      && npm cache clean --force; \
    fi

# Nothing runs as root. (/data and /projects belong to it: a volume takes
# its owner from the image's folder.)
RUN useradd --create-home --uid 1000 taskgenie  && mkdir -p /data /projects /config  && chown taskgenie:taskgenie /data /projects

COPY pyproject.toml README.md /tmp/taskgenie/
COPY taskgenie /tmp/taskgenie/taskgenie
RUN pip install --no-cache-dir /tmp/taskgenie && rm -rf /tmp/taskgenie

USER taskgenie
WORKDIR /home/taskgenie

# The model server runs on your machine (host.docker.internal from here).
# Sessions and scratch live in the /data volume, deliverables in /projects
# (mount a folder of yours there). Agents' code runs in this container: the
# Docker snippet sandbox (TASKGENIE_EXEC_SANDBOX=docker) is for running
# TaskGenie directly on your machine instead.
ENV TASKGENIE_BASE_URL=http://host.docker.internal:1234/v1 \
    TASKGENIE_DATA_DIR=/data/.taskgenie \
    TASKGENIE_PROJECTS_DIR=/projects \
    TASKGENIE_MCP_CONFIG=/config/mcp.json \
    TASKGENIE_WEB_HOST=0.0.0.0 \
    TASKGENIE_WEB_PORT=8765 \
    TASKGENIE_WEB_OPEN_BROWSER=false \
    TASKGENIE_EXEC_SANDBOX=none \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8765
ENTRYPOINT ["python", "-m", "taskgenie"]
CMD ["--serve", "--no-browser"]
