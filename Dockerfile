# TaskGenie in a container: its agents' code (exec_code / exec_workspace,
# MCP servers) runs in here, with only the projects folder from your machine
# -- not your files, credentials or accounts. See compose.yaml to run it, and
# README.md (Safety) for what this does and doesn't protect.
#
#   docker build -t taskgenie .
#   docker build -t taskgenie --build-arg WITH_NODE=true .     # agents get node/npm too
#   docker build -t taskgenie --build-arg WITH_BROWSER=true .  # and a real headless
#                                      browser (Playwright + Chromium, ~1.1 GB more)
FROM python:3.12-slim

ARG WITH_NODE=false
ARG WITH_BROWSER=false
ARG PLAYWRIGHT_VERSION=1.65.3
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && if [ "$WITH_NODE" = "true" ]; then apt-get install -y --no-install-recommends nodejs npm; fi \
 && rm -rf /var/lib/apt/lists/*

# A real browser for testing web deliverables: Python Playwright and its
# Chromium (with the system libraries it needs), where every user can run it.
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
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8765
ENTRYPOINT ["python", "-m", "taskgenie"]
CMD ["--serve", "--no-browser"]
