# Image for DockerSandbox: the agent's commands and the hidden tests run here with --network none,
# so everything a repo's test_cmd needs must be baked in at build time.
#   docker build -f docker/sandbox.Dockerfile -t repo-fix-sandbox:py3.12 .
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "pytest>=8"
# Node.js and npm for JavaScript / TypeScript repos (jest, vitest, eslint, prettier, tsc), copied
# from the official image rather than Debian's older nodejs package.
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22-bookworm-slim /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && node --version && npm --version
# DockerSandbox runs commands as the host uid (so files in the bind mount stay owned by the host
# user); give that arbitrary uid a writable HOME and let git trust the mounted repo.
# A JS repo's packages are installed at /workspace/node_modules (envsetup.py): node finds them by
# walking up from /workspace/repo, and their tools are on PATH.
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 \
    PATH=/workspace/node_modules/.bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false
RUN git config --system safe.directory '*' \
 && echo 'export PATH=/workspace/node_modules/.bin:$PATH' > /etc/profile.d/repofix-node.sh
# (the sandbox runs `bash -lc`, and a login shell resets PATH in /etc/profile before profile.d)
WORKDIR /workspace/repo
