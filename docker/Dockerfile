# Crabline v2 sandbox — all three CLI agents in one image
FROM node:22-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl python3 python3-pip python3-venv ripgrep ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/local/bin/python

# Install CLI agents
RUN npm install -g @anthropic-ai/claude-code@latest
RUN npm install -g @google/gemini-cli@latest
RUN npm install -g @openai/codex@latest

RUN mkdir -p /root/.gemini /root/.claude /root/.codex /root/.config

WORKDIR /workspace

ENV CLAUDE_CODE_SKIP_FIRST_RUN=1
ENV CI=true

ENTRYPOINT []
