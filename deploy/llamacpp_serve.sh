#!/usr/bin/env bash
# Serve the GGUF as an OpenAI-compatible endpoint for OpenCode / Aider / evals.
# --jinja keeps the Qwen2.5 tool-calling chat template so tool_calls work end-to-end.
set -euo pipefail

MODEL="${1:-./out/gguf/model-q4_k_m.gguf}"
CTX="${CTX:-32768}"          # 7B q4 fits 32k on 16GB; lower for the 14B
PORT="${PORT:-8080}"

# Build once: git clone https://github.com/ggerganov/llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build -j
# Then llama-server is at ./llama.cpp/build/bin/llama-server
llama-server \
  -m "$MODEL" \
  -c "$CTX" \
  -ngl -1 \
  --host 127.0.0.1 \
  --port "$PORT" \
  --jinja \
  --chat-template-kwargs '{"enable_thinking": true}' \
  -a qwen-coder-agent

# Endpoint: http://127.0.0.1:8080/v1   (api key: anything)
