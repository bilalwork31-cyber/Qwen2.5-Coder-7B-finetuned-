# Deploying qwen-coder-agent to OpenCode

The model is trained to drive the exact tool harness OpenCode/Claude-Code use
(`read · grep · glob · ls · edit · write · bash · finish`) and to think inside
`<think>…</think>` before each tool call — so behavior transfers directly.

## 0. Export + serve

From stage 05 you have `out/gguf/model-q4_k_m.gguf`. Serve it as an
OpenAI-compatible endpoint (tool-calling enabled):

```bash
# Option A — llama.cpp (recommended; --jinja preserves the tool-call template)
bash deploy/llamacpp_serve.sh ./out/gguf/model-q4_k_m.gguf
# -> http://127.0.0.1:8080/v1

# Option B — Ollama
ollama create qwen-coder-agent -f deploy/Modelfile
ollama serve            # -> http://127.0.0.1:11434/v1
```

Sizing on 16 GB: 7B q4_k_m ≈ 4.5 GB → 32k context easily. 14B q4_k_m ≈ 9 GB →
use `-c 16384`. For the 30B-A3B deploy-only track, use **2×T4** (≈18 GB weights).

## 1. Point OpenCode at it

OpenCode reads `~/.config/opencode/config.json` (or `opencode.json` in the project).
Add a local OpenAI-compatible provider:

```jsonc
{
  "provider": {
    "qwen-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen Coder Agent (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "sk-local"
      },
      "models": {
        "qwen-coder-agent": {
          "name": "qwen-coder-agent",
          "tools": true,
          "reasoning": true,
          "options": { "temperature": 0.0 }
        }
      }
    }
  },
  "model": "qwen-local/qwen-coder-agent"
}
```

Then:

```bash
opencode            # picks up the default model above
# or per-session:
opencode --model qwen-local/qwen-coder-agent
```

## 2. Notes for best results

- **Keep `--jinja` / the GGUF template** so OpenCode's tool calls map to the
  model's `<tool_call>` format. Without it, tool-calling silently degrades to
  text.
- **Greedy decoding** (`temperature 0.0`) for reproducible agent runs; bump to
  0.2 only if you want exploration diversity.
- **Context**: agentic repo work eats context fast. 32k (7B) is the sweet spot;
  enable OpenCode's context compaction for long sessions.
- The model emits `<think>` blocks — OpenCode renders these as reasoning; they
  are not tool calls and won't be executed.

## 3. Aider (alternative client)

```bash
export OPENAI_API_BASE=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=sk-local
aider --model openai/qwen-coder-agent --edit-format diff
```

## 4. Sanity check

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen-coder-agent",
  "messages":[{"role":"user","content":"List the files, then read README.md"}],
  "tools":[{"type":"function","function":{"name":"ls","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]
}'
```
You should see a `tool_calls` entry calling `ls`.
