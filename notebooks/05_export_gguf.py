# %% [markdown]
# # Stage 05 — Export GGUF for llama.cpp / Ollama / OpenCode
# Quantizes the merged fp16 model to GGUF. q4_k_m is the deploy default (best
# size/quality on 16GB); q5_k_m if you have headroom; q8_0 for a quality reference.
#
# Unsloth builds llama.cpp under the hood and runs the quantize — no extra setup.

# %%
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "..", "src"))
from config import Config
cfg = Config.from_env()

# %%
from unsloth import FastLanguageModel

# Reload the merged fp16 model (full precision, not 4-bit) for clean quantization.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=cfg.merged_dir,
    max_seq_length=cfg.max_seq_length,
    dtype=None, load_in_4bit=False,
)

# %%
os.makedirs(cfg.gguf_dir, exist_ok=True)
# Export multiple quants in one call.
model.save_pretrained_gguf(
    cfg.gguf_dir, tokenizer,
    quantization_method=["q4_k_m", "q5_k_m", "q8_0"],
)
print("GGUF files:")
for f in sorted(os.listdir(cfg.gguf_dir)):
    p = os.path.join(cfg.gguf_dir, f)
    print(f"  {f:40s} {os.path.getsize(p)/1e9:.2f} GB")

# %% [markdown]
# ## Quick local smoke test (optional)
# ```bash
# # download model-q4_k_m.gguf from Kaggle output, then:
# llama-server -m model-q4_k_m.gguf -c 32768 --host 127.0.0.1 --port 8080 --jinja
# # --jinja preserves the Qwen tool-calling chat template so tool_calls work.
# ```
# Then point OpenCode at http://127.0.0.1:8080 — see deploy/opencode.md.

# %%
# (optional) push to the HF Hub
# from huggingface_hub import HfApi
# HfApi().upload_folder(folder_path=cfg.gguf_dir, repo_id="<you>/qwen-coder-agent-gguf",
#                       repo_type="model", token=os.environ["HF_TOKEN"])
print("Done. Deploy: deploy/opencode.md")
