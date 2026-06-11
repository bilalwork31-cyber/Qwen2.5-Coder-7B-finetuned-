# %% [markdown]
# # Stage 04 — Evaluation
# Eval the *deployed artifact* (q4_k_m GGUF) so numbers reflect what you ship.
# Serve it with llama.cpp (OpenAI-compatible), then point each harness at it.
#
# Kaggle-feasibility:
#   * EvalPlus (HumanEval+/MBPP+), LiveCodeBench, RepoBench  -> run fully on Kaggle ✅
#   * Aider Polyglot                                         -> generation ok; scoring wants Docker ⚠️
#   * SWE-bench Verified/Lite                                -> generate predictions here ✅,
#                                                              SCORE off-Kaggle (Docker) via sb-cli/Modal
#
# Always report scores against a FIXED scaffold + decoding so gains are reproducible.

# %%
import os, sys, time, subprocess, urllib.request, socket
sys.path.insert(0, os.path.join(os.getcwd(), "src")); sys.path.insert(0, os.path.join(os.getcwd(), "..", "src"))
from config import Config
cfg = Config.from_env()
GGUF = os.path.join(cfg.gguf_dir, "model-q4_k_m.gguf")     # adjust to actual filename
PORT = 8080
BASE_URL = f"http://127.0.0.1:{PORT}/v1"

# %% [markdown]
# ## 1) Serve the GGUF (llama.cpp, OpenAI-compatible, tool-calling via --jinja)

# %%
def _port_open(p):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", p)) == 0

if not _port_open(PORT):
    # On Kaggle: `pip install llama-cpp-python[server]` or use a prebuilt llama-server.
    server = subprocess.Popen(
        ["python", "-m", "llama_cpp.server", "--model", GGUF,
         "--n_ctx", "32768", "--n_gpu_layers", "-1", "--port", str(PORT),
         "--chat_format", "qwen"],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        if _port_open(PORT): break
        time.sleep(2)
print("server up:", _port_open(PORT), "->", BASE_URL)
os.environ["OPENAI_API_BASE"] = BASE_URL
os.environ["OPENAI_BASE_URL"] = BASE_URL
os.environ["OPENAI_API_KEY"] = "sk-local"
MODEL = "qwen-coder-agent"

# %% [markdown]
# ## 2) EvalPlus — HumanEval+ / MBPP+ (regression guards; expect ~flat)
# `pip install "evalplus[vllm]"` then evaluate against the local OpenAI endpoint.

# %%
for ds in ["humaneval", "mbpp"]:
    subprocess.run(
        ["evalplus.evaluate", "--model", MODEL, "--dataset", ds,
         "--backend", "openai", "--base-url", BASE_URL, "--greedy"],
        check=False)

# %% [markdown]
# ## 3) LiveCodeBench (reasoning-coding; pin the release window you report)
# ```bash
# pip install git+https://github.com/LiveCodeBench/LiveCodeBench.git
# python -m lcb_runner.runner.main --model openai/qwen-coder-agent \
#   --base_url $OPENAI_API_BASE --scenario codegeneration --evaluate \
#   --release_version release_v5
# ```
# (Generation is the GPU cost; grading is a CPU sandbox — fine on Kaggle.)

# %% [markdown]
# ## 4) RepoBench (cross-file completion; no code execution)

# %%
subprocess.run([sys.executable, "eval/run_repobench.py", "--base-url", BASE_URL,
                "--model", MODEL, "--max", "500"], check=False)

# %% [markdown]
# ## 5) SWE-bench Verified — generate predictions HERE, score OFF-Kaggle
# Runs our agent loop (src/schema.py tools) against each instance to produce
# patches. Scoring needs Docker -> do it with sb-cli / Modal afterwards.

# %%
subprocess.run(
    [sys.executable, "eval/swebench_agent.py", "--base-url", BASE_URL, "--model", MODEL,
     "--dataset", "princeton-nlp/SWE-bench_Verified", "--max", "50",
     "--out", os.path.join(cfg.out_dir, "swebench_preds.jsonl")],
    check=False)

# %% [markdown]
# Then OFF-Kaggle (Docker host), score:
# ```bash
# pip install sb-cli
# sb submit --predictions_path swebench_preds.jsonl --run_id qca_v1 \
#   --dataset princeton-nlp/SWE-bench_Verified
# # or: python -m swebench.harness.run_evaluation --predictions_path ... --max_workers 8 --run_id qca_v1
# ```
#
# ## 6) Aider Polyglot
# Generation works against the local endpoint; the harness wants Docker to compile
# 6 languages. Run `./benchmark/benchmark.py qca --model openai/qwen-coder-agent
# --edit-format diff --threads 8` on a Docker-capable host (or skip container and
# run on a machine with the toolchains installed).
print("Eval pass complete. Compare each metric to the baseline table in README §5.")
