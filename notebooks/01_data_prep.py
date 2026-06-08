# %% [markdown]
# # Stage 01 — Build the training data
# Downloads + filters open agentic datasets, (optionally) runs the Claude
# distillation loop, then unifies everything into `data/sft.jsonl` + `data/dpo.jsonl`.
#
# On Kaggle: add the repo as a dataset/utility, enable Internet, GPU not required here.
# For a fast smoke run set `SCALE=0.05`. For the Opus loop set `ANTHROPIC_API_KEY`.

# %%
import os, sys, subprocess
sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "..", "src"))
# pip install -q datasets huggingface_hub orjson anthropic tqdm

SCALE = float(os.environ.get("QCA_SCALE", "1.0"))     # 0.05 for a quick smoke test
RUN_DISTILL = bool(os.environ.get("ANTHROPIC_API_KEY")) and not os.environ.get("QCA_NO_DISTILL")
DISTILL_N = int(os.environ.get("QCA_DISTILL_N", "400"))

def run(cmd):
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=False)

# %% [markdown]
# ## 1) Open datasets -> normalized shards (data/raw/*.jsonl)

# %%
run([sys.executable, "data/download_open_datasets.py", "--scale", str(SCALE)])

# %% [markdown]
# ## 2) Targeted distillation (two interchangeable paths -> data/raw/distill_*.jsonl)
#
# **Path A — Claude Code sub-agents (default, NO API key).** Inside a Claude Code
# session, ask the assistant to "generate N trajectories" — it fans out sub-agents
# using `data/prompts/trajectory_author.md`, each writing one JSON to
# `data/staging/`. Then run the COLLECTOR below to quality-filter + fold them in.
# This cell just runs the collector on whatever is already staged.
#
# **Path B — Anthropic API.** If `ANTHROPIC_API_KEY` is set, scale generation with
# `data/distill_opus.py --batch` (Batch API, -50%). Same output format.
#
# Both feed `build_sft_dataset.py` automatically (it globs data/raw/*.jsonl).

# %%
import glob
if glob.glob("data/staging/*.json"):
    run([sys.executable, "data/distill_claudecode.py"])    # Path A: collect staged sub-agent trajectories
else:
    print("no data/staging/*.json yet -> ask the assistant to generate trajectories (Path A),")
    print("or set ANTHROPIC_API_KEY and use Path B below.")

if RUN_DISTILL:
    run([sys.executable, "data/distill_opus.py", "--n", str(DISTILL_N), "--batch"])  # Path B
else:
    print("ANTHROPIC_API_KEY unset -> skipping API distillation (Path B).")

# %% [markdown]
# ## 3) Unify -> sft.jsonl, then DPO pairs -> dpo.jsonl

# %%
run([sys.executable, "data/build_sft_dataset.py"])
run([sys.executable, "data/build_dpo_dataset.py"])

# %%
from config import Config
cfg = Config.from_env()
for p in (cfg.sft_file, cfg.dpo_file):
    n = sum(1 for _ in open(p, "rb")) if os.path.exists(p) else 0
    print(f"{p}: {n} rows")
print("\nNext: 02_train_qlora.py")
