# ============================================================================
# QCA — Qwen-Coder-Agent : all-in-one Kaggle training notebook
# ============================================================================
# KAGGLE UI SETTINGS (right-hand panel) BEFORE RUNNING — THIS IS THE IMPORTANT PART:
#   • Accelerator : "GPU T4 x2"      <-- MUST. Do NOT use P100 (sm_60 is unsupported -> CUDA fails).
#   • Internet    : On
#   • Persistence : (optional) Variables & Files off is fine
#
# HOW TO RUN (do it once):
#   1) Set SMOKE = True, Run All. ~20 min. If it prints "ALL GREEN ✅" and lists a .gguf, the
#      whole chain (train + mask + export) works on this box.
#   2) Set SMOKE = False, Run All again. ~4-6 h. That's the real run.
#   3) When done, "Save Version" (commit) to persist /kaggle/working/gguf/*.gguf, then download it
#      from the notebook's Output tab.  (Cell 1 = install, Cell 2 = everything.)
# ============================================================================

# ----------------------------- CELL 1 : install ----------------------------
import os
os.system("pip install -q unsloth")
print("install done")


# ----------------------------- CELL 2 : pipeline ----------------------------
SMOKE = True   # True = 20-step validation (~20 min). Flip to False for the real 2-epoch run.

import os, json, gc, random
import torch

assert torch.cuda.is_available(), "No GPU. Set Accelerator to 'GPU T4 x2'."
NAME, CAP = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
print("GPU:", NAME, CAP)
assert CAP >= (7, 0), (f"GPU {NAME} capability {CAP} is unsupported by PyTorch/Unsloth. "
                       f"Set Accelerator to 'GPU T4 x2' (NOT P100) and re-run.")

from unsloth import FastLanguageModel
from datasets import load_dataset, Dataset

BASE = "unsloth/Qwen2.5-Coder-7B-Instruct"
SEQ = 4096
model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=SEQ, dtype=None, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=32, lora_alpha=64, lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none", use_gradient_checkpointing="unsloth", random_state=3407)

# ---- canonical agent harness (system prompt + 8 tools) ----
SYSTEM_PROMPT = ("You are an autonomous software engineering agent working in a real repository. "
    "Explore before editing (ls/glob/grep/read), reproduce the problem, make the smallest correct "
    "change (prefer search/replace edits), verify by running tests, then finish. Think inside "
    "<think>...</think> before each tool call. Make exactly one tool call per step.")
def _t(n, d, p, r):
    return {"type": "function", "function": {"name": n, "description": d,
            "parameters": {"type": "object", "properties": p, "required": r}}}
TOOLS = [
    _t("read", "Read a file with line numbers.", {"path": {"type": "string"}}, ["path"]),
    _t("grep", "Regex search.", {"pattern": {"type": "string"}}, ["pattern"]),
    _t("glob", "Find files by glob.", {"pattern": {"type": "string"}}, ["pattern"]),
    _t("ls", "List a directory.", {"path": {"type": "string"}}, []),
    _t("edit", "Search/replace in a file.", {"path": {"type": "string"},
        "old_string": {"type": "string"}, "new_string": {"type": "string"}},
        ["path", "old_string", "new_string"]),
    _t("write", "Create/overwrite a file.", {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"]),
    _t("bash", "Run a shell command.", {"command": {"type": "string"}}, ["command"]),
    _t("finish", "Finish with a summary.", {"summary": {"type": "string"}}, ["summary"]),
]

def norm_role(r):
    return {"human": "user", "gpt": "assistant", "model": "assistant", "function": "tool",
            "observation": "tool"}.get((r or "").lower(), r)

def coerce_msgs(raw):
    out = []
    for m in raw:
        role = norm_role(m.get("role") or m.get("from"))
        content = m.get("content") if "content" in m else m.get("value", "")
        if isinstance(content, list):
            content = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        msg = {"role": role, "content": content or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        out.append(msg)
    if not out or not any(x["role"] == "assistant" for x in out):
        return None
    if out[0]["role"] != "system":
        out.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    else:
        out[0]["content"] = SYSTEM_PROMPT
    return out

def first(d, *ks):
    for k in ks:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None

samples = []
def add(msgs, agentic):
    if msgs:
        samples.append({"messages": msgs, "agentic": agentic})

HARD_CAP = 64 if SMOKE else 9000
def take(name, fn, cap):
    n0 = len(samples)
    try:
        fn(min(cap, HARD_CAP))
    except Exception as e:
        print(f"  [{name}] skipped: {type(e).__name__}: {str(e)[:140]}")
    print(f"  [{name}] +{len(samples) - n0}  (total {len(samples)})")

# agentic trajectory sets (rendered WITH tools); keep resolved rows when labelled
def traj_loader(repo, split="train"):
    def f(cap):
        ds = load_dataset(repo, split=split, streaming=True)
        c = 0
        for ex in ds:
            if c >= cap:
                break
            rk = next((k for k in ("resolved", "is_resolved", "success") if k in ex), None)
            if rk is not None and not bool(ex[rk]):
                continue
            raw = first(ex, "messages", "conversations", "conversation", "trajectory")
            if not isinstance(raw, list):
                continue
            m = coerce_msgs(raw)
            if m:
                add(m, True); c += 1
    return f

# ---- (optional) YOUR Claude/sub-agent distilled trajectories ----
# Upload data/raw/distill_claudecode.jsonl as a Kaggle Dataset, then "Add Input" to this
# notebook. We auto-find it under /kaggle/input regardless of the dataset's name. These 55
# are always included (not subject to the open-data caps) since they're your highest-signal,
# in-harness samples.
import glob as _glob
print("=== /kaggle/input contents (what's actually attached) ===")
_any = False
for _r, _d, _f in os.walk("/kaggle/input"):
    for _x in _f:
        print("   ", os.path.join(_r, _x)); _any = True
if not _any:
    print("    (empty) -> dataset NOT attached. Click '+ Add Input' -> Your Datasets -> select it.")
# robust: load ANY *.jsonl under /kaggle/input whose rows look like our records ("messages")
n0 = len(samples)
for _p in _glob.glob("/kaggle/input/**/*.jsonl", recursive=True):
    try:
        rec0 = json.loads(open(_p, encoding="utf-8").readline())
    except Exception:
        continue
    if not (isinstance(rec0, dict) and "messages" in rec0):
        continue
    for line in open(_p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        msgs = rec.get("messages")
        if msgs and any(m.get("role") == "assistant" for m in msgs):
            add(msgs, True)   # agentic -> rendered with the 8-tool schema
    print(f"    loaded distilled from {_p}")
print(f"  [distill] +{len(samples)-n0} rows")

print("downloading datasets ...")
take("swe_smith",  traj_loader("SWE-bench/SWE-smith-trajectories", "tool"), 5000)            # split is 'tool'
take("swe_rebench", traj_loader("nebius/SWE-rebench-openhands-trajectories"), 6000)
take("swe_hero",   traj_loader("nvidia/SWE-Hero-openhands-trajectories"), 3000)
take("swe_gym",    traj_loader("SWE-Gym/OpenHands-SFT-Trajectories", "train.success.oss"), 491)  # split name

# instruction-coding (rendered WITHOUT tools)
def cff(cap):
    ds = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
    c = 0
    for ex in ds:
        if c >= cap:
            break
        q = first(ex, "query", "instruction"); a = first(ex, "answer", "response", "output")
        if not q or not a:
            continue
        add([{"role": "system", "content": "You are a helpful expert programmer."},
             {"role": "user", "content": str(q)}, {"role": "assistant", "content": str(a)}], False)
        c += 1
take("code_feedback", cff, 1500)

assert samples, "No samples loaded — check Internet is ON."
random.seed(3407); random.shuffle(samples)

# ---- format with Qwen chat template (+tools only for agentic), length-filter ----
def fmt(r):
    return {"text": tok.apply_chat_template(
        r["messages"], tools=(TOOLS if r["agentic"] else None),
        tokenize=False, add_generation_prompt=False)}
ds = Dataset.from_list(samples).map(fmt, remove_columns=["messages", "agentic"])
ds = ds.filter(lambda r: len(tok(r["text"]).input_ids) <= SEQ)
print("training examples after length filter:", len(ds))
print("---- sample ----\n", ds[0]["text"][:900])

# ---- trainer with assistant-only loss masking ----
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
args = SFTConfig(
    output_dir="/kaggle/working/out",
    per_device_train_batch_size=1, gradient_accumulation_steps=8, warmup_ratio=0.03,
    num_train_epochs=(1 if SMOKE else 2), max_steps=(20 if SMOKE else -1),
    learning_rate=2e-4, lr_scheduler_type="cosine", weight_decay=0.01, optim="adamw_8bit",
    fp16=True, bf16=False, logging_steps=10, seed=3407, report_to="none",
    dataset_text_field="text", max_seq_length=SEQ, packing=False, dataset_num_proc=2,
    save_strategy="no")
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=args)
trainer = train_on_responses_only(trainer,
    instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

ex = trainer.train_dataset[0]; kept = sum(1 for t in ex["labels"] if t != -100)
print(f"MASK CHECK: trained {kept}/{len(ex['labels'])} tokens ({kept/max(1,len(ex['labels'])):.1%})")
assert 0 < kept < len(ex["labels"]), "MASK BROKEN — stop and report this output."

gc.collect(); torch.cuda.empty_cache()
stats = trainer.train()
print("train_loss:", stats.metrics.get("train_loss"),
      "| peak GPU GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))

# ---- save LoRA + export GGUF (q4_k_m) ----
# IMPORTANT: /kaggle/working is capped at ~20GB. The 16-bit merge (~15GB) + f16 GGUF
# intermediate (~15GB) overflow it -> do ALL heavy GGUF I/O in /tmp (~57GB ephemeral
# disk) and copy only the final ~4.5GB q4_k_m into /kaggle/working for download.
import glob, shutil
shutil.rmtree("/kaggle/working/gguf", ignore_errors=True)
shutil.rmtree("/tmp/qca_gguf", ignore_errors=True)

# tiny guaranteed deliverable
model.save_pretrained("/kaggle/working/lora_adapters"); tok.save_pretrained("/kaggle/working/lora_adapters")

# merge + convert + quantize entirely in /tmp (Unsloth appends "_gguf" to the dir name)
model.save_pretrained_gguf("/tmp/qca_gguf", tok, quantization_method="q4_k_m")

# keep only the final q4_k_m gguf in working (path-agnostic: Unsloth's dir naming varies)
os.makedirs("/kaggle/working/gguf", exist_ok=True)
found = glob.glob("/tmp/**/*.gguf", recursive=True)
print("gguf produced in /tmp:", found)
for f in found:
    if "q4_k_m" in f.lower():
        shutil.copy(f, "/kaggle/working/gguf/")
print("GGUF files:", [f for f in os.listdir("/kaggle/working/gguf") if f.endswith(".gguf")])
print("ALL GREEN ✅  (SMOKE=%s).  If SMOKE=True, set it to False and Run All again for the real run." % SMOKE)
