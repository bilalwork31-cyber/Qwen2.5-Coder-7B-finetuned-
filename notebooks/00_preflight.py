# %% [markdown]
# # Stage 00 — PREFLIGHT (run this before the real training run)
# Goal: make the one expensive run BORING. This validates the entire
# env -> load -> format -> mask -> train -> merge -> GGUF chain on a tiny slice
# (~20 steps, ~10-15 min on a T4) so the real `02_train_qlora.py` run cannot fail
# on a version/API/template surprise. If every check below is GREEN, proceed.

# %%
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "src")); sys.path.insert(0, os.path.join(os.getcwd(), "..", "src"))
from config import Config
cfg = Config.from_env()
FAILS = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: FAILS.append(name)

# %% [markdown]
# ## 1) Environment (T4 has no bf16 -> we expect fp16; that's fine)

# %%
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
check("cuda available", torch.cuda.is_available())
print("bf16 supported:", torch.cuda.is_bf16_supported(), "(False on T4 — expected; we use fp16)")
import importlib
for pkg in ["unsloth", "trl", "peft", "transformers", "bitsandbytes", "datasets"]:
    try:
        m = importlib.import_module(pkg); print(f"  {pkg:14s} {getattr(m,'__version__','?')}")
    except Exception as e:
        check(f"import {pkg}", False); print("   ", e)

# %% [markdown]
# ## 2) Data present? (preflight runs on whatever sft.jsonl exists — even the seed)

# %%
n_sft = sum(1 for l in open(cfg.sft_file, "rb") if l.strip()) if os.path.exists(cfg.sft_file) else 0
print("sft.jsonl rows:", n_sft)
check("sft.jsonl has >=16 rows for smoke", n_sft >= 16)

# %% [markdown]
# ## 3) Load base 4-bit + attach LoRA

# %%
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=cfg.base_model, max_seq_length=cfg.max_seq_length,
    dtype=None, load_in_4bit=cfg.load_in_4bit)
model = FastLanguageModel.get_peft_model(
    model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
    target_modules=list(cfg.target_modules), bias="none",
    use_gradient_checkpointing=cfg.use_gradient_checkpointing, random_state=cfg.seed)
check("model + LoRA loaded", True)

# %% [markdown]
# ## 4) Template renders tools, and assistant-only masking is non-trivial
# This is the check that most often catches a problem: if the Qwen tool-calling
# template or the response markers are wrong, the mask is empty and the run is wasted.

# %%
from datasets import load_dataset
def formatting(rec):
    msgs = rec["messages"]
    uses_tools = any(m.get("tool_calls") for m in msgs)
    return {"text": tokenizer.apply_chat_template(
        msgs, tools=rec.get("tools") if uses_tools else None,
        tokenize=False, add_generation_prompt=False)}
raw = load_dataset("json", data_files=cfg.sft_file, split="train")
ds = raw.map(formatting, remove_columns=raw.column_names)
sample = ds[0]["text"]
check("template emitted a tool_call block", ("<tool_call>" in sample) or ("tool_call" in sample.lower()))
check("template emitted a <think> block", "<think>" in sample)

from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
args = SFTConfig(
    output_dir=os.path.join(cfg.out_dir, "preflight"),
    per_device_train_batch_size=1, gradient_accumulation_steps=2,
    max_steps=20, learning_rate=cfg.sft_lr, lr_scheduler_type="cosine",
    warmup_ratio=0.0, optim=cfg.optim, fp16=True, bf16=False, logging_steps=5,
    seed=cfg.seed, report_to="none", dataset_text_field="text",
    max_seq_length=cfg.max_seq_length, packing=False, dataset_num_proc=1)
trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=args)
trainer = train_on_responses_only(trainer,
    instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

ex = trainer.train_dataset[0]; labels = ex["labels"]
kept = sum(1 for t in labels if t != -100)
print(f"trained label tokens: {kept}/{len(labels)} ({kept/len(labels):.1%})")
check("assistant-only mask is non-trivial", 0 < kept < len(labels))

# %% [markdown]
# ## 5) Train 20 steps (does the loss move and the loop not OOM?)

# %%
import gc; gc.collect(); torch.cuda.empty_cache()
stats = trainer.train()
loss = stats.metrics.get("train_loss")
print("train_loss:", loss, "| peak GPU GB:", round(torch.cuda.max_memory_allocated()/1e9, 2))
check("training ran 20 steps", loss is not None and loss == loss)  # not NaN

# %% [markdown]
# ## 6) Save merged16 + a GGUF q4 (validates the export path used at deploy)

# %%
sm = os.path.join(cfg.out_dir, "preflight_merged")
model.save_pretrained_merged(sm, tokenizer, save_method="merged_16bit")
check("merged_16bit save works", os.path.isdir(sm))
try:
    gg = os.path.join(cfg.out_dir, "preflight_gguf")
    model.save_pretrained_gguf(gg, tokenizer, quantization_method=["q4_k_m"])
    files = [f for f in os.listdir(gg) if f.endswith(".gguf")]
    print("gguf:", files)
    check("gguf q4_k_m export works", bool(files))
except Exception as e:
    print("gguf export note:", e); check("gguf q4_k_m export works", False)

# %% [markdown]
# ## VERDICT

# %%
if FAILS:
    print("PREFLIGHT FAILED on:", FAILS)
    print("-> fix these BEFORE the real run. Most common: bump `unsloth`/`trl`, or adjust")
    print("   SFTConfig arg names; empty mask -> check the chat-template markers in §4.")
else:
    print("ALL GREEN. The full chain works. Next:")
    print("  1) scale data: run 01_data_prep.py (open datasets + more distilled trajectories)")
    print("  2) run 02_train_qlora.py for the real run (delete out/preflight* first to free disk)")
