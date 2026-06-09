# %% [markdown]
# # Stage 02 — QLoRA SFT with Unsloth (single T4/P100)
# Paste cells into a Kaggle notebook (GPU T4) or run `python notebooks/02_train_qlora.py`.
# Produces: LoRA adapters (`out/adapters`) + a merged fp16 model (`out/merged16`)
# for stages 03 (DPO), 04 (eval), 05 (GGUF).
#
# Key correctness point: loss is **masked to assistant turns only** (incl. `<think>`
# and `<tool_call>` spans) via `train_on_responses_only`. User + tool-result tokens
# are ignored. T4 has no bf16 → we run fp16 (Unsloth auto-detects).

# %%
import os, sys
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
# pip install -q -U unsloth trl peft transformers accelerate bitsandbytes datasets orjson
sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "..", "src"))
from config import Config
cfg = Config.from_env()
print("track:", cfg.track, "| base:", cfg.base_model, "| seq:", cfg.max_seq_length)

# %%
import torch
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=cfg.base_model,
    max_seq_length=cfg.max_seq_length,
    dtype=None,                 # None -> fp16 on T4 (no bf16 on compute 7.5)
    load_in_4bit=cfg.load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=cfg.lora_r,
    lora_alpha=cfg.lora_alpha,
    lora_dropout=cfg.lora_dropout,
    target_modules=list(cfg.target_modules),
    bias="none",
    use_gradient_checkpointing=cfg.use_gradient_checkpointing,
    random_state=cfg.seed,
    use_rslora=False,
)

# %% [markdown]
# ## Format records with the Qwen tool-calling chat template
# Each record is `{"messages":[...], "tools":[...]}`. We pass `tools` to the
# template only when the trajectory actually uses tool calls (agentic samples),
# so pure-reasoning samples keep their lean system prompt.

# %%
from datasets import load_dataset

def formatting(rec):
    msgs = rec["messages"]
    uses_tools = any(m.get("tool_calls") for m in msgs)
    tools = rec.get("tools") if uses_tools else None
    text = tokenizer.apply_chat_template(
        msgs, tools=tools, tokenize=False, add_generation_prompt=False,
    )
    return {"text": text}

raw = load_dataset("json", data_files=cfg.sft_file, split="train")
ds = raw.map(formatting, remove_columns=raw.column_names, num_proc=2)
print("examples:", len(ds))
print(ds[0]["text"][:1200])

# %%
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

args = SFTConfig(
    output_dir=cfg.adapter_dir,
    per_device_train_batch_size=cfg.per_device_batch,
    gradient_accumulation_steps=cfg.grad_accum,
    warmup_ratio=cfg.warmup_ratio,
    num_train_epochs=cfg.sft_epochs,
    learning_rate=cfg.sft_lr,
    lr_scheduler_type=cfg.lr_scheduler,
    weight_decay=cfg.weight_decay,
    optim=cfg.optim,
    fp16=True, bf16=False,                 # T4: fp16 only
    logging_steps=10,
    save_strategy="epoch",
    seed=cfg.seed,
    report_to="none",
    dataset_text_field="text",
    max_seq_length=cfg.max_seq_length,
    packing=False,                          # off -> correct assistant-only masking
    dataset_num_proc=2,
    neftune_noise_alpha=cfg.neftune_noise_alpha,
)

trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=args)

# Mask loss to assistant spans only (Qwen2.5 markers). Tool results render inside
# a user turn (<tool_response>) and are therefore masked too — exactly what we want.
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

# %% [markdown]
# ### Sanity-check the mask (labels should be -100 except on assistant tokens)

# %%
ex = trainer.train_dataset[0]
labels = ex["labels"]
kept = sum(1 for t in labels if t != -100)
print(f"label tokens kept (trained): {kept}/{len(labels)}  ({kept/len(labels):.1%})")
assert 0 < kept < len(labels), "masking looks wrong — check chat markers"

# %%
import gc; gc.collect(); torch.cuda.empty_cache()
stats = trainer.train()
print(stats.metrics)

# %% [markdown]
# ## Save adapters + a merged fp16 model
# Merged fp16 is what stage 04 (eval) and stage 05 (GGUF) consume.

# %%
model.save_pretrained(cfg.adapter_dir)
tokenizer.save_pretrained(cfg.adapter_dir)
print("adapters ->", cfg.adapter_dir)

model.save_pretrained_merged(cfg.merged_dir, tokenizer, save_method="merged_16bit")
print("merged16 ->", cfg.merged_dir)

# %% [markdown]
# Next: `03_dpo.py` (optional) or straight to `04_eval.py`.
