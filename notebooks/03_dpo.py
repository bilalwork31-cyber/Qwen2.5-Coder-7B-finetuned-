# %% [markdown]
# # Stage 03 — DPO (optional preference tuning)
# Sharpens the agentic discipline (explore-before-edit, run-tests-before-finish)
# using the pairs from `data/build_dpo_dataset.py`. Continues from the SFT adapters.
# Cheap: 1 epoch, low LR. Skip if you're VRAM/time constrained — SFT alone is the
# main win.

# %%
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "..", "src"))
from config import Config
cfg = Config.from_env()

# %%
import torch
from unsloth import FastLanguageModel, PatchDPOTrainer
PatchDPOTrainer()   # must be called before DPOTrainer import/use

# Load SFT adapters on top of the 4-bit base (continue training).
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=cfg.adapter_dir,        # adapters saved by stage 02
    max_seq_length=cfg.max_seq_length,
    dtype=None, load_in_4bit=cfg.load_in_4bit,
)
model = FastLanguageModel.get_peft_model(
    model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
    target_modules=list(cfg.target_modules), bias="none",
    use_gradient_checkpointing=cfg.use_gradient_checkpointing, random_state=cfg.seed,
)

# %% [markdown]
# ## Render pairs -> {prompt, chosen, rejected} text via the chat template

# %%
from datasets import load_dataset

def render(rec):
    prompt = tokenizer.apply_chat_template(
        rec["prompt"], tools=None, tokenize=False, add_generation_prompt=True)
    def tail(msg):
        # render a single assistant turn (content + any tool_calls) without the prompt
        full = tokenizer.apply_chat_template(
            rec["prompt"] + [msg], tools=None, tokenize=False, add_generation_prompt=False)
        return full[len(tokenizer.apply_chat_template(rec["prompt"], tokenize=False, add_generation_prompt=False)):]
    return {"prompt": prompt, "chosen": tail(rec["chosen_message"]),
            "rejected": tail(rec["rejected_message"])}

raw = load_dataset("json", data_files=cfg.dpo_file, split="train")
ds = raw.map(render, remove_columns=raw.column_names)
print(len(ds), "pairs"); print("CHOSEN:", ds[0]["chosen"][:300])

# %%
from trl import DPOTrainer, DPOConfig

args = DPOConfig(
    output_dir=os.path.join(cfg.out_dir, "dpo_adapters"),
    per_device_train_batch_size=1, gradient_accumulation_steps=cfg.grad_accum,
    num_train_epochs=cfg.dpo_epochs, learning_rate=cfg.dpo_lr, beta=cfg.dpo_beta,
    lr_scheduler_type="cosine", warmup_ratio=0.05, optim=cfg.optim,
    fp16=True, bf16=False, logging_steps=10, seed=cfg.seed, report_to="none",
    max_length=cfg.max_seq_length, max_prompt_length=cfg.max_seq_length // 2,
)
trainer = DPOTrainer(model=model, ref_model=None, args=args,
                     train_dataset=ds, processing_class=tokenizer)
trainer.train()

# %%
# Save DPO adapters + refreshed merged16 (overwrites SFT merge so downstream uses DPO).
model.save_pretrained(os.path.join(cfg.out_dir, "dpo_adapters"))
model.save_pretrained_merged(cfg.merged_dir, tokenizer, save_method="merged_16bit")
print("DPO done -> merged16 refreshed at", cfg.merged_dir)
