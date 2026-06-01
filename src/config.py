"""Central configuration for the Qwen-Coder-Agent distillation pipeline.

Single source of truth for model choice, paths, LoRA, and teacher settings.
Override any field via environment variables (see `from_env`) so the same
notebooks run unchanged on Kaggle, Colab, or locally.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict


# --------------------------------------------------------------------------- #
# Base model tracks. Pick with QCA_TRACK env var: "primary" | "capability".
# --------------------------------------------------------------------------- #
TRACKS = {
    # Default: trains with headroom on one T4, deploys q4 with 32k context.
    "primary": {
        "base_model": "unsloth/Qwen2.5-Coder-7B-Instruct",  # unsloth 4bit-ready mirror
        "max_seq_length": 4096,
        "lora_r": 32,
        "lora_alpha": 64,
        "grad_accum": 16,
    },
    # Max capability that still QLoRA-trains on one T4 (tighter: bs=1, shorter seq).
    "capability": {
        "base_model": "unsloth/Qwen2.5-Coder-14B-Instruct",
        "max_seq_length": 3072,
        "lora_r": 16,
        "lora_alpha": 32,
        "grad_accum": 32,
    },
}


@dataclass
class Config:
    # ---- model / track -------------------------------------------------- #
    track: str = "primary"
    base_model: str = "unsloth/Qwen2.5-Coder-7B-Instruct"
    max_seq_length: int = 4096
    load_in_4bit: bool = True

    # ---- LoRA ----------------------------------------------------------- #
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    target_modules: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    use_gradient_checkpointing: str = "unsloth"

    # ---- SFT training --------------------------------------------------- #
    sft_epochs: float = 2.0
    sft_lr: float = 2e-4
    per_device_batch: int = 1
    grad_accum: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    lr_scheduler: str = "cosine"
    optim: str = "adamw_8bit"
    neftune_noise_alpha: float = 5.0
    packing: bool = True
    seed: int = 3407

    # ---- DPO ------------------------------------------------------------ #
    dpo_epochs: float = 1.0
    dpo_lr: float = 5e-6
    dpo_beta: float = 0.1

    # ---- data sizing (target rows per bucket) --------------------------- #
    sft_target_total: int = 22_000
    dpo_target_total: int = 3_000

    # ---- teacher (Opus distillation) ----------------------------------- #
    teacher_strong: str = "claude-opus-4-8"     # hard critique/improve
    teacher_bulk: str = "claude-sonnet-4-6"     # bulk generation (cheaper)
    teacher_use_batch_api: bool = True          # 50% cost cut
    distill_target: int = 4_000                 # kept after filtering

    # ---- paths (Kaggle-friendly defaults) ------------------------------- #
    work_dir: str = "/kaggle/working"
    data_dir: str = "/kaggle/working/data"
    out_dir: str = "/kaggle/working/out"
    sft_file: str = "/kaggle/working/data/sft.jsonl"
    dpo_file: str = "/kaggle/working/data/dpo.jsonl"
    adapter_dir: str = "/kaggle/working/out/adapters"
    merged_dir: str = "/kaggle/working/out/merged16"
    gguf_dir: str = "/kaggle/working/out/gguf"

    def __post_init__(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.out_dir, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Config":
        track = os.environ.get("QCA_TRACK", "primary")
        base = TRACKS.get(track, TRACKS["primary"])
        cfg = cls(track=track, **base)
        # generic env overrides
        if v := os.environ.get("QCA_WORK_DIR"):
            cfg.work_dir = v
            cfg.data_dir = f"{v}/data"
            cfg.out_dir = f"{v}/out"
            cfg.sft_file = f"{cfg.data_dir}/sft.jsonl"
            cfg.dpo_file = f"{cfg.data_dir}/dpo.jsonl"
            cfg.adapter_dir = f"{cfg.out_dir}/adapters"
            cfg.merged_dir = f"{cfg.out_dir}/merged16"
            cfg.gguf_dir = f"{cfg.out_dir}/gguf"
            os.makedirs(cfg.data_dir, exist_ok=True)
            os.makedirs(cfg.out_dir, exist_ok=True)
        if os.environ.get("QCA_NO_DISTILL"):
            cfg.distill_target = 0
        return cfg

    def dump(self) -> dict:
        return asdict(self)


if __name__ == "__main__":
    import json
    print(json.dumps(Config.from_env().dump(), indent=2, default=str))
