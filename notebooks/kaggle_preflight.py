# Kaggle preflight (script kernel, GPU T4, internet ON).
# Validates the full mechanics chain on real hardware AND probes the real dataset
# schemas, writing two report files to /kaggle/working/ that we download + read.
# Goal: make the one big run boring. ~15 min, ~5 GB.
import os, sys, json, traceback, subprocess, time

REPORT = "/kaggle/working/preflight_report.txt"
PROBE = "/kaggle/working/probe_report.json"
log_lines = []
def L(msg):
    print(msg, flush=True); log_lines.append(str(msg))
def flush():
    open(REPORT, "w").write("\n".join(log_lines) + "\n")

t0 = time.time()
L("== QCA PREFLIGHT ==")

# ---- 0. install -------------------------------------------------------------
L("[install] unsloth ...")
rc = os.system("pip install -q unsloth 2>&1 | tail -3")
L(f"[install] pip rc={rc}")

# ---- 1. env -----------------------------------------------------------------
import torch
L(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
  f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
  f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None}")
flush()

PASS, FAIL = [], []
def check(name, cond):
    (PASS if cond else FAIL).append(name)
    L(("PASS " if cond else "FAIL ") + name); flush()

# ---- inline canonical schema (mirrors src/schema.py) ------------------------
SYSTEM_PROMPT = ("You are an autonomous software engineering agent. Explore before editing "
                 "(ls/glob/grep/read), reproduce the problem, make the smallest correct change, "
                 "verify with tests, then finish. Think inside <think>...</think> before each "
                 "tool call. One tool call per step.")
def _t(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
TOOLS = [
    _t("read", "Read a file with line numbers.", {"path": {"type": "string"}}, ["path"]),
    _t("grep", "Regex search.", {"pattern": {"type": "string"}}, ["pattern"]),
    _t("ls", "List a directory.", {"path": {"type": "string"}}, []),
    _t("edit", "Search/replace in a file.", {"path": {"type": "string"},
        "old_string": {"type": "string"}, "new_string": {"type": "string"}},
        ["path", "old_string", "new_string"]),
    _t("bash", "Run a shell command.", {"command": {"type": "string"}}, ["command"]),
    _t("finish", "Finish with a summary.", {"summary": {"type": "string"}}, ["summary"]),
]
def tcall(name, args):
    return {"id": f"call_{abs(hash(name+json.dumps(args)))%10**8:08d}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}

def make_example(i):
    """A small but realistic explore->reproduce->edit->verify->finish trajectory."""
    c1, c2, c3, c4, c5 = (tcall("ls", {"path": "."}),
        tcall("bash", {"command": "python -m pytest -x"}),
        tcall("read", {"path": f"pkg/mod{i}.py"}),
        tcall("edit", {"path": f"pkg/mod{i}.py", "old_string": "i <= n", "new_string": "i < n"}),
        tcall("bash", {"command": "python -m pytest -x"}))
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Fix the off-by-one in pkg/mod{i}.py so the tests pass."},
        {"role": "assistant", "content": "<think>\nMap the repo before touching code.\n</think>", "tool_calls": [c1]},
        {"role": "tool", "tool_call_id": c1["id"], "name": "ls", "content": "pkg/\ntests/"},
        {"role": "assistant", "content": "<think>\nReproduce the failure first to see the exact error.\n</think>", "tool_calls": [c2]},
        {"role": "tool", "tool_call_id": c2["id"], "name": "bash", "content": "FAILED tests/test_mod.py::test_window - IndexError"},
        {"role": "assistant", "content": "<think>\nRead the function to find the bad bound.\n</think>", "tool_calls": [c3]},
        {"role": "tool", "tool_call_id": c3["id"], "name": "read", "content": f"1\tdef window(n):\n2\t    for i in range(0, n+1):\n3\t        if i <= n: yield i"},
        {"role": "assistant", "content": "<think>\nThe loop uses i <= n; it should be i < n. Minimal edit.\n</think>", "tool_calls": [c4]},
        {"role": "tool", "tool_call_id": c4["id"], "name": "edit", "content": f"edited pkg/mod{i}.py"},
        {"role": "assistant", "content": "<think>\nVerify the tests pass now.\n</think>", "tool_calls": [c5]},
        {"role": "tool", "tool_call_id": c5["id"], "name": "bash", "content": "1 passed"},
        {"role": "assistant", "content": "<think>\nTests pass; done.\n</think>", "tool_calls": [tcall("finish", {"summary": "Off-by-one in window(); tests pass."})]},
    ], "tools": TOOLS}

# ---- 2. load model + LoRA ---------------------------------------------------
MECH_OK = False
try:
    from unsloth import FastLanguageModel
    BASE = "unsloth/Qwen2.5-Coder-7B-Instruct"
    SEQ = 4096
    model, tok = FastLanguageModel.from_pretrained(model_name=BASE, max_seq_length=SEQ,
                                                    dtype=None, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(model, r=32, lora_alpha=64, lora_dropout=0.0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", use_gradient_checkpointing="unsloth", random_state=3407)
    check("model+LoRA loaded (4bit, T4)", True)

    # ---- 3. format + mask ---------------------------------------------------
    from datasets import Dataset
    rows = [make_example(i) for i in range(24)]
    def fmt(r):
        return {"text": tok.apply_chat_template(r["messages"], tools=r["tools"],
                                                tokenize=False, add_generation_prompt=False)}
    ds = Dataset.from_list(rows).map(fmt)
    sample = ds[0]["text"]
    check("template rendered <tool_call>", "tool_call" in sample.lower())
    check("template rendered <think>", "<think>" in sample)

    from trl import SFTTrainer, SFTConfig
    from unsloth.chat_templates import train_on_responses_only
    args = SFTConfig(output_dir="/kaggle/working/pf", per_device_train_batch_size=1,
        gradient_accumulation_steps=2, max_steps=20, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_ratio=0.0, optim="adamw_8bit",
        fp16=True, bf16=False, logging_steps=5, seed=3407, report_to="none",
        dataset_text_field="text", max_seq_length=SEQ, packing=False, dataset_num_proc=1)
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=args)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    ex = trainer.train_dataset[0]; labels = ex["labels"]
    kept = sum(1 for t in labels if t != -100)
    L(f"[mask] trained tokens {kept}/{len(labels)} ({kept/max(1,len(labels)):.1%})"); flush()
    check("assistant-only mask non-trivial", 0 < kept < len(labels))

    # ---- 4. train 20 steps --------------------------------------------------
    import gc; gc.collect(); torch.cuda.empty_cache()
    st = trainer.train()
    loss = st.metrics.get("train_loss")
    peak = torch.cuda.max_memory_allocated()/1e9
    L(f"[train] loss={loss} peakGPU={peak:.2f}GB"); flush()
    check("trained 20 steps, finite loss", loss is not None and loss == loss)
    check("fit in T4 VRAM (<15GB)", peak < 15.0)
    MECH_OK = True
except Exception as e:
    L("MECH EXCEPTION:\n" + traceback.format_exc()); flush()

# ---- 5. probe real dataset schemas -----------------------------------------
L("\n== DATA PROBE =="); flush()
PROBE_REPOS = {
    "swe_smith": "SWE-bench/SWE-smith-trajectories",
    "swe_rebench": "nebius/SWE-rebench-openhands-trajectories",
    "swe_hero": "nvidia/SWE-Hero-openhands-trajectories",
    "swe_gym": "SWE-Gym/OpenHands-SFT-Trajectories",
    "opencodereasoning": "nvidia/OpenCodeReasoning",
    "hermes_fc": "NousResearch/hermes-function-calling-v1",
    "editpackft": "nuprl/EditPackFT",
    "code_feedback": "m-a-p/Code-Feedback",
}
probe = {}
try:
    from datasets import load_dataset, get_dataset_config_names
    for k, repo in PROBE_REPOS.items():
        info = {"repo": repo}
        try:
            try:
                info["configs"] = get_dataset_config_names(repo)[:8]
            except Exception as ce:
                info["configs"] = f"err: {ce}"
            ds = load_dataset(repo, split="train", streaming=True)
            row = next(iter(ds))
            info["columns"] = list(row.keys())
            # tiny preview of likely-relevant fields
            prev = {}
            for col in list(row.keys())[:12]:
                v = row[col]
                prev[col] = (v[:2] if isinstance(v, list) else str(v)[:160])
            info["preview"] = prev
            L(f"[probe] {k}: {info['columns']}")
        except Exception as e:
            info["error"] = str(e)[:200]
            L(f"[probe] {k}: ERR {info['error']}")
        probe[k] = info
        flush()
except Exception as e:
    L("PROBE EXCEPTION:\n" + traceback.format_exc())
open(PROBE, "w").write(json.dumps(probe, indent=2))

# ---- verdict ----------------------------------------------------------------
L(f"\n== VERDICT ==  mechanics_ok={MECH_OK}  PASS={len(PASS)}  FAIL={FAIL}")
L(f"elapsed={time.time()-t0:.0f}s")
flush()
print("DONE")
