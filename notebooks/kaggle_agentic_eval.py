# ============================================================================
# QCA — AGENTIC A/B re-run (robust tool-call parser)
# ============================================================================
# The first eval (qca-eval) showed the finetuned model DOES emit proper
# <think> + tool calls, but as BARE JSON (its training format), not Qwen's
# <tool_call> XML wrapper -> the strict parser scored it False by mistake.
#
# This run uses a robust parser (JSON-decoder scan) that accepts:
#   • <tool_call>{...}</tool_call>   (Qwen native)
#   • bare {"name":..., "arguments":...}   (our finetune's format)
#   • arguments as dict OR as a JSON string (double-encoded)
# HumanEval+ is already measured (flat: 83.5/77.4 -> 82.9/78.0), skipped here.
#
# SETUP: GPU T4 x2 (NOT P100), Internet On, attach input bilalsharif455/qca-smoke.
# ============================================================================

import os
os.system("pip install -q unsloth")
print("install done")

import os, re, glob, json, gc, subprocess as sp
import torch

BASE = "unsloth/Qwen2.5-Coder-7B-Instruct"
cands = (glob.glob("/kaggle/input/**/lora_adapters", recursive=True)
         + glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
         + ["/kaggle/working/lora_adapters"])
ADAPTERS = None
for c in cands:
    d = os.path.dirname(c) if c.endswith(".json") else c
    if os.path.exists(os.path.join(d, "adapter_config.json")):
        ADAPTERS = d; break
print("base     :", BASE)
print("adapters :", ADAPTERS or "NOT FOUND")

from unsloth import FastLanguageModel

def load(name, is_adapter=False):
    if is_adapter:
        try:
            m, t = FastLanguageModel.from_pretrained(name, max_seq_length=4096, dtype=None, load_in_4bit=True)
        except Exception as e:
            print("  [load] direct adapter load failed -> base+peft fallback:", str(e)[:200])
            m, t = FastLanguageModel.from_pretrained(BASE, max_seq_length=4096, dtype=None, load_in_4bit=True)
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, name)
    else:
        m, t = FastLanguageModel.from_pretrained(name, max_seq_length=4096, dtype=None, load_in_4bit=True)
    FastLanguageModel.for_inference(m)
    return m, t

# --------------------------- harness --------------------------------------
SYSTEM_PROMPT = ("You are an autonomous software engineering agent. Explore before editing "
                 "(ls/grep/read), reproduce the problem, make the smallest correct change, "
                 "verify with tests, then finish. Think inside <think>...</think> before each "
                 "tool call. One tool call per step.")
def _t(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
TOOLS = [
    _t("ls",   "List files under a directory (recursive).", {"path": {"type": "string"}}, []),
    _t("read", "Read a file with line numbers.", {"path": {"type": "string"}}, ["path"]),
    _t("grep", "Regex search across the repo.", {"pattern": {"type": "string"}}, ["pattern"]),
    _t("edit", "Search/replace once in a file.", {"path": {"type": "string"},
        "old_string": {"type": "string"}, "new_string": {"type": "string"}},
        ["path", "old_string", "new_string"]),
    _t("bash", "Run a shell command in the repo root.", {"command": {"type": "string"}}, ["command"]),
    _t("finish", "Finish with a summary.", {"summary": {"type": "string"}}, ["summary"]),
]
VALID = {"ls", "read", "grep", "edit", "bash", "finish"}

SANDBOX = "/tmp/agent_sandbox"
def reset_sandbox():
    import shutil
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX + "/calc", exist_ok=True)
    os.makedirs(SANDBOX + "/tests", exist_ok=True)
    open(SANDBOX + "/calc/__init__.py", "w").write("")
    open(SANDBOX + "/calc/ops.py", "w").write(
        "def add_range(n):\n    total = 0\n    for i in range(0, n + 1):\n        total += i\n    return total\n")
    open(SANDBOX + "/tests/test_ops.py", "w").write(
        "from calc.ops import add_range\n\ndef test_add_range():\n    assert add_range(5) == 10\n")

def _safe(path):
    p = os.path.normpath(os.path.join(SANDBOX, str(path).lstrip("/")))
    return p if p.startswith(SANDBOX) else SANDBOX

def exec_tool(name, args):
    try:
        if name == "ls":
            base = _safe(args.get("path", "."))
            if os.path.isfile(base): return os.path.relpath(base, SANDBOX)
            out = []
            for r, d, f in os.walk(base):
                for x in f: out.append(os.path.relpath(os.path.join(r, x), SANDBOX))
            return "\n".join(sorted(out)) or "(empty)"
        if name == "read":
            p = _safe(args["path"])
            if not os.path.isfile(p): return "ERROR: file not found"
            lines = open(p).read().splitlines()
            return "\n".join(f"{i+1}\t{l}" for i, l in enumerate(lines)) or "(empty file)"
        if name == "grep":
            pat = args["pattern"]; hits = []
            for r, d, f in os.walk(SANDBOX):
                for x in f:
                    fp = os.path.join(r, x)
                    try: txt = open(fp).read()
                    except Exception: continue
                    for i, l in enumerate(txt.splitlines()):
                        if re.search(pat, l): hits.append(f"{os.path.relpath(fp, SANDBOX)}:{i+1}:{l}")
            return "\n".join(hits[:50]) or "(no matches)"
        if name == "edit":
            p = _safe(args["path"]); old = args["old_string"]; new = args["new_string"]
            if not os.path.isfile(p): return "ERROR: file not found"
            txt = open(p).read()
            if old not in txt: return "ERROR: old_string not found"
            open(p, "w").write(txt.replace(old, new, 1)); return "edited OK"
        if name == "bash":
            r = sp.run(args["command"], shell=True, cwd=SANDBOX, capture_output=True, text=True, timeout=60)
            return ((r.stdout or "") + (r.stderr or ""))[-1500:] or "(no output)"
        if name == "finish":
            return "FINISHED"
    except Exception as e:
        return f"ERROR: {e}"
    return f"ERROR: unknown tool {name}"

def parse_calls(text):
    """Robust: scan for ANY JSON object with a 'name' field (handles <tool_call>
    wrappers AND bare JSON), and decode arguments whether dict or JSON-string."""
    calls = []
    dec = json.JSONDecoder()
    i, n = 0, len(text)
    while i < n:
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text[i:])
            except Exception:
                i += 1; continue
            if isinstance(obj, dict) and obj.get("name") in VALID:
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    try: args = json.loads(args)
                    except Exception: args = {}
                if not isinstance(args, dict): args = {}
                calls.append((obj["name"], args))
                i += end; continue
        i += 1
    return calls

def tests_pass():
    r = sp.run("python -m pytest -q", shell=True, cwd=SANDBOX, capture_output=True, text=True, timeout=90)
    blob = (r.stdout or "") + (r.stderr or "")
    return ("passed" in blob and " failed" not in blob and "error" not in blob.lower()), blob[-300:]

def think_of(out):
    m = re.search(r"<think>.*?</think>", out, re.DOTALL)
    return m.group(0) if m else ""

def agentic_run(model, tok, tag, max_steps=12):
    reset_sandbox()
    pre_ok, _ = tests_pass()
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "A test under tests/ is failing. Explore the repo, find "
             "the bug, fix it with the smallest change, and run the tests to confirm they pass. "
             "One tool per step."}]
    print(f"\n{'='*60}\n[{tag}] agentic rollout (bug failing at start = {not pre_ok})\n{'='*60}")
    for step in range(max_steps):
        ids = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=True,
                                      add_generation_prompt=True, return_tensors="pt").to("cuda")
        g = model.generate(input_ids=ids, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id)
        out = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)
        if step == 0:
            print(f"  --- {tag} step0 RAW output (first 400 chars) ---\n{out[:400]}\n  ---")
        calls = parse_calls(out)
        if not calls:
            print(f"  step{step}: NO TOOL CALL -> stop. text={out[:120]!r}")
            break
        name, cargs = calls[0]
        msgs.append({"role": "assistant", "content": think_of(out),
                     "tool_calls": [{"type": "function", "function": {"name": name, "arguments": cargs}}]})
        if name == "finish":
            print(f"  step{step}: finish({json.dumps(cargs)[:120]})")
            break
        result = exec_tool(name, cargs)
        print(f"  step{step}: {name}({json.dumps(cargs)[:80]}) -> {result[:80]!r}")
        msgs.append({"role": "tool", "name": name, "content": result})
    ok, tail = tests_pass()
    print(f"  [{tag}] FINAL pytest passed = {ok}")
    return ok

# --------------------------- run both --------------------------------------
res = {}
for tag, name, is_ad in [("base", BASE, False)] + ([("ft", ADAPTERS, True)] if ADAPTERS else []):
    m, t = load(name, is_adapter=is_ad)
    try:
        res[tag] = agentic_run(m, t, tag)
    except Exception:
        import traceback; traceback.print_exc(); res[tag] = None
    del m, t; gc.collect(); torch.cuda.empty_cache()

print("\n" + "=" * 60 + "\nAGENTIC A/B  (planted-bug repo, real tool loop)\n" + "=" * 60)
print(f"  base      fixed the bug = {res.get('base')}")
print(f"  finetuned fixed the bug = {res.get('ft')}")
print("\nIf finetuned=True and base=False -> the trajectory SFT delivered the agentic skill.")
