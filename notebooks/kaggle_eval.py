# ============================================================================
# QCA — BEFORE/AFTER eval : base vs fine-tuned, IDENTICAL harness
# ============================================================================
# Run AFTER the training notebook finishes. Measures both models the same way so
# the delta is real (not a harness artifact).
#
# KAGGLE SETUP:
#   • Accelerator: GPU T4 x2 (or single T4)   • Internet: On
#   • Add Input -> attach the training run's OUTPUT (the notebook bilalsharif455/qca-smoke,
#     which contains `lora_adapters/`). When pushed via MCP this is wired automatically.
#
# WHAT THIS MEASURES:
#   1) HumanEval+ pass@1 (base vs ft)  -> SATURATED -> REGRESSION GUARD ("did I break
#      base coding ability?"). Expect ~flat. NOT proof the agentic training worked.
#   2) FUNCTIONAL AGENTIC A/B  -> each model gets the 8-tool harness on a planted-bug
#      repo and must explore -> fix -> run tests. SUCCESS = pytest passes. THIS measures
#      the actual training objective (agentic tool use). Full SWE-bench still needs Docker
#      off-Kaggle, but this is a real, executed agent loop.
# ============================================================================

# --------------------------- CELL 1 : install ------------------------------
import os
os.system("pip install -q unsloth evalplus")
print("install done")

# --------------------------- CELL 2 : setup --------------------------------
import os, re, glob, json, gc, subprocess as sp
import torch

DATASETS = ["humaneval"]      # add "mbpp" for MBPP+ too (slower: ~+40 min)
MAX_NEW  = 640
BASE     = "unsloth/Qwen2.5-Coder-7B-Instruct"

# locate the trained adapters (attached input or same-session working dir)
cands = (glob.glob("/kaggle/input/**/lora_adapters", recursive=True)
         + glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
         + ["/kaggle/working/lora_adapters"])
ADAPTERS = None
for c in cands:
    d = os.path.dirname(c) if c.endswith(".json") else c
    if os.path.exists(os.path.join(d, "adapter_config.json")):
        ADAPTERS = d; break
print("base     :", BASE)
print("adapters :", ADAPTERS or "NOT FOUND — will eval base only (attach the training output)")

from unsloth import FastLanguageModel
from evalplus.data import get_human_eval_plus, get_mbpp_plus, write_jsonl


def load(name, is_adapter=False):
    if is_adapter:
        try:
            m, t = FastLanguageModel.from_pretrained(name, max_seq_length=2048,
                                                     dtype=None, load_in_4bit=True)
        except Exception as e:
            print("  [load] direct adapter load failed -> base+peft fallback:", str(e)[:200])
            m, t = FastLanguageModel.from_pretrained(BASE, max_seq_length=2048,
                                                     dtype=None, load_in_4bit=True)
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, name)
    else:
        m, t = FastLanguageModel.from_pretrained(name, max_seq_length=2048,
                                                 dtype=None, load_in_4bit=True)
    FastLanguageModel.for_inference(m)
    return m, t


# --------------------------- HumanEval+ ------------------------------------
def build_prompt(p):
    return ("Complete the following Python function. Return the COMPLETE function "
            "(signature + body) in one ```python code block, no explanation.\n\n"
            f"```python\n{p}\n```")

def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
    return (blocks[-1] if blocks else text).strip()

def gen_all(model, tok, problems):
    out = []
    for i, (tid, p) in enumerate(problems.items()):
        msgs = [{"role": "user", "content": build_prompt(p["prompt"])}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt").to("cuda")
        g = model.generate(input_ids=ids, max_new_tokens=MAX_NEW, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        txt = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)
        out.append({"task_id": tid, "solution": extract_code(txt)})
        if (i + 1) % 40 == 0:
            print(f"    humaneval {i+1}/{len(problems)}")
    return out

def score(samples, dataset, tag):
    f = f"/kaggle/working/{tag}_{dataset}.jsonl"
    write_jsonl(f, samples)
    r = sp.run(["evalplus.evaluate", "--dataset", dataset, "--samples", f],
               capture_output=True, text=True)
    print(r.stdout[-1500:]);  print(r.stderr[-400:] if r.returncode else "")
    nums = re.findall(r"pass@1[^0-9]*([0-9]+\.[0-9]+)", r.stdout)
    return nums  # [base_tests, plus_tests] as strings (fractions)

def humaneval_eval(model, tok, tag):
    res = {}
    for ds in DATASETS:
        probs = get_human_eval_plus() if ds == "humaneval" else get_mbpp_plus()
        res[ds] = score(gen_all(model, tok, probs), ds, tag)
    return res


# --------------------------- FUNCTIONAL AGENTIC A/B ------------------------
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

SANDBOX = "/tmp/agent_sandbox"
def reset_sandbox():
    import shutil
    shutil.rmtree(SANDBOX, ignore_errors=True)
    os.makedirs(SANDBOX + "/calc", exist_ok=True)
    os.makedirs(SANDBOX + "/tests", exist_ok=True)
    open(SANDBOX + "/calc/__init__.py", "w").write("")
    # planted bug: inclusive range -> sums one too many
    open(SANDBOX + "/calc/ops.py", "w").write(
        "def add_range(n):\n"
        "    total = 0\n"
        "    for i in range(0, n + 1):\n"
        "        total += i\n"
        "    return total\n")
    open(SANDBOX + "/tests/test_ops.py", "w").write(
        "from calc.ops import add_range\n\n"
        "def test_add_range():\n"
        "    assert add_range(5) == 10   # 0+1+2+3+4\n")

def _safe(path):
    p = os.path.normpath(os.path.join(SANDBOX, str(path).lstrip("/")))
    return p if p.startswith(SANDBOX) else SANDBOX

def exec_tool(name, args):
    try:
        if name == "ls":
            base = _safe(args.get("path", "."))
            if os.path.isfile(base):
                return os.path.relpath(base, SANDBOX)
            out = []
            for r, d, f in os.walk(base):
                for x in f:
                    out.append(os.path.relpath(os.path.join(r, x), SANDBOX))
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
                        if re.search(pat, l):
                            hits.append(f"{os.path.relpath(fp, SANDBOX)}:{i+1}:{l}")
            return "\n".join(hits[:50]) or "(no matches)"
        if name == "edit":
            p = _safe(args["path"]); old = args["old_string"]; new = args["new_string"]
            if not os.path.isfile(p): return "ERROR: file not found"
            txt = open(p).read()
            if old not in txt: return "ERROR: old_string not found"
            open(p, "w").write(txt.replace(old, new, 1)); return "edited OK"
        if name == "bash":
            r = sp.run(args["command"], shell=True, cwd=SANDBOX,
                       capture_output=True, text=True, timeout=60)
            return ((r.stdout or "") + (r.stderr or ""))[-1500:] or "(no output)"
        if name == "finish":
            return "FINISHED"
    except Exception as e:
        return f"ERROR: {e}"
    return f"ERROR: unknown tool {name}"

def parse_calls(text):
    calls = []
    for m in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            o = json.loads(m)
            calls.append((o.get("name"), o.get("arguments", {})))
        except Exception:
            pass
    return calls

def tests_pass():
    r = sp.run("python -m pytest -q", shell=True, cwd=SANDBOX,
               capture_output=True, text=True, timeout=90)
    blob = (r.stdout or "") + (r.stderr or "")
    return ("passed" in blob and " failed" not in blob and "error" not in blob.lower()), blob[-400:]

def agentic_run(model, tok, tag, max_steps=8):
    reset_sandbox()
    pre_ok, _ = tests_pass()                     # sanity: bug should fail at start
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                "A test under tests/ is failing. Explore the repo, find the bug, fix it with "
                "the smallest change, and run the tests to confirm they pass. One tool per step."}]
    steps = []
    for step in range(max_steps):
        ids = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=True,
                                      add_generation_prompt=True, return_tensors="pt").to("cuda")
        g = model.generate(input_ids=ids, max_new_tokens=400, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        out = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)
        calls = parse_calls(out)
        think = out.split("<tool_call>")[0].strip()[:200]
        if not calls:
            steps.append(f"  step{step}: NO TOOL CALL -> stop. text={out[:150]!r}")
            break
        name, cargs = calls[0]
        msgs.append({"role": "assistant", "content": think,
                     "tool_calls": [{"type": "function",
                                     "function": {"name": name, "arguments": cargs}}]})
        if name == "finish":
            steps.append(f"  step{step}: finish({json.dumps(cargs)[:120]})")
            break
        result = exec_tool(name, cargs)
        steps.append(f"  step{step}: {name}({json.dumps(cargs)[:90]}) -> {result[:90]!r}")
        msgs.append({"role": "tool", "name": name, "content": result})
    ok, tail = tests_pass()
    print(f"\n  [{tag}] agentic rollout (bug failed at start={not pre_ok}):")
    for s in steps: print(s)
    print(f"  [{tag}] FINAL pytest passed = {ok}   ({tail.strip()[-120:]!r})")
    return ok


# --------------------------- run both models -------------------------------
results = {}
for tag, name, is_adapter in [("base", BASE, False)] + (
        [("ft", ADAPTERS, True)] if ADAPTERS else []):
    print(f"\n{'='*60}\n===== {tag.upper()}  ({name}) =====\n{'='*60}")
    m, t = load(name, is_adapter=is_adapter)
    he = humaneval_eval(m, t, tag)
    try:
        agentic_ok = agentic_run(m, t, tag)
    except Exception as e:
        import traceback; traceback.print_exc()
        agentic_ok = None
        print(f"  [{tag}] agentic eval errored (HumanEval result above is still valid)")
    results[tag] = {"humaneval": he, "agentic_pass": agentic_ok}
    del m, t; gc.collect(); torch.cuda.empty_cache()

# --------------------------- summary ---------------------------------------
def pct(x):
    v = float(x); return v * 100 if v <= 1.0 else v

print("\n" + "=" * 60 + "\nBEFORE / AFTER  — identical harness\n" + "=" * 60)
b = results.get("base", {}); f = results.get("ft", {})
for ds in DATASETS:
    bb = b.get("humaneval", {}).get(ds, []); ff = f.get("humaneval", {}).get(ds, [])
    print(f"\n{ds} (pass@1 %):")
    print(f"  {'metric':10s} {'base':>8s} {'finetuned':>10s} {'delta':>8s}")
    for label, idx in [("base", 0), ("plus", 1)]:
        sb = f"{pct(bb[idx]):.1f}" if len(bb) > idx else "—"
        sf = f"{pct(ff[idx]):.1f}" if len(ff) > idx else "—"
        sd = (f"{pct(ff[idx]) - pct(bb[idx]):+.1f}"
              if (len(bb) > idx and len(ff) > idx) else "—")
        print(f"  {label:10s} {sb:>8s} {sf:>10s} {sd:>8s}")

print("\nAGENTIC A/B (planted-bug repo, real tool loop, success = pytest passes):")
print(f"  base      fixed the bug = {b.get('agentic_pass')}")
print(f"  finetuned fixed the bug = {f.get('agentic_pass')}")
print("\nReads: HumanEval+ ~flat = no regression (good). The agentic row is the real signal —")
print("if finetuned fixes it (esp. when base doesn't), the trajectory SFT did its job.")
print("Full SWE-bench Verified still needs Docker off-Kaggle for a leaderboard number.")
