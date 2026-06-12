# ============================================================================
# QCA — SERVE the finetuned model from Kaggle GPU, reachable from OpenCode
# ============================================================================
# Runs an OpenAI-compatible server (llama-cpp-python) on your GGUF + a free
# cloudflared tunnel that gives a PUBLIC https URL. Point OpenCode at that URL.
#
# RUN THIS INTERACTIVELY (Run All in the editor, then KEEP THE TAB OPEN):
#   • Accelerator: GPU T4 x2 (or single T4)   • Internet: On
#   • + Add Input -> attach bilalsharif455/qca-smoke  (gives us the GGUF)
#   • Do NOT "Save & Run All / Commit" — a commit exits; you need it live.
#
# When it prints  PUBLIC URL: https://xxxx.trycloudflare.com  -> copy that.
# Notes: URL changes every session; GPU sessions cap ~12h, ~30h/week quota.
# ============================================================================

# --------------------------- CELL 1 : install ------------------------------
import os, subprocess, time, re, glob, json, urllib.request
print("downloading cloudflared ...")
os.system("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/"
          "cloudflared-linux-amd64 -O /kaggle/working/cloudflared && chmod +x /kaggle/working/cloudflared")
print("installing llama-cpp-python[server] (CUDA wheel) ...")
# prebuilt CUDA wheel (fast); fall back to cu122, then CPU build
rc = os.system("pip install -q 'llama-cpp-python[server]' "
               "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124")
if rc != 0:
    rc = os.system("pip install -q 'llama-cpp-python[server]' "
                   "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu122")
if rc != 0:
    os.system("pip install -q 'llama-cpp-python[server]'")   # CPU fallback (slow but works)
print("install done")

# --------------------------- CELL 2 : locate GGUF --------------------------
cands = (glob.glob("/kaggle/input/**/*.gguf", recursive=True)
         + glob.glob("/kaggle/working/**/*.gguf", recursive=True))
pref = [g for g in cands if "q4_k_m" in g.lower()]
MODEL = (pref or cands or [None])[0]
assert MODEL, ("No .gguf found. Click '+ Add Input' -> attach bilalsharif455/qca-smoke "
               "(its output has gguf/qwen2.5-coder-7b-instruct.Q4_K_M.gguf).")
print("serving model:", MODEL)

# --------------------------- CELL 3 : start server + tunnel ----------------
PORT = 8080
ALIAS = "qca-7b"
srv = subprocess.Popen(
    ["python", "-m", "llama_cpp.server",
     "--model", MODEL, "--model_alias", ALIAS,
     # 32768 = Qwen2.5-Coder-7B native context. OpenCode's Build-mode prompt
     # (system + tool schemas + history) is ~24k tokens, so 8192 is far too
     # small. KV cache at 32k is only ~1.75GB (q4 model ~4.5GB) -> fits a T4.
     "--n_gpu_layers", "-1", "--n_ctx", "32768",
     "--host", "0.0.0.0", "--port", str(PORT)],
    stdout=open("/kaggle/working/server.log", "w"), stderr=subprocess.STDOUT)

print("waiting for server to come up (first load can take ~60s) ...")
up = False
for _ in range(150):
    try:
        urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=2)
        up = True; break
    except Exception:
        time.sleep(2)
if not up:
    print("SERVER DID NOT START — last 30 lines of server.log:")
    print("".join(open("/kaggle/working/server.log").readlines()[-30:]))
    raise SystemExit("server failed")
print("local server is up ✅")

tun = subprocess.Popen(
    ["/kaggle/working/cloudflared", "tunnel", "--url", f"http://localhost:{PORT}", "--no-autoupdate"],
    stdout=open("/kaggle/working/tunnel.log", "w"), stderr=subprocess.STDOUT)

URL = None
for _ in range(60):
    time.sleep(2)
    try:
        log = open("/kaggle/working/tunnel.log").read()
    except Exception:
        continue
    m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", log)
    if m:
        URL = m.group(0); break
print("\n" + "=" * 64)
if URL:
    print("PUBLIC URL :", URL)
    print("OpenCode baseURL :", URL + "/v1")
    print("model id   :", ALIAS)
    # quick self-test
    try:
        req = urllib.request.Request(
            URL + "/v1/chat/completions",
            data=json.dumps({"model": ALIAS, "messages": [{"role": "user", "content": "say OK"}],
                             "max_tokens": 5}).encode(),
            headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=60).read().decode()
        print("self-test response:", r[:200])
    except Exception as e:
        print("self-test failed (tunnel may need a few more seconds):", str(e)[:160])
else:
    print("TUNNEL URL not found — last 20 lines of tunnel.log:")
    print("".join(open("/kaggle/working/tunnel.log").readlines()[-20:]))
print("=" * 64)
print("\nLeave this tab OPEN. The server stays up while the session runs.")

# --------------------------- CELL 4 : keepalive (optional) -----------------
# Run this cell to hold the session and watch it's alive. Interrupt to stop.
# import time
# while True:
#     time.sleep(300)
#     print("alive", time.strftime("%H:%M:%S"))
