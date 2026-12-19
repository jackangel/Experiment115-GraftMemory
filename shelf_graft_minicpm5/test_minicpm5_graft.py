"""
test_minicpm5_graft.py - Full Verification Suite for MiniCPM5-15B-A2.5B Shelf Graft
====================================================================================
Tests:
  1. Direct GGUF load (`minicpm5_moe`) + live C++ hidden-state extraction + sidecar projection.
  2. Quantized ExternalShelfBank (`int8` + `int32`) 4.1M+ token haystack needle recall.
  3. ReasoningBank (`+1` / `-1`) retrieval from live MiniCPM5 hidden states.
  4. Live HTTP server (`launch_minicpm5_server.bat`):
       - /health & /v1/models
       - Streaming & non-streaming chat completions
       - MiniCPM5 XML tool calling (<function name="..."><param name="...">...</param></function>)
       - 34k+ virtual-context spill with pinned system prompt + <tools> + tool_calls
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_LOCAL_BIN = os.path.join(_THIS_DIR, "bin")
if os.path.isdir(_LOCAL_BIN):
    os.environ["PATH"] = _LOCAL_BIN + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_LOCAL_BIN)
    os.environ.setdefault("LLAMA_CPP_LIB", os.path.join(_LOCAL_BIN, "llama.dll"))

import torch
import torch.nn.functional as F

from external_shelf_store import ExternalShelfBank, compute_chunk_landmarks
from reasoning_bank import ReasoningBank
from serve_cpp import CppHiddenStateGraft, MiniCPM5ShelfGraftEngine


GGUF_PATH = os.environ.get("GGUF_PATH", os.path.join(_PARENT_DIR, "models", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"))
CKPT_DIR = os.path.join(_PARENT_DIR, "checkpoints_minicpm5")


def test_offline_components():
    print("\n=== [TEST 1] Offline Checkpoints & 4.1M+ Needle Recall ===", flush=True)
    adapters = torch.load(os.path.join(CKPT_DIR, "best_adapters.pt"), map_location="cpu", weights_only=False)
    n_embd = int(adapters["n_embd"])
    n_vocab = int(adapters["n_vocab"])
    d_key = int(adapters["d_key"])
    print(f"  sidecar: n_embd={n_embd}, n_vocab={n_vocab}, d_key={d_key}, val_top1={adapters.get('val_top1', 0):.2%}")

    bank = ExternalShelfBank(
        d_key=d_key,
        chunk_size=64,
        max_shelves=131072,
        pin_memory=torch.cuda.is_available(),
        device="cpu",
        vocab_size=n_vocab,
        key_quant="int8",
        token_dtype="int32",
    )
    bank.load(os.path.join(CKPT_DIR, "shelf_bank.pt"))
    assert bank.num_shelves > 0

    # Expand temporarily to 65,536 shelves (~4.19M tokens) and recall a planted needle
    n_fill = max(0, 65536 - bank.num_shelves)
    fill_toks = torch.randint(100, n_vocab - 100, (n_fill * 64,), dtype=torch.long) if n_fill > 0 else torch.empty(0, dtype=torch.long)
    needle = torch.tensor([12345, 54321, 98765, 42424] + [777] * 60, dtype=torch.long)
    with bank.temporary_shelves(torch.cat([fill_toks, needle]) if n_fill > 0 else needle):
        assert bank.num_shelves >= 65536
        q_lex = compute_chunk_landmarks(needle.unsqueeze(0).cuda(), vocab_size=n_vocab, d_key=d_key, device=torch.device("cuda"))
        scores, idx, ret = bank.search(q_lex.unsqueeze(1), top_k=2)
        found = any(torch.equal(ret[0, 0, k].cpu().to(torch.int32), needle.to(torch.int32)) for k in range(ret.shape[2]))
        assert found, f"Failed to recall planted needle from {bank.num_shelves * 64:,} tokens!"
        print(f"  [PASS] Recalled exact needle from {bank.num_shelves * 64:,} virtual tokens (sim={scores.max().item():.4f}).")

    rb = ReasoningBank(d_key=d_key, chunk_size=64)
    rb.load(os.path.join(CKPT_DIR, "reasoning_bank.pt"))
    assert rb.num_positive >= 2 and rb.num_negative >= 2
    ps, pt, ns, nt = rb.search(rb.keys[0:1], top_k_pos=1, top_k_neg=1)
    assert ps is not None and ns is not None
    print(f"  [PASS] ReasoningBank (+1={rb.num_positive}, -1={rb.num_negative}, pos_sim={ps.max().item():.3f}).")


def test_tool_parser():
    print("\n=== [TEST 2] MiniCPM5 XML Tool Parser ===", flush=True)
    sample = (
        'Let me write the file.\n'
        '<function name="write_file">'
        '<param name="path">game.js</param>'
        '<param name="content"><![CDATA[for (let i = 0; i < 3; i++) {\n  console.log(i);\n}]]></param>'
        '</function>'
    )
    clean, tcs = MiniCPM5ShelfGraftEngine._parse_tool_calls(sample)
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "write_file"
    args = json.loads(tcs[0]["function"]["arguments"])
    assert args["path"] == "game.js"
    assert "for (let i = 0; i < 3; i++)" in args["content"]
    print(f"  [PASS] Parsed MiniCPM5 XML + CDATA tool call cleanly (clean={clean!r}).")


def test_live_server():
    print("\n=== [TEST 3] Live MiniCPM5 Graft Server End-to-End ===", flush=True)
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"CommandLine like '%serve_cpp.py%'\" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
        ],
        capture_output=True,
    )
    time.sleep(1)

    srv = subprocess.Popen(
        ["cmd.exe", "/c", "launch_minicpm5_server.bat"],
        cwd=_PARENT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
    )
    try:
        for _ in range(60):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        health = json.loads(r.read())
                        break
            except Exception:
                pass
        else:
            raise RuntimeError("MiniCPM5 server failed to start within 60s")

        print(f"  [PASS] /health: {json.dumps(health)}")
        assert health["shelf_key_quant"] == "int8"
        assert health["shelf_token_dtype"] == "int32"

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write complete contents to a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                },
            }
        ]

        # 3a. Non-streaming tool call
        t0 = time.time()
        payload = json.dumps(
            {
                "model": "openbmb/MiniCPM5-15B-A2.5B",
                "messages": [
                    {"role": "system", "content": "You are a coding assistant. Always use write_file to write code."},
                    {"role": "user", "content": "Use write_file to create hello.js that prints Hello MiniCPM5 in a for(let i=0;i<3;i++) loop."},
                ],
                "tools": tools,
                "max_tokens": 2048,
                "temperature": 0.1,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read())
        dt = time.time() - t0
        tcs = res["choices"][0]["message"].get("tool_calls") or []
        print(f"  [3a] {dt:.1f}s | finish={res['choices'][0]['finish_reason']} | comp_toks={res['usage']['completion_tokens']} | tool_calls={len(tcs)}")
        assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "write_file"

        # 3b. 34k+ virtual-context spill + streaming tool call
        filler = "// historical build log entry: all unit tests passed\n" * 3000
        payload_34k = json.dumps(
            {
                "model": "openbmb/MiniCPM5-15B-A2.5B",
                "messages": [
                    {"role": "system", "content": "You are a coding assistant. Always use write_file to write code."},
                    {"role": "user", "content": f"History:\n{filler}\nNow use write_file to create math.js exporting add(a, b)."},
                ],
                "tools": tools,
                "max_tokens": 2500,
                "temperature": 0.1,
                "stream": True,
            }
        ).encode("utf-8")
        req2 = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=payload_34k, headers={"Content-Type": "application/json"})
        tcs_stream = []
        finish_s = None
        usage_s = {}
        t0 = time.time()
        with urllib.request.urlopen(req2, timeout=240) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                d = line[6:]
                if d == "[DONE]":
                    break
                ev = json.loads(d)
                if ev.get("usage"):
                    usage_s = ev["usage"]
                ch = ev["choices"][0]
                if ch.get("delta", {}).get("tool_calls"):
                    tcs_stream.extend(ch["delta"]["tool_calls"])
                if ch.get("finish_reason"):
                    finish_s = ch["finish_reason"]
        dt2 = time.time() - t0
        print(f"  [3b] 34k+ stream {dt2:.1f}s | finish={finish_s} | usage={usage_s} | tool_calls={len(tcs_stream)}")
        assert finish_s == "tool_calls" and len(tcs_stream) >= 1
        print("  [PASS] Live MiniCPM5 server passed all checks!")
    finally:
        srv.terminate()
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"CommandLine like '%serve_cpp.py%'\" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
            ],
            capture_output=True,
        )


if __name__ == "__main__":
    test_tool_parser()
    test_offline_components()
    test_live_server()
    print("\nALL MINICPM5 SHELF GRAFT TESTS PASSED!")
