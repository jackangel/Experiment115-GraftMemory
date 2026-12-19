"""
train_gguf_graft.py - Train MiniCPM5 CppHiddenStateGraft Sidecar & Populate Memory Banks
========================================================================================
Extracts live C++ hidden states (`llama_get_embeddings_ith`) directly from
MiniCPM5-15B-A2.5B-Q4_K_M.gguf, trains `CppHiddenStateGraft.state_proj` via
contrastive InfoNCE + cosine alignment against scale-invariant chunk landmarks,
and populates quantized `ExternalShelfBank` + `ReasoningBank`.
"""

import argparse
import ctypes
import os
import sys
import time
from typing import List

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

import llama_cpp
from llama_cpp import Llama
import numpy as np
import torch
import torch.nn.functional as F

from external_shelf_store import ExternalShelfBank, compute_chunk_landmarks
from reasoning_bank import ReasoningBank
from serve_cpp import CppHiddenStateGraft


def get_hidden_state(llm: Llama, n_embd: int) -> np.ndarray:
    ptr = llama_cpp.llama_get_embeddings_ith(llm._ctx.ctx, -1)
    if not ptr:
        raise RuntimeError("llama_get_embeddings_ith(-1) returned NULL. Ensure embedding=True.")
    arr = np.ctypeslib.as_array(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)),
        shape=(n_embd,),
    )
    return arr.copy()


def main():
    parser = argparse.ArgumentParser(description="Train MiniCPM5 hidden-state graft sidecar from GGUF.")
    parser.add_argument(
        "--gguf_path",
        type=str,
        default=os.environ.get("GGUF_PATH", os.path.join(_PARENT_DIR, "models", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf")),
    )
    parser.add_argument("--corpus", type=str, default=os.path.join(_PARENT_DIR, "input.txt"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(_PARENT_DIR, "checkpoints_minicpm5"))
    parser.add_argument("--n_gpu_layers", type=int, default=-1)
    parser.add_argument("--n_ctx", type=int, default=2048)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--d_key", type=int, default=64)
    parser.add_argument("--max_chunks", type=int, default=256, help="Number of corpus chunks for hidden-state extraction")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_shelves", type=int, default=131072)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"[*] Loading MiniCPM5 GGUF from '{args.gguf_path}'...", flush=True)
    llm = Llama(
        model_path=args.gguf_path,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.n_ctx,
        n_threads=8,
        embedding=True,
        flash_attn=True,
        verbose=False,
    )
    n_embd = int(llm.n_embd())
    n_vocab = int(llm.n_vocab())
    print(f"[*] Loaded MiniCPM5: n_embd={n_embd}, n_vocab={n_vocab}", flush=True)

    # 1. Tokenize corpus + technical/tool-use anchors
    texts: List[str] = []
    if os.path.exists(args.corpus):
        with open(args.corpus, "r", encoding="utf-8", errors="ignore") as f:
            texts.append(f.read(250_000))
    texts.append(
        "\n\n".join(
            [
                "Project configuration: port = 8000, model = openbmb/MiniCPM5-15B-A2.5B, quantization = int8.",
                "Always validate JavaScript files with node --check before finishing a task.",
                "Use <function name=\"write_file\"><param name=\"path\">...</param><param name=\"content\">...</param></function> for file edits.",
                "Never truncate code inside tool calls; always emit complete valid syntax.",
                "When context exceeds active KV window, spill overflow into quantized ExternalShelfBank.",
            ]
            * 16
        )
    )
    full_text = "\n".join(texts)
    all_toks = llm.tokenize(full_text.encode("utf-8", errors="ignore"), add_bos=False)

    C = args.chunk_size
    n_avail = len(all_toks) // C
    n_extract = min(args.max_chunks, n_avail)
    print(f"[*] Extracting live C++ hidden states for {n_extract} chunks ({n_extract * C:,} tokens)...", flush=True)

    t0 = time.time()
    h_list = []
    chunk_list = []
    for i in range(n_extract):
        chunk = all_toks[i * C : (i + 1) * C]
        llm.reset()
        llm.eval(chunk)
        h_np = get_hidden_state(llm, n_embd)
        h_list.append(torch.from_numpy(h_np))
        chunk_list.append(torch.tensor(chunk, dtype=torch.long))
        if (i + 1) % 64 == 0 or (i + 1) == n_extract:
            print(f"    extracted {i + 1}/{n_extract} chunks ({time.time() - t0:.1f}s)", flush=True)

    H = torch.stack(h_list, dim=0).to(device=device, dtype=torch.float32)  # [N, n_embd]
    TOKS = torch.stack(chunk_list, dim=0)  # [N, C]
    K_target = compute_chunk_landmarks(TOKS.to(device), vocab_size=n_vocab, d_key=args.d_key, device=device)  # [N, d_key]

    # Train/Val split (85/15)
    n_val = max(8, int(0.15 * n_extract))
    n_train = n_extract - n_val
    H_tr, H_va = H[:n_train], H[n_train:]
    K_tr, K_va = K_target[:n_train], K_target[n_train:]

    # 2. Train CppHiddenStateGraft.state_proj with Contrastive InfoNCE + Cosine Alignment
    sidecar = CppHiddenStateGraft(
        n_embd=n_embd,
        n_vocab=n_vocab,
        d_key=args.d_key,
        chunk_size=C,
        top_k=4,
        min_sim=0.85,
        copy_gain=4.0,
        enable_copy_bias=True,
    ).to(device)

    opt = torch.optim.AdamW(sidecar.parameters(), lr=args.lr, weight_decay=1e-2)
    labels_tr = torch.arange(n_train, device=device)
    labels_va = torch.arange(n_val, device=device)
    temp = 0.1

    best_val_acc = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        sidecar.train()
        opt.zero_grad()
        h_noisy = F.dropout(H_tr, p=0.25, training=True)
        pred_tr = F.normalize(sidecar.state_proj(h_noisy), p=2, dim=-1)
        logits_tr = torch.matmul(pred_tr, K_tr.t()) / temp
        loss_nce = F.cross_entropy(logits_tr, labels_tr)
        loss_cos = (1.0 - (pred_tr * K_tr).sum(dim=-1)).mean()
        loss = loss_nce + 0.5 * loss_cos
        loss.backward()
        opt.step()

        with torch.no_grad():
            sidecar.eval()
            pred_va = F.normalize(sidecar.state_proj(H_va), p=2, dim=-1)
            logits_va = torch.matmul(pred_va, K_va.t()) / temp
            val_acc = (logits_va.argmax(dim=-1) == labels_va).float().mean().item()
            val_cos = (pred_va * K_va).sum(dim=-1).mean().item()
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in sidecar.state_dict().items()}
        if ep in (1, 10, 20, 30, args.epochs):
            print(
                f"  [Epoch {ep:02d}/{args.epochs}] loss={loss.item():.4f} | "
                f"val_top1={val_acc:.2%} | val_cos={val_cos:.4f}",
                flush=True,
            )

    if best_state is not None:
        sidecar.load_state_dict(best_state)
    sidecar.eval()

    adapters_path = os.path.join(args.out_dir, "best_adapters.pt")
    torch.save(
        {
            "sidecar_state_dict": sidecar.state_dict(),
            "n_embd": n_embd,
            "n_vocab": n_vocab,
            "d_key": args.d_key,
            "chunk_size": C,
            "val_top1": best_val_acc,
        },
        adapters_path,
    )
    print(f"[*] Saved trained sidecar to '{adapters_path}' (best val_top1={best_val_acc:.2%}).", flush=True)

    # 3. Populate Quantized ExternalShelfBank (int8 keys + int32 tokens)
    shelf_bank = ExternalShelfBank(
        d_key=args.d_key,
        chunk_size=C,
        max_shelves=args.max_shelves,
        pin_memory=device.type == "cuda",
        device="cpu",
        vocab_size=n_vocab,
        key_quant="int8",
        token_dtype="int32",
    )
    n_ingested = shelf_bank.ingest_tokens(all_toks, overwrite_oldest=True)
    shelf_path = os.path.join(args.out_dir, "shelf_bank.pt")
    shelf_bank.save(shelf_path)
    fp = shelf_bank.memory_footprint_bytes()
    print(
        f"[*] Saved quantized ExternalShelfBank ({n_ingested:,} shelves, "
        f"{fp['host_total_bytes'] / (1024 * 1024):.2f} MB host RAM) to '{shelf_path}'.",
        flush=True,
    )

    # 4. Seed ReasoningBank (+1 strategies, -1 pitfalls) using live MiniCPM5 hidden states
    rb = ReasoningBank(d_key=args.d_key, chunk_size=C)
    seed_traces = [
        (1, "When modifying code files, write complete valid syntax using the write_file or function tool and verify with node --check."),
        (1, "Keep track of all requirements across turns and verify each module before calling task_done."),
        (-1, "PITFALL: Stopping mid-task with 'Let me write the file now' without emitting the <function> call. FIX: Always emit the full <function> XML block immediately."),
        (-1, "PITFALL: Repeating identical lines or newlines inside <think>. FIX: Close </think> and invoke the required tool."),
    ]
    for pol, txt in seed_traces:
        t_ids = llm.tokenize(txt.encode("utf-8", errors="ignore"), add_bos=False)
        llm.reset()
        llm.eval(t_ids[: min(len(t_ids), args.n_ctx - 16)])
        h_s = get_hidden_state(llm, n_embd)
        k_s = sidecar.project_hidden(h_s)
        rb.add_entry(k_s, t_ids, polarity=pol, score=1.0)

    rb_path = os.path.join(args.out_dir, "reasoning_bank.pt")
    rb.save(rb_path)
    print(f"[*] Saved ReasoningBank ({rb.num_entries} entries) to '{rb_path}'.", flush=True)


if __name__ == "__main__":
    main()
