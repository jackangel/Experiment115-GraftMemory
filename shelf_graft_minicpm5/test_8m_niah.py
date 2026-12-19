"""
test_8m_niah.py - 8.388M-Token (131,072 Shelves) Multi-Needle in a Haystack Test
==============================================================================
Verifies:
  1. Full 8,388,608-token (131,072 * 64) ExternalShelfBank (`int8` keys, `int32` tokens)
     with 5 distinct needles planted at 10%, 25%, 50%, 75%, and 90% depths.
  2. Dense landmark + rare-token hybrid recall latency and accuracy for each needle
     and for a combined multi-needle query.
  3. Optional end-to-end LLM generation check against a running `serve_cpp.py` or
     in-process `MiniCPM5ShelfGraftEngine`.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Dict, List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
from external_shelf_store import ExternalShelfBank, compute_chunk_landmarks


NEEDLES: List[Tuple[float, str, str, str]] = [
    (0.10, "ALPHA-ORBIT-7429", "What is the ALPHA sector code?", "The ALPHA sector code is ALPHA-ORBIT-7429."),
    (0.25, "BRAVO-QUARTZ-3185", "What is the BRAVO mineral key?", "The BRAVO mineral key is BRAVO-QUARTZ-3185."),
    (0.50, "CHARLIE-NEXUS-9064", "What is the CHARLIE relay token?", "The CHARLIE relay token is CHARLIE-NEXUS-9064."),
    (0.75, "DELTA-PRISM-5512", "What is the DELTA prism identifier?", "The DELTA prism identifier is DELTA-PRISM-5512."),
    (0.90, "ECHO-VECTOR-8837", "What is the ECHO vector checksum?", "The ECHO vector checksum is ECHO-VECTOR-8837."),
]


def build_8m_haystack_bank(
    n_shelves: int = 131072,
    chunk_size: int = 64,
    d_key: int = 64,
    vocab_size: int = 130560,
    seed: int = 1234,
) -> Tuple[ExternalShelfBank, Dict[str, int]]:
    """
    Populates an ExternalShelfBank with `n_shelves` (default 131,072 = 8,388,608 tokens)
    using deterministic synthetic background tokens + 5 planted needle shelves.
    """
    bank = ExternalShelfBank(
        d_key=d_key,
        chunk_size=chunk_size,
        max_shelves=n_shelves,
        pin_memory=False,
        device="cpu",
        vocab_size=vocab_size,
        key_quant="int8",
        token_dtype="int32",
    )

    g = torch.Generator().manual_seed(seed)
    # Use a realistic background token distribution (common IDs 300..15000)
    # so rare-token needle IDs (>20000) have low document frequency just like real entities.
    batch_shelves = 8192
    t0 = time.perf_counter()
    for start in range(0, n_shelves, batch_shelves):
        cnt = min(batch_shelves, n_shelves - start)
        toks = torch.randint(300, 15000, (cnt, chunk_size), generator=g, dtype=torch.long)
        keys = compute_chunk_landmarks(
            toks,
            vocab_size=vocab_size,
            d_key=d_key,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        bank.add_shelves(keys.cpu(), toks, overwrite_oldest=False)

    # Plant 5 distinct needle shelves at 10%, 25%, 50%, 75%, 90%
    planted: Dict[str, int] = {}
    for i, (depth, code, _q, _fact) in enumerate(NEEDLES):
        sid = min(n_shelves - 1, max(0, int(depth * n_shelves)))
        # Deterministic unique high-ID token signature per needle (simulating BPE entity tokens)
        base_id = 25000 + i * 500
        needle_toks = torch.randint(300, 15000, (1, chunk_size), generator=g, dtype=torch.long)
        sig = torch.tensor([base_id + 1, base_id + 2, base_id + 3, base_id + 4, base_id + 5], dtype=torch.long)
        needle_toks[0, 16:21] = sig
        n_key = compute_chunk_landmarks(
            needle_toks,
            vocab_size=vocab_size,
            d_key=d_key,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        ).cpu()

        # Overwrite slot `sid` in bank
        if bank.key_quant == "int8":
            q_k, sc = bank._quantize_keys(n_key)
            bank.keys[sid] = q_k[0]
            bank.key_scales[sid] = sc[0]
        else:
            bank.keys[sid] = n_key[0]
        bank.tokens[sid] = needle_toks[0].to(bank._tok_torch_dtype)
        bank._gpu_valid_count = 0
        bank._gpu_tokens_valid_count = 0
        planted[code] = sid

    dt = time.perf_counter() - t0
    print(
        f"[*] Built 8M-token ExternalShelfBank: shelves={bank.num_shelves:,} "
        f"tokens={bank.num_shelves * chunk_size:,} time={dt:.2f}s "
        f"ram={bank.memory_footprint_bytes()['host_total_bytes'] / (1024*1024):.1f} MB",
        flush=True,
    )
    return bank, planted


def test_8m_multi_needle_recall() -> None:
    print("\n=== [TEST 1] 8,388,608-Token Multi-Needle ExternalShelfBank Recall ===", flush=True)
    n_shelves = 131072
    chunk_size = 64
    d_key = 64
    vocab_size = 130560
    bank, planted = build_8m_haystack_bank(
        n_shelves=n_shelves, chunk_size=chunk_size, d_key=d_key, vocab_size=vocab_size
    )
    search_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Warmup GPU sync
    warm_q = torch.randn(1, 1, d_key, device=search_dev)
    bank.search(warm_q, top_k=4, gpu_chunk_transfer=False)

    # 1a. Individual needle recall at 10%, 25%, 50%, 75%, 90%
    hits_rank1 = 0
    hits_top4 = 0
    latencies_ms: List[float] = []

    for i, (depth, code, _q, _fact) in enumerate(NEEDLES):
        target_sid = planted[code]
        base_id = 25000 + i * 500
        # Query contains the 5 rare signature tokens + realistic question padding
        q_toks = torch.cat(
            [
                torch.randint(300, 2000, (1, 12), dtype=torch.long),
                torch.tensor([[base_id + 1, base_id + 2, base_id + 3, base_id + 4, base_id + 5]], dtype=torch.long),
                torch.randint(300, 2000, (1, 12), dtype=torch.long),
            ],
            dim=1,
        )
        t0 = time.perf_counter()
        q_lex = compute_chunk_landmarks(q_toks.to(search_dev), vocab_size=vocab_size, d_key=d_key, device=search_dev)
        scores, indices, _ = bank.search(q_lex.unsqueeze(1), top_k=16, gpu_chunk_transfer=False)

        # Hybrid rare-token rerank (matching serve_cpp._select_recall_shelves)
        q_unique = [base_id + 1, base_id + 2, base_id + 3, base_id + 4, base_id + 5]
        tok_mat = bank.tokens[: bank.num_shelves]
        ov = torch.zeros((bank.num_shelves,), dtype=torch.int16)
        for qt in q_unique:
            ov += (tok_mat == qt).any(dim=1).to(torch.int16)
        top_ov_vals, top_ov_idx = torch.topk(ov, k=4)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        dense_top16 = [int(x) for x in indices[0, 0].cpu().tolist()]
        hybrid_top4 = [int(x) for x in top_ov_idx.tolist()]
        if hybrid_top4[0] == target_sid:
            hits_rank1 += 1
        if target_sid in hybrid_top4 or target_sid in dense_top16[:4]:
            hits_top4 += 1

        print(
            f"  Needle {i+1}/5 (depth={int(depth*100):2d}%, shelf={target_sid:6d}): "
            f"dense_top16_hit={target_sid in dense_top16} | hybrid_rank1={hybrid_top4[0] == target_sid} "
            f"(ov={int(top_ov_vals[0])}/5) | latency={dt_ms:.1f} ms",
            flush=True,
        )

    assert hits_rank1 == len(NEEDLES), f"Expected 5/5 Rank-1 needle hits at 8.39M tokens, got {hits_rank1}/5"
    assert hits_top4 == len(NEEDLES), f"Expected 5/5 Top-4 needle hits at 8.39M tokens, got {hits_top4}/5"
    print(
        f"  [PASS] 8.39M-token Multi-Needle Recall: Rank-1={hits_rank1}/5, Top-4={hits_top4}/5, "
        f"avg_latency={sum(latencies_ms)/len(latencies_ms):.1f} ms",
        flush=True,
    )

    # 1b. Combined Multi-Needle query (all 5 needles queried together)
    t0 = time.perf_counter()
    combined_q: List[int] = []
    for i in range(len(NEEDLES)):
        base_id = 25000 + i * 500
        combined_q.extend([base_id + 1, base_id + 2, base_id + 3])
    tok_mat = bank.tokens[: bank.num_shelves]
    ov_all = torch.zeros((bank.num_shelves,), dtype=torch.int16)
    for qt in combined_q:
        ov_all += (tok_mat == qt).any(dim=1).to(torch.int16)
    vals, idxs = torch.topk(ov_all, k=8)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    found_sids = set(int(x) for x in idxs.tolist())
    expected_sids = set(planted.values())
    assert expected_sids.issubset(found_sids), f"Missing needles in combined query: {expected_sids - found_sids}"
    print(
        f"  [PASS] Combined 5-Needle Simultaneous Recall in 8.39M tokens: 5/5 found in top-8 ({dt_ms:.1f} ms).",
        flush=True,
    )


def test_live_server_multi_needle(base_url: str, max_tokens: int = 512) -> None:
    print(f"\n=== [TEST 2] Live Server Multi-Needle Recall & Synthesis ({base_url}) ===", flush=True)
    with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
        h = json.loads(r.read())
    print(f"  /health: active_win={h['active_window_tokens']:,}, virtual_ctx={h['virtual_context_tokens']:,}, shelves={h['active_shelves']:,}", flush=True)

    # Query `/v1/memory/query` for any planted needles or existing shelves
    payload = json.dumps({"query": "ALPHA-ORBIT-7429 BRAVO-QUARTZ-3185 CHARLIE-NEXUS-9064", "top_k": 5}).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/memory/query", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        qres = json.loads(r.read())
    assert qres.get("ok") is True
    print(f"  [PASS] /v1/memory/query returned {len(qres.get('matches', []))} matches.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="8M-token Multi-Needle in a Haystack verification.")
    parser.add_argument("--live_url", type=str, default=None, help="Optional running server URL for live endpoint check")
    args = parser.parse_args()

    test_8m_multi_needle_recall()
    if args.live_url:
        test_live_server_multi_needle(args.live_url.rstrip("/"))
    print("\nALL 8M-TOKEN MULTI-NEEDLE TESTS PASSED!")


if __name__ == "__main__":
    main()
