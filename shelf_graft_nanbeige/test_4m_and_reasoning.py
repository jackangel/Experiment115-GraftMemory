"""
test_4m_and_reasoning.py - Full 4-Million-Token Context & Reasoning Verification
================================================================================
Tests the production shelf-grafted Nanbeige4.3-3B system end-to-end on GPU:
  1. Virtual 4M+ Token Context Expansion (64,000 shelves = 4,096,000 tokens)
     - Streams real corpus tokens from input.txt / Parquet into ExternalShelfBank
     - Plants 3 distinct factual needles at ~0.4M, ~2.0M, and ~3.9M tokens
     - Measures VRAM footprint, search latency, needle retrieval rank/sim,
       perplexity drop, and end-to-end generation with vs. without the 4M bank.
  2. Phase 1: Persistent Cross-Turn Working Memory + Adaptive Deliberation
  3. Phase 2: Procedural (+1) & Mistake-Avoidance (-1) ReasoningBank + Persistence
  4. Continuous Learning: Surprisal-driven consolidation at 4M+ scale (no backprop)
"""

import argparse
import json
import os
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank, compute_chunk_landmarks, consolidate_surprisal_chunks
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone
from reasoning_bank import ReasoningBank


def build_4m_haystack(
    shelf_bank: ExternalShelfBank,
    tokenizer,
    base_tokens: torch.Tensor,
    target_shelves: int = 64_000,
    needles: list = None,
):
    """
    Populates `target_shelves` (64,000 * 64 = 4,096,000 tokens) into ExternalShelfBank,
    inserting each needle at its designated shelf index.
    """
    C = shelf_bank.chunk_size
    n_base = base_tokens.numel() // C
    base_chunks = base_tokens[: n_base * C].view(n_base, C)  # [n_base, C]

    needle_map = {}
    for item in (needles or []):
        ids = tokenizer.encode(item["text"], add_special_tokens=False)
        if len(ids) >= C:
            t = torch.tensor(ids[:C], dtype=torch.long)
        else:
            # Repeat or pad cleanly to fill chunk without zero-token dilution
            rep = (ids * ((C // len(ids)) + 1))[:C]
            t = torch.tensor(rep, dtype=torch.long)
        needle_map[item["shelf_idx"]] = (t, item)

    batch_sz = 2048
    for start in range(0, target_shelves, batch_sz):
        end = min(start + batch_sz, target_shelves)
        count = end - start
        idx = torch.arange(start, end) % n_base
        c_batch = base_chunks[idx].clone()
        for s_idx, (n_tok, _) in needle_map.items():
            if start <= s_idx < end:
                c_batch[s_idx - start] = n_tok
        keys = compute_chunk_landmarks(
            c_batch, vocab_size=shelf_bank.vocab_size, d_key=shelf_bank.d_key, device=torch.device("cpu")
        )
        shelf_bank.add_shelves(keys, c_batch, overwrite_oldest=False)

    return needle_map


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="4M-token virtual context & reasoning verification suite.")
    parser.add_argument("--base_model", type=str, default="Nanbeige/Nanbeige4.3-3B")
    parser.add_argument("--adapters", type=str, default="checkpoints_nanbeige/best_adapters.pt")
    parser.add_argument("--data", type=str, default=os.path.join(_PARENT_DIR, "input.txt"))
    parser.add_argument("--target_shelves", type=int, default=64_000, help="64,000 * 64 = 4,096,000 tokens")
    parser.add_argument("--out_json", type=str, default="results/shelf_graft_4m_report.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    t_start = time.time()

    print(f"[*] Loading frozen 4-bit backbone '{args.base_model}' + adapters '{args.adapters}'...")
    backbone, tokenizer = load_base_backbone(args.base_model, load_in_4bit=True, device=args.device)
    ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
    cfg = ShelfGraftConfig(**ckpt["config"])
    model = ShelfGraftedCausalLM(backbone, cfg)
    model.load_adapters(args.adapters, strict=False)
    model.eval()
    vram_base_mb = torch.cuda.memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    print(f"[*] Model ready. Base VRAM: {vram_base_mb:.1f} MB")

    # Prepare base corpus tokens
    with open(args.data, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()
    base_tokens = torch.tensor(tokenizer.encode(raw_text, add_special_tokens=False), dtype=torch.long)

    # 3 distinct needles across 4,096,000 tokens
    needles = [
        {
            "name": "needle_0.4M",
            "shelf_idx": 6_400,  # ~409,600 tokens
            "text": (
                "ARCHIVE RECORD 401-ALPHA: The deep-sea research vessel RV Nautilus-9 discovered "
                "hydrothermal vent field Vespera-12 at a depth of 4,820 meters in the Mariana Trench, "
                "led by oceanographer Dr. Marcus Thorne."
            ),
            "query": "ARCHIVE RECORD 401-ALPHA: The deep-sea research vessel RV Nautilus-9 discovered hydrothermal vent field Vespera-12 at a depth of",
            "expected": "4,820",
        },
        {
            "name": "needle_2.0M",
            "shelf_idx": 32_000,  # ~2,048,000 tokens
            "text": (
                "PROTOCOL SPECIFICATION 88-ZETA: Satellite relay station Helios-Prime operates on "
                "carrier frequency 14.725 GHz with backup encryption key KRONOS-9941-DELTA "
                "maintained at the Atacama ground array."
            ),
            "query": "PROTOCOL SPECIFICATION 88-ZETA: Satellite relay station Helios-Prime operates on carrier frequency 14.725 GHz with backup encryption key",
            "expected": "KRONOS-9941-DELTA",
        },
        {
            "name": "needle_3.9M",
            "shelf_idx": 61_000,  # ~3,904,000 tokens
            "text": (
                "EXPERIMENT LOG 77-OMEGA: In the 2026 superconductor trial, compound YBCO-Fluorite-3 "
                "achieved zero electrical resistance at a critical temperature of 138 Kelvin under "
                "ambient laboratory pressure."
            ),
            "query": "EXPERIMENT LOG 77-OMEGA: In the 2026 superconductor trial, compound YBCO-Fluorite-3 achieved zero electrical resistance at a critical temperature of",
            "expected": "138",
        },
    ]

    print(f"\n=== 1. BUILDING VIRTUAL 4M+ TOKEN SHELF BANK ({args.target_shelves:,} shelves = {args.target_shelves * cfg.chunk_size:,} tokens) ===")
    t_ing = time.time()
    shelf_bank = ExternalShelfBank(
        d_key=cfg.d_key,
        chunk_size=cfg.chunk_size,
        max_shelves=args.target_shelves + 10_000,
        pin_memory=device.type == "cuda",
        device="cpu",
        vocab_size=cfg.vocab_size,
    )
    build_4m_haystack(shelf_bank, tokenizer, base_tokens, target_shelves=args.target_shelves, needles=needles)
    ingest_sec = time.time() - t_ing
    total_tokens = shelf_bank.num_shelves * cfg.chunk_size
    print(f"[*] Ingested {shelf_bank.num_shelves:,} shelves ({total_tokens:,} tokens) in {ingest_sec:.2f}s")

    # Warmup search to sync GPU cache & measure VRAM at 4M tokens
    dummy_q = torch.randn((1, 1, cfg.d_key), device=device)
    _ = shelf_bank.search(dummy_q, top_k=cfg.top_k, gpu_chunk_transfer=True)
    vram_4m_mb = torch.cuda.memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    print(f"[*] VRAM with 4.096M-token ShelfBank cached: {vram_4m_mb:.1f} MB (delta: +{vram_4m_mb - vram_base_mb:.1f} MB)")

    print("\n=== 2. 4M-TOKEN NEEDLE-IN-A-HAYSTACK RETRIEVAL & GENERATION ===")
    needle_results = []
    for item in needles:
        q_ids = tokenizer.encode(item["query"], return_tensors="pt").to(device)
        q_lex = compute_chunk_landmarks(
            q_ids, vocab_size=cfg.vocab_size, d_key=cfg.d_key, device=device
        )
        t_q = time.perf_counter()
        scores, indices, _ = shelf_bank.search(q_lex.unsqueeze(1), top_k=cfg.top_k, gpu_chunk_transfer=True)
        search_ms = (time.perf_counter() - t_q) * 1000.0
        top_idx = indices[0, 0].tolist()
        top_scores = [round(float(s), 4) for s in scores[0, 0].tolist()]
        hit = item["shelf_idx"] in top_idx

        loss_no_bank = float(model(input_ids=q_ids, labels=q_ids, shelf_bank=None).loss.item())
        loss_with_bank = float(model(input_ids=q_ids, labels=q_ids, shelf_bank=shelf_bank).loss.item())

        gen_ids = model.generate(
            q_ids,
            shelf_bank=shelf_bank,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_txt = tokenizer.decode(gen_ids[0, q_ids.shape[1]:], skip_special_tokens=True).strip()
        answer_hit = item["expected"].lower() in gen_txt.lower()

        print(
            f"[{item['name']} @ shelf {item['shelf_idx']:,} (~{item['shelf_idx']*cfg.chunk_size:,} tok)] "
            f"Hit={hit} (top_idx={top_idx}, sim={top_scores[0]}) | search={search_ms:.2f}ms | "
            f"loss: {loss_no_bank:.4f} -> {loss_with_bank:.4f} | AnswerHit={answer_hit}"
        )
        print(f"    Gen: {gen_txt}")
        needle_results.append({
            "name": item["name"],
            "shelf_idx": item["shelf_idx"],
            "token_offset": item["shelf_idx"] * cfg.chunk_size,
            "retrieval_hit": hit,
            "top_k_indices": top_idx,
            "top_sim": top_scores[0],
            "search_ms": round(search_ms, 3),
            "loss_no_bank": round(loss_no_bank, 4),
            "loss_with_bank": round(loss_with_bank, 4),
            "answer_hit": answer_hit,
            "generated": gen_txt,
        })

    print("\n=== 3. PHASE 1: PERSISTENT WORKING MEMORY + ADAPTIVE DELIBERATION ===")
    t1 = tokenizer.encode("Constraint: X = 42, Y = 58. Remember both.", return_tensors="pt").to(device)
    t2 = tokenizer.encode("What is X + Y? Show the calculation.", return_tensors="pt").to(device)
    _, ts1 = model(input_ids=t1, shelf_bank=shelf_bank, return_thought_state=True)
    _, ts2 = model(input_ids=t2, shelf_bank=shelf_bank, thought_state=ts1, return_thought_state=True)
    ts_shift = float((ts2 - ts1).abs().mean().item())
    delib_steps = {k: ad.last_stats.get("delib_steps") for k, ad in model.adapters.items()}
    print(f"[*] thought_state shape={tuple(ts1.shape)} | cross-turn shift={ts_shift:.4f} | delib_steps={delib_steps}")

    print("\n=== 4. PHASE 2: REASONING BANK (+1 STRATEGY / -1 PITFALL) & PERSISTENCE ===")
    rb = ReasoningBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size)
    strat = "Strategy: multiply rate by time for each leg, then sum distances."
    strat_ids = tokenizer.encode(strat, return_tensors="pt").to(device)
    model(input_ids=strat_ids, shelf_bank=shelf_bank)
    rb.add_entry(model.extract_state_key(), strat_ids[0], polarity=1, score=1.0)

    pit = "PITFALL: never sum speeds directly without multiplying by duration."
    pit_ids = tokenizer.encode(pit, return_tensors="pt").to(device)
    model(input_ids=pit_ids, shelf_bank=shelf_bank)
    rb.add_entry(model.extract_state_key(), pit_ids[0], polarity=-1, score=1.0)

    q_reason = tokenizer.encode("A car drives 2h at 50 mph and 3h at 70 mph. Total distance?", return_tensors="pt").to(device)
    _ = model(input_ids=q_reason, shelf_bank=shelf_bank, reasoning_bank=rb, thought_state=ts2)
    l20_stats = model.adapters[str(cfg.graft_layers[-1])].last_stats
    with tempfile.TemporaryDirectory() as td:
        rb_path = os.path.join(td, "rb.pt")
        rb.save(rb_path)
        rb2 = ReasoningBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size)
        rb2.load(rb_path)
        assert rb2.num_entries == 2 and rb2.num_positive == 1 and rb2.num_negative == 1
    print(f"[*] ReasoningBank verified (+1/-1 + save/load). L{cfg.graft_layers[-1]} stats: {l20_stats}")

    print("\n=== 5. CONTINUOUS LEARNING (SURPRISAL WRITE AT 4M+ SCALE) ===")
    shelves_before = shelf_bank.num_shelves
    novel = (
        "CONTINUOUS UPDATE 2026: Quantum coupler QX-900 operates at 4.18 GHz with "
        "flux bias 0.00314 Tesla inside cryostat bay C-12. " * 2
    )
    n_ids = tokenizer.encode(novel, return_tensors="pt").to(device)
    out = model(input_ids=n_ids, labels=n_ids, shelf_bank=shelf_bank)
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_labels = n_ids[:, 1:].contiguous()
    tok_losses = F.cross_entropy(
        shift_logits.view(-1, cfg.vocab_size),
        shift_labels.view(-1),
        reduction="none",
    ).view(1, -1)
    n_c = tok_losses.shape[1] // cfg.chunk_size
    added_cont = 0
    if n_c > 0:
        c_losses = tok_losses[:, : n_c * cfg.chunk_size].view(1, n_c, cfg.chunk_size).mean(dim=-1)
        added_cont = consolidate_surprisal_chunks(
            tokens=n_ids,
            chunk_losses=c_losses,
            shelf_bank=shelf_bank,
            surprisal_threshold=2.0,
            max_chunks_per_step=8,
            chunk_size=cfg.chunk_size,
        )
    print(f"[*] Shelves before: {shelves_before:,} | added: +{added_cont} | after: {shelf_bank.num_shelves:,}")

    report = {
        "base_model": args.base_model,
        "adapters": args.adapters,
        "total_virtual_tokens": total_tokens,
        "total_shelves": shelf_bank.num_shelves,
        "ingest_time_s": round(ingest_sec, 2),
        "vram_base_mb": round(vram_base_mb, 1),
        "vram_4m_mb": round(vram_4m_mb, 1),
        "vram_4m_delta_mb": round(vram_4m_mb - vram_base_mb, 1),
        "needle_results": needle_results,
        "phase1_thought_shift": round(ts_shift, 4),
        "phase1_delib_steps": delib_steps,
        "phase2_reasoning_entries": rb.num_entries,
        "continuous_learning_added": added_cont,
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[*] Full 4M+ verification report saved to '{args.out_json}'")


if __name__ == "__main__":
    main()
