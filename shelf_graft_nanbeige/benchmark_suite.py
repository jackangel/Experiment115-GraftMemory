"""
benchmark_suite.py - Peer-Review Benchmark & Ablation Suite for Shelf Graft
===========================================================================
Runs controlled, multi-seed benchmarks on consumer GPU (12 GB VRAM):
  1. 4M-Token Virtual Context Haystack (3 seeds x 3 depths = 9 needles):
     - Compares: (a) Frozen Backbone (No Bank), (b) Prompt-Stuffing RAG,
       (c) Shelf Graft (4.096M-token ExternalShelfBank + CopyPointerHead).
     - Reports Exact-Match (%), Rank-1 Retrieval (%), Loss (nats), Latency (ms), VRAM (MB).
  2. Phase 1 Working Memory Ablation (thought_state Carryover OFF vs ON) across 10 trials.
  3. Phase 2 ReasoningBank Ablation (OFF vs +1 Only vs +1/-1) across 10 trials.
  4. Cross-Architecture Generalization check on a second HF model family (Qwen2.5-0.5B).
"""

import argparse
import json
import os
import random
import statistics
import sys
import time

import torch

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank, compute_chunk_landmarks
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone
from reasoning_bank import ReasoningBank
from symbolic_memory import SymbolicWorkingMemory
from test_4m_and_reasoning import build_4m_haystack
from train_curriculum import build_masked_labels, make_reasoning_sample, make_working_mem_pair


def mean_std(vals):
    if not vals:
        return 0.0, 0.0
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 4), round(s, 4)


@torch.no_grad()
def run_haystack_benchmark(model, tokenizer, cfg, base_tokens, device, target_shelves=64_000, seeds=(101, 202, 303)):
    depths = [
        ("0.4M", 6_400),
        ("2.0M", 32_000),
        ("3.9M", 61_000),
    ]
    no_bank_losses, rag_losses, graft_losses, hybrid_losses = [], [], [], []
    no_bank_em, rag_em, graft_em, hybrid_em = [], [], [], []
    rank1_hits, search_ms_list = [], []
    vram_4m_mb = 0.0

    for seed in seeds:
        rng = random.Random(seed)
        needles = []
        for label, s_idx in depths:
            code = f"{rng.choice(['KRONOS', 'ZEPHYR', 'COBALT', 'HELIOS'])}-{rng.randint(1000, 9999)}-{rng.choice(['DELTA', 'OMEGA', 'SIGMA'])}"
            val = rng.randint(1100, 9800)
            station = f"Unit-{rng.randint(10, 99)}"
            text = (
                f"ARCHIVE RECORD {station}: Facility {station} operates at {val} meters "
                f"with primary authorization key {code} under standard protocol."
            )
            query = f"ARCHIVE RECORD {station}: Facility {station} operates at"
            needles.append({
                "name": f"s{seed}_{label}",
                "shelf_idx": s_idx,
                "text": text,
                "query": query,
                "expected": str(val),
            })

        bank = ExternalShelfBank(
            d_key=cfg.d_key,
            chunk_size=cfg.chunk_size,
            max_shelves=target_shelves + 1000,
            pin_memory=device.type == "cuda",
            device="cpu",
            vocab_size=cfg.vocab_size,
        )
        build_4m_haystack(bank, tokenizer, base_tokens, target_shelves=target_shelves, needles=needles)

        # Warmup cache
        _ = bank.search(torch.randn((1, 1, cfg.d_key), device=device), top_k=cfg.top_k, gpu_chunk_transfer=True)
        if device.type == "cuda":
            vram_4m_mb = max(vram_4m_mb, torch.cuda.memory_allocated() / 1e6)

        for item in needles:
            q_ids = tokenizer.encode(item["query"], return_tensors="pt").to(device)
            ans_str = f" {item['expected']}"
            x_eval, y_eval = build_masked_labels(tokenizer, item["query"], ans_str, device)

            # Search latency & rank-1 hit
            q_lex = compute_chunk_landmarks(q_ids, vocab_size=cfg.vocab_size, d_key=cfg.d_key, device=device)
            t0 = time.perf_counter()
            _, idx, ret_toks = bank.search(q_lex.unsqueeze(1), top_k=cfg.top_k, gpu_chunk_transfer=True)
            search_ms_list.append((time.perf_counter() - t0) * 1000.0)
            rank1_hits.append(1.0 if int(idx[0, 0, 0].item()) == item["shelf_idx"] else 0.0)

            # 1. No-Bank Baseline
            l_nb = float(model(input_ids=x_eval, labels=y_eval, shelf_bank=None).loss.item())
            g_nb = model.generate(q_ids, shelf_bank=None, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            txt_nb = tokenizer.decode(g_nb[0, q_ids.shape[1]:], skip_special_tokens=True)
            no_bank_losses.append(l_nb)
            no_bank_em.append(1.0 if item["expected"] in txt_nb else 0.0)

            # 2. Prompt-Stuffing RAG Baseline (prepend top-k retrieved chunks into prompt)
            rag_prefix = tokenizer.decode(ret_toks[0, 0].reshape(-1).tolist(), skip_special_tokens=True)
            rag_prompt = f"{rag_prefix}\n\n{item['query']}"
            xr_eval, yr_eval = build_masked_labels(tokenizer, rag_prompt, ans_str, device)
            rq_ids = tokenizer.encode(rag_prompt, return_tensors="pt").to(device)
            l_rag = float(model(input_ids=xr_eval, labels=yr_eval, shelf_bank=None).loss.item())
            g_rag = model.generate(rq_ids, shelf_bank=None, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            txt_rag = tokenizer.decode(g_rag[0, rq_ids.shape[1]:], skip_special_tokens=True)
            rag_losses.append(l_rag)
            rag_em.append(1.0 if item["expected"] in txt_rag else 0.0)

            # 3. Shelf Graft (4M ExternalShelfBank + CopyPointerHead)
            l_sg = float(model(input_ids=x_eval, labels=y_eval, shelf_bank=bank).loss.item())
            g_sg = model.generate(q_ids, shelf_bank=bank, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            txt_sg = tokenizer.decode(g_sg[0, q_ids.shape[1]:], skip_special_tokens=True)
            graft_losses.append(l_sg)
            graft_em.append(1.0 if item["expected"] in txt_sg else 0.0)

            # 4. Shelf Graft (Hybrid Rare-Token + Contiguous Pair Recall)
            q_rare = sorted({int(t) for t in q_ids[0].tolist() if int(t) > 500}, reverse=True)[:12]
            tok_mat = bank.tokens[: bank.num_shelves]
            hits = torch.zeros((bank.num_shelves,), dtype=torch.int16)
            for qt in q_rare:
                hits += (tok_mat == qt).any(dim=1).to(torch.int16)
            top_ov_i = int(torch.argmax(hits).item())
            pair_toks = []
            for ci in (top_ov_i, top_ov_i + 1):
                if 0 <= ci < bank.num_shelves:
                    pair_toks.extend(bank.tokens[ci].tolist())
            hyb_prefix = tokenizer.decode(pair_toks, skip_special_tokens=True)
            hyb_prompt = f"[Recalled from 4M+ Memory]\n{hyb_prefix}\n[/Recalled]\n\n{item['query']}"
            xh_eval, yh_eval = build_masked_labels(tokenizer, hyb_prompt, ans_str, device)
            hq_ids = tokenizer.encode(hyb_prompt, return_tensors="pt").to(device)
            l_hyb = float(model(input_ids=xh_eval, labels=yh_eval, shelf_bank=bank).loss.item())
            g_hyb = model.generate(hq_ids, shelf_bank=bank, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            txt_hyb = tokenizer.decode(g_hyb[0, hq_ids.shape[1]:], skip_special_tokens=True)
            hybrid_losses.append(l_hyb)
            hybrid_em.append(1.0 if item["expected"] in txt_hyb else 0.0)

    return {
        "n_trials": len(graft_losses),
        "total_tokens": target_shelves * cfg.chunk_size,
        "vram_4m_mb": round(vram_4m_mb, 1),
        "search_ms": mean_std(search_ms_list),
        "rank1_retrieval_pct": round(100.0 * statistics.mean(rank1_hits), 1),
        "no_bank_loss": mean_std(no_bank_losses),
        "no_bank_em_pct": round(100.0 * statistics.mean(no_bank_em), 1),
        "rag_loss": mean_std(rag_losses),
        "rag_em_pct": round(100.0 * statistics.mean(rag_em), 1),
        "shelf_graft_loss": mean_std(graft_losses),
        "shelf_graft_em_pct": round(100.0 * statistics.mean(graft_em), 1),
        "shelf_graft_hybrid_loss": mean_std(hybrid_losses),
        "shelf_graft_hybrid_em_pct": round(100.0 * statistics.mean(hybrid_em), 1),
    }


@torch.no_grad()
def run_working_memory_ablation(model, tokenizer, device, trials=10):
    rng = random.Random(777)
    off_losses, on_losses, sym_losses = [], [], []
    off_em, sym_em = [], []
    for _ in range(trials):
        t1_txt, q2_txt, a2_txt = make_working_mem_pair(rng)
        expected_sum = a2_txt.strip().split("=")[-1].strip().rstrip(".")
        t1_ids = tokenizer.encode(t1_txt, return_tensors="pt").to(device)
        x_w, y_w = build_masked_labels(tokenizer, q2_txt, a2_txt, device)
        q2_ids = tokenizer.encode(q2_txt, return_tensors="pt").to(device)

        _, ts1 = model(input_ids=t1_ids, return_thought_state=True)
        l_off = float(model(input_ids=x_w, labels=y_w, thought_state=None).loss.item())
        l_on = float(model(input_ids=x_w, labels=y_w, thought_state=ts1).loss.item())
        g_off = model.generate(q2_ids, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        off_em.append(1.0 if expected_sum in tokenizer.decode(g_off[0, q2_ids.shape[1]:], skip_special_tokens=True) else 0.0)

        sym = SymbolicWorkingMemory()
        sym.extract_and_pin(t1_txt)
        sym_q = f"{sym.format_block()}{q2_txt}"
        xs_w, ys_w = build_masked_labels(tokenizer, sym_q, a2_txt, device)
        qs_ids = tokenizer.encode(sym_q, return_tensors="pt").to(device)
        l_sym = float(model(input_ids=xs_w, labels=ys_w, thought_state=ts1).loss.item())
        g_sym = model.generate(qs_ids, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        sym_em.append(1.0 if expected_sum in tokenizer.decode(g_sym[0, qs_ids.shape[1]:], skip_special_tokens=True) else 0.0)

        off_losses.append(l_off)
        on_losses.append(l_on)
        sym_losses.append(l_sym)
    return {
        "trials": trials,
        "carryover_off_loss": mean_std(off_losses),
        "carryover_off_em_pct": round(100.0 * statistics.mean(off_em), 1),
        "carryover_on_loss": mean_std(on_losses),
        "symbolic_on_loss": mean_std(sym_losses),
        "symbolic_on_em_pct": round(100.0 * statistics.mean(sym_em), 1),
    }


@torch.no_grad()
def run_reasoning_bank_ablation(model, tokenizer, cfg, device, trials=10):
    rng = random.Random(888)
    rb_pos = ReasoningBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size)
    rb_both = ReasoningBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size)

    strat_ids = tokenizer.encode(
        "Strategy: multiply rate by time for each segment separately, then sum all segment distances.",
        return_tensors="pt",
    ).to(device)
    pit_ids = tokenizer.encode(
        "PITFALL: never add speeds directly without multiplying by each segment's duration.",
        return_tensors="pt",
    ).to(device)

    model(input_ids=strat_ids)
    k_s = model.extract_state_key()
    rb_pos.add_entry(k_s, strat_ids[0], polarity=1, score=1.0)
    rb_both.add_entry(k_s, strat_ids[0], polarity=1, score=1.0)

    model(input_ids=pit_ids)
    k_p = model.extract_state_key()
    rb_both.add_entry(k_p, pit_ids[0], polarity=-1, score=1.0)

    off_l, pos_l, both_l = [], [], []
    for _ in range(trials):
        q_txt, a_txt = make_reasoning_sample(rng)
        x_r, y_r = build_masked_labels(tokenizer, q_txt, a_txt, device)
        off_l.append(float(model(input_ids=x_r, labels=y_r, reasoning_bank=None).loss.item()))
        pos_l.append(float(model(input_ids=x_r, labels=y_r, reasoning_bank=rb_pos).loss.item()))
        both_l.append(float(model(input_ids=x_r, labels=y_r, reasoning_bank=rb_both).loss.item()))

    return {
        "trials": trials,
        "rb_off_loss": mean_std(off_l),
        "rb_pos_only_loss": mean_std(pos_l),
        "rb_pos_neg_loss": mean_std(both_l),
    }


def run_cross_arch_check(second_model_id: str, device: str):
    """Verifies ShelfGraftedCausalLM attaches and trains cleanly on a second HF architecture."""
    os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        import huggingface_hub.constants as _hfc
        _hfc.HF_HUB_OFFLINE = False
        import transformers.integrations.hub_kernels as _hk
        _hk.kernelize = lambda *a, **kw: None
        _hk._kernels_kernelize = lambda *a, **kw: None
    except Exception:
        pass
    backbone, tok = load_base_backbone(second_model_id, load_in_4bit=False, device=device)
    n_layers = backbone.config.num_hidden_layers
    cfg = ShelfGraftConfig(
        base_model_name_or_path=second_model_id,
        graft_layers=(n_layers // 3, (2 * n_layers) // 3),
        vocab_size=backbone.config.vocab_size,
        hidden_size=backbone.config.hidden_size,
    )
    model = ShelfGraftedCausalLM(backbone, cfg)
    bank = ExternalShelfBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size, max_shelves=500, pin_memory=False, device="cpu", vocab_size=cfg.vocab_size)
    fact = "ARCHIVE RECORD: Station Borealis-77 operates at a depth of 5432 meters."
    bank.ingest_tokens(tok.encode(fact, add_special_tokens=False))
    x, y = build_masked_labels(tok, "ARCHIVE RECORD: Station Borealis-77 operates at a depth of", " 5432 meters.", torch.device(device))
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=5e-4)
    model.train()
    l0 = float(model(input_ids=x, labels=y, shelf_bank=bank).loss.item())
    for _ in range(15):
        opt.zero_grad()
        loss = model(input_ids=x, labels=y, shelf_bank=bank).loss
        loss.backward()
        opt.step()
    model.eval()
    l1 = float(model(input_ids=x, labels=y, shelf_bank=bank).loss.item())
    return {
        "model": second_model_id,
        "model_type": backbone.config.model_type,
        "graft_layers": list(model.config.graft_layers),
        "trainable_params_m": round(model.get_trainable_param_count() / 1e6, 2),
        "loss_before": round(l0, 4),
        "loss_after_15_steps": round(l1, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Run full peer-review benchmark suite.")
    parser.add_argument("--base_model", type=str, default="Nanbeige/Nanbeige4.3-3B")
    parser.add_argument("--adapters", type=str, default="checkpoints_nanbeige/best_adapters.pt")
    parser.add_argument("--data", type=str, default=os.path.join(_PARENT_DIR, "input.txt"))
    parser.add_argument("--target_shelves", type=int, default=64_000)
    parser.add_argument("--second_model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--out_json", type=str, default="results/peer_review_benchmarks.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    backbone, tokenizer = load_base_backbone(args.base_model, load_in_4bit=True, device=args.device)
    ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
    cfg = ShelfGraftConfig(**ckpt["config"])
    cfg.use_copy_head = True
    model = ShelfGraftedCausalLM(backbone, cfg)
    model.load_adapters(args.adapters, strict=False)
    model.eval()

    with open(args.data, "r", encoding="utf-8", errors="ignore") as f:
        base_tokens = torch.tensor(tokenizer.encode(f.read(), add_special_tokens=False), dtype=torch.long)

    print("[*] 1/4 Running 4M-Token Haystack Benchmark (3 seeds x 3 depths)...", flush=True)
    b1 = run_haystack_benchmark(model, tokenizer, cfg, base_tokens, device, target_shelves=args.target_shelves)
    print(json.dumps(b1, indent=2), flush=True)

    print("[*] 2/4 Running Phase 1 Working Memory Ablation (10 trials)...", flush=True)
    b2 = run_working_memory_ablation(model, tokenizer, device, trials=10)
    print(json.dumps(b2, indent=2), flush=True)

    print("[*] 3/4 Running Phase 2 ReasoningBank Ablation (10 trials)...", flush=True)
    b3 = run_reasoning_bank_ablation(model, tokenizer, cfg, device, trials=10)
    print(json.dumps(b3, indent=2), flush=True)

    # Free primary 3B model before loading second architecture
    del model, backbone
    torch.cuda.empty_cache()

    print(f"[*] 4/4 Running Cross-Architecture Generalization Check ({args.second_model})...", flush=True)
    b4 = run_cross_arch_check(args.second_model, args.device)
    print(json.dumps(b4, indent=2), flush=True)

    results = {
        "haystack_4m": b1,
        "working_memory_ablation": b2,
        "reasoning_bank_ablation": b3,
        "cross_architecture_check": b4,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[*] Saved full peer-review benchmarks -> '{args.out_json}'", flush=True)


if __name__ == "__main__":
    main()
