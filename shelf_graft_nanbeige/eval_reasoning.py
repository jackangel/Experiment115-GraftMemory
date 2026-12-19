"""
eval_reasoning.py - Verification Suite for Phase 1 & Phase 2 Reasoning Memory
=============================================================================
Tests on the live 4-bit Nanbeige4.3-3B + tuned adapters:
  1. Phase 1: Cross-turn persistent working memory (thought_state carryover ON vs OFF)
     and adaptive deliberation on high-variance hidden states.
  2. Phase 2a: ReasoningBank (+1) analogical transfer across disjoint entities.
  2. Phase 2b: ReasoningBank (-1) pitfall retrieval and inhibitory gate activation.
"""

import argparse
import os
import sys

import torch

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone
from reasoning_bank import ReasoningBank


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Verify Phase 1 & Phase 2 reasoning memory.")
    parser.add_argument("--base_model", type=str, default="Nanbeige/Nanbeige4.3-3B")
    parser.add_argument("--adapters", type=str, default="checkpoints_nanbeige/best_adapters.pt")
    parser.add_argument("--bank", type=str, default="checkpoints_nanbeige/shelf_bank.pt")
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    backbone, tokenizer = load_base_backbone(args.base_model, load_in_4bit=args.load_in_4bit, device=args.device)
    ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
    cfg = ShelfGraftConfig(**ckpt["config"])
    model = ShelfGraftedCausalLM(backbone, cfg)
    model.load_adapters(args.adapters, strict=False)
    model.eval()

    shelf_bank = ExternalShelfBank(
        d_key=cfg.d_key,
        chunk_size=cfg.chunk_size,
        max_shelves=500_000,
        pin_memory=device.type == "cuda",
        device="cpu",
        vocab_size=cfg.vocab_size,
    )
    if os.path.exists(args.bank):
        shelf_bank.load(args.bank)

    reasoning_bank = ReasoningBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size)

    print("\n=== PHASE 1: PERSISTENT CROSS-TURN WORKING MEMORY ===")
    turn1 = "Constraint A: alpha = 17. Constraint B: beta = 29. Keep both values in mind."
    turn2 = "Compute alpha + beta and explain the steps."
    t1_ids = tokenizer.encode(turn1, return_tensors="pt").to(device)
    t2_ids = tokenizer.encode(turn2, return_tensors="pt").to(device)

    _, ts1 = model(input_ids=t1_ids, shelf_bank=shelf_bank, return_thought_state=True)
    out_off = model(input_ids=t2_ids, labels=t2_ids, shelf_bank=shelf_bank, thought_state=None)
    out_on, ts2 = model(
        input_ids=t2_ids,
        labels=t2_ids,
        shelf_bank=shelf_bank,
        thought_state=ts1,
        return_thought_state=True,
    )
    delta_ts = float((ts2 - ts1).abs().mean().item())
    print(f"thought_state shape: {tuple(ts1.shape)} | mean state shift across turn: {delta_ts:.4f}")
    print(f"Turn 2 loss (carryover OFF): {float(out_off.loss):.4f} | (carryover ON): {float(out_on.loss):.4f}")
    for k, ad in model.adapters.items():
        print(f"  Layer {k} stats: {ad.last_stats}")

    print("\n=== PHASE 2: PROCEDURAL & MISTAKE-AVOIDANCE REASONING BANK ===")
    # 2a. Store a verified (+1) strategy on problem A, query with structurally similar problem B
    prob_a = "To solve a two-step rate problem: multiply rate by time for segment 1, then add segment 2."
    prob_a_ids = tokenizer.encode(prob_a, return_tensors="pt").to(device)
    model(input_ids=prob_a_ids, shelf_bank=shelf_bank)
    key_a = model.extract_state_key()
    reasoning_bank.add_entry(key_a, prob_a_ids[0], polarity=1, score=1.0)

    # 2b. Store a pitfall (-1) entry
    pitfall_txt = "PITFALL: adding rates directly without multiplying by each segment's time gives wrong total."
    pit_ids = tokenizer.encode(pitfall_txt, return_tensors="pt").to(device)
    model(input_ids=pit_ids, shelf_bank=shelf_bank)
    key_pit = model.extract_state_key()
    reasoning_bank.add_entry(key_pit, pit_ids[0], polarity=-1, score=1.0)

    prob_b = "A train travels for 2 hours at 60 mph and then 3 hours at 40 mph. Find total distance."
    prob_b_ids = tokenizer.encode(prob_b, return_tensors="pt").to(device)
    out_no_rb = model(input_ids=prob_b_ids, labels=prob_b_ids, shelf_bank=shelf_bank)
    out_with_rb = model(
        input_ids=prob_b_ids,
        labels=prob_b_ids,
        shelf_bank=shelf_bank,
        reasoning_bank=reasoning_bank,
        thought_state=ts2,
    )
    print(
        f"ReasoningBank entries: {reasoning_bank.num_entries} "
        f"(+1: {reasoning_bank.num_positive}, -1: {reasoning_bank.num_negative})"
    )
    print(f"Problem B loss (no ReasoningBank): {float(out_no_rb.loss):.4f} | (with ReasoningBank): {float(out_with_rb.loss):.4f}")
    for k, ad in model.adapters.items():
        print(f"  Layer {k} stats: {ad.last_stats}")

    gen_ids, _ = model.generate(
        prob_b_ids,
        shelf_bank=shelf_bank,
        reasoning_bank=reasoning_bank,
        thought_state=ts2,
        return_thought_state=True,
        max_new_tokens=48,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    print("Generated solution:", tokenizer.decode(gen_ids[0, prob_b_ids.shape[1]:], skip_special_tokens=True).strip())
    print("\nEVAL REASONING COMPLETE")


if __name__ == "__main__":
    main()
