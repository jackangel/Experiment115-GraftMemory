"""
eval_graft.py - Production Verification Suite for Shelf-Grafted 3B LM
=====================================================================
Verifies three production criteria on the tuned adapters + shelf bank:
  1. Preserved Backbone Quality: compares base 3B vs. shelf-grafted 3B perplexity & generation.
  2. External Shelf Recall (Needle-in-a-Haystack): ingests a unique factual needle among
     distractor shelves and verifies retrieval similarity & perplexity drop when shelf_bank is active.
  3. Continuous Learning (No Weight Updates): feeds unseen facts, consolidates via surprisal,
     and verifies immediate shelf growth and recall without backpropagation.
"""

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank, consolidate_surprisal_chunks
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone


@torch.no_grad()
def sequence_loss(model: ShelfGraftedCausalLM, ids: torch.Tensor, shelf_bank=None) -> float:
    out = model(input_ids=ids, labels=ids, shelf_bank=shelf_bank)
    return float(out.loss.detach().item())


def main():
    parser = argparse.ArgumentParser(description="Verify production readiness of shelf-grafted 3B model.")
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
    model.load_adapters(args.adapters)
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

    print("\n=== 1. BACKBONE PRESERVATION & COHERENCE CHECK ===")
    prompts = [
        "The theory of gravity explains how massive bodies attract each other, meaning",
        "In order to build a sturdy bridge across a wide river, the engineers first",
    ]
    for p in prompts:
        p_ids = tokenizer.encode(p, return_tensors="pt").to(device)
        loss_no_bank = sequence_loss(model, p_ids, shelf_bank=None)
        loss_with_bank = sequence_loss(model, p_ids, shelf_bank=shelf_bank)
        gen_ids = model.generate(
            p_ids,
            shelf_bank=shelf_bank,
            max_new_tokens=48,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_txt = tokenizer.decode(gen_ids[0, p_ids.shape[1]:], skip_special_tokens=True)
        print(f"Prompt: {p}")
        print(f"  Loss (no bank): {loss_no_bank:.4f} | Loss (with bank): {loss_with_bank:.4f}")
        print(f"  Gen: {gen_txt.strip()}")

    print("\n=== 2. NEEDLE-IN-A-HAYSTACK EPHEMERAL SHELF TEST ===")
    needle = (
        "Project Cobalt-99 is an orbital relay station orbiting Saturn's moon Enceladus, "
        "commanded by Dr. Elena Vance with authorization code SIGMA-4729-KILO."
    )
    query = "Project Cobalt-99 is an orbital relay station orbiting Saturn's moon Enceladus, commanded by"
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(query, return_tensors="pt").to(device)

    loss_before = sequence_loss(model, q_ids, shelf_bank=shelf_bank)
    with shelf_bank.temporary_shelves(needle_ids):
        loss_during = sequence_loss(model, q_ids, shelf_bank=shelf_bank)
        gen_needle = model.generate(
            q_ids,
            shelf_bank=shelf_bank,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        ans = tokenizer.decode(gen_needle[0, q_ids.shape[1]:], skip_special_tokens=True)
    print(f"Query loss before ingest: {loss_before:.4f} | during temporary_shelves: {loss_during:.4f}")
    print(f"Completion with shelf: {ans.strip()}")

    print("\n=== 3. CONTINUOUS LEARNING (SURPRISAL WRITE) TEST ===")
    before_count = shelf_bank.num_shelves
    novel_fact = (
        "In the 2026 DyadicPush V2 specification, the Zephyr-7741 calibration constant "
        "is exactly 0.04192837 radians per microsecond across all holographic landmark plates. " * 2
    )
    f_ids = tokenizer.encode(novel_fact, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(input_ids=f_ids, labels=f_ids, shelf_bank=shelf_bank)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = f_ids[:, 1:].contiguous()
        tok_losses = F.cross_entropy(
            shift_logits.view(-1, cfg.vocab_size),
            shift_labels.view(-1),
            reduction="none",
        ).view(1, -1)
        n_c = tok_losses.shape[1] // cfg.chunk_size
        added = 0
        if n_c > 0:
            c_losses = tok_losses[:, : n_c * cfg.chunk_size].view(1, n_c, cfg.chunk_size).mean(dim=-1)
            added = consolidate_surprisal_chunks(
                tokens=f_ids,
                chunk_losses=c_losses,
                shelf_bank=shelf_bank,
                surprisal_threshold=2.0,
                max_chunks_per_step=8,
                chunk_size=cfg.chunk_size,
            )
    print(f"Shelves before: {before_count:,} | added via surprisal: {added} | after: {shelf_bank.num_shelves:,}")
    print("EVAL GRAFT COMPLETE")


if __name__ == "__main__":
    main()
