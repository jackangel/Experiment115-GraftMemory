"""
train_curriculum.py - Targeted Copy-QA & Reasoning Memory Fine-Tuning
=====================================================================
Tunes the grafted adapters (CopyPointerHead, ExternalShelfRetriever,
ThoughtStateCarryover, and ReasoningBankRetriever) on three short-sequence
supervision tasks on top of a pretrained adapter checkpoint:
  1. Verbatim Shelf Copy-QA: plant random factual needles in ExternalShelfBank
     alongside distractor shelves and supervise exact answer token prediction.
  2. Cross-Turn Working Memory: Turn 1 encodes hidden variable bindings (X, Y)
     into thought_state; Turn 2 predicts X + Y from thought_state alone.
  3. Dual-Polarity ReasoningBank: paired (+1) strategy and (-1) pitfall
     entries in ReasoningBank supervised on multi-step arithmetic/rate QA.
"""

import argparse
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone
from reasoning_bank import ReasoningBank


def make_copy_qa_sample(rng: random.Random):
    """Generates a random factual record + query + exact answer."""
    code = f"{rng.choice(['ALPHA', 'KRONOS', 'ZEPHYR', 'COBALT', 'HELIOS'])}-{rng.randint(1000, 9999)}-{rng.choice(['DELTA', 'OMEGA', 'SIGMA', 'PRIME'])}"
    depth = rng.randint(1100, 9800)
    temp = rng.randint(105, 395)
    station = f"{rng.choice(['Vespera', 'Nautilus', 'Hyperion', 'Borealis'])}-{rng.randint(1, 99)}"
    lead = rng.choice(["Dr. Elena Vance", "Dr. Marcus Thorne", "Prof. Aris Chen", "Dr. Nadia Lin"])

    kind = rng.randint(0, 2)
    if kind == 0:
        fact = f"ARCHIVE RECORD: Research station {station} operates at a depth of {depth} meters under {lead} with authorization code {code}."
        query = f"ARCHIVE RECORD: Research station {station} operates at a depth of"
        answer = f" {depth} meters under {lead} with authorization code {code}."
    elif kind == 1:
        fact = f"PROTOCOL SPEC: Relay {station} uses encryption key {code} and maintains a critical temperature of {temp} Kelvin."
        query = f"PROTOCOL SPEC: Relay {station} uses encryption key"
        answer = f" {code} and maintains a critical temperature of {temp} Kelvin."
    else:
        fact = f"EXPERIMENT LOG: Supervisor {lead} recorded critical temperature {temp} Kelvin at facility {station} using key {code}."
        query = f"EXPERIMENT LOG: Supervisor {lead} recorded critical temperature"
        answer = f" {temp} Kelvin at facility {station} using key {code}."
    return fact, query, answer


def make_working_mem_pair(rng: random.Random):
    a = rng.randint(10, 49)
    b = rng.randint(10, 49)
    t1 = f"Memory Bind: alpha = {a}, beta = {b}. Hold both values."
    q2 = "Recall alpha and beta and compute alpha + beta:"
    a2 = f" {a} + {b} = {a + b}."
    return t1, q2, a2


def make_reasoning_sample(rng: random.Random):
    r1 = rng.randint(20, 80)
    t1 = rng.randint(2, 5)
    r2 = rng.randint(20, 80)
    t2 = rng.randint(2, 5)
    d1 = r1 * t1
    d2 = r2 * t2
    q = f"A train travels {t1} hours at {r1} mph and then {t2} hours at {r2} mph. Total distance:"
    a = f" {r1}*{t1} + {r2}*{t2} = {d1} + {d2} = {d1 + d2} miles."
    return q, a


def build_masked_labels(tokenizer, prompt: str, answer: str, device: torch.device):
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    a_ids = tokenizer.encode(answer, add_special_tokens=False)
    full = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return (
        torch.tensor([full], dtype=torch.long, device=device),
        torch.tensor([labels], dtype=torch.long, device=device),
    )


def main():
    parser = argparse.ArgumentParser(description="Targeted Copy-QA & Reasoning curriculum tuning.")
    parser.add_argument("--base_model", type=str, default="Nanbeige/Nanbeige4.3-3B")
    parser.add_argument("--resume", type=str, default="checkpoints_nanbeige/best_adapters.pt")
    parser.add_argument("--save_path", type=str, default="checkpoints_nanbeige/best_adapters.pt")
    parser.add_argument("--bank_path", type=str, default="checkpoints_nanbeige/shelf_bank.pt")
    parser.add_argument("--reasoning_bank_path", type=str, default="checkpoints_nanbeige/reasoning_bank.pt")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    backbone, tokenizer = load_base_backbone(args.base_model, load_in_4bit=True, device=args.device)
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    cfg = ShelfGraftConfig(**ckpt["config"])
    cfg.use_copy_head = True
    cfg.use_reasoning_bank = True
    model = ShelfGraftedCausalLM(backbone, cfg)
    model.load_adapters(args.resume, strict=False)
    model.train()

    shelf_bank = ExternalShelfBank(
        d_key=cfg.d_key,
        chunk_size=cfg.chunk_size,
        max_shelves=50_000,
        pin_memory=device.type == "cuda",
        device="cpu",
        vocab_size=cfg.vocab_size,
    )
    if os.path.exists(args.bank_path):
        shelf_bank.load(args.bank_path)

    # Seed ReasoningBank with canonical (+1) and (-1) entries
    rb = ReasoningBank(d_key=cfg.d_key, chunk_size=cfg.chunk_size)
    strat_txt = "Strategy: multiply rate by time for each segment separately, then sum all segment distances."
    pit_txt = "PITFALL: never add speeds directly without multiplying by each segment's duration."
    s_ids = tokenizer.encode(strat_txt, return_tensors="pt").to(device)
    p_ids = tokenizer.encode(pit_txt, return_tensors="pt").to(device)
    with torch.no_grad():
        model(input_ids=s_ids, shelf_bank=shelf_bank)
        rb.add_entry(model.extract_state_key(), s_ids[0], polarity=1, score=1.0)
        model(input_ids=p_ids, shelf_bank=shelf_bank)
        rb.add_entry(model.extract_state_key(), p_ids[0], polarity=-1, score=1.0)

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(model.trainable_parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    t0 = time.time()
    ema_copy, ema_wm, ema_rb = None, None, None
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # 1. Copy-QA task (ephemeral needle inside shelf_bank)
        fact, query, answer = make_copy_qa_sample(rng)
        fact_ids = tokenizer.encode(fact, add_special_tokens=False)
        x_c, y_c = build_masked_labels(tokenizer, query, answer, device)
        with shelf_bank.temporary_shelves(fact_ids):
            out_c = model(input_ids=x_c, labels=y_c, shelf_bank=shelf_bank)
            loss_c = out_c.loss
            (loss_c / 3.0).backward()

        # 2. Cross-turn Working Memory task (Turn 1 -> thought_state -> Turn 2)
        t1_txt, q2_txt, a2_txt = make_working_mem_pair(rng)
        t1_ids = tokenizer.encode(t1_txt, return_tensors="pt").to(device)
        x_w, y_w = build_masked_labels(tokenizer, q2_txt, a2_txt, device)
        _, ts1 = model(input_ids=t1_ids, shelf_bank=shelf_bank, return_thought_state=True)
        out_w = model(input_ids=x_w, labels=y_w, shelf_bank=shelf_bank, thought_state=ts1)
        loss_w = out_w.loss
        (loss_w / 3.0).backward()

        # 3. ReasoningBank (+1 / -1) task
        qr_txt, ar_txt = make_reasoning_sample(rng)
        x_r, y_r = build_masked_labels(tokenizer, qr_txt, ar_txt, device)
        out_r = model(input_ids=x_r, labels=y_r, shelf_bank=shelf_bank, reasoning_bank=rb)
        loss_r = out_r.loss
        (loss_r / 3.0).backward()

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        lc, lw, lr_v = float(loss_c.detach()), float(loss_w.detach()), float(loss_r.detach())
        ema_copy = lc if ema_copy is None else 0.9 * ema_copy + 0.1 * lc
        ema_wm = lw if ema_wm is None else 0.9 * ema_wm + 0.1 * lw
        ema_rb = lr_v if ema_rb is None else 0.9 * ema_rb + 0.1 * lr_v

        if step % 20 == 0 or step == 1:
            copy_gain = float(model.copy_head.logit_gain.detach()) if model.copy_head is not None else 0.0
            print(
                f"Step {step:3d}/{args.steps} | CopyLoss: {ema_copy:.3f} | WMLoss: {ema_wm:.3f} | "
                f"RBLoss: {ema_rb:.3f} | CopyGain: {copy_gain:.2f} | {time.time()-t0:.1f}s",
                flush=True,
            )

    model.save_adapters(args.save_path, extra={"curriculum_steps": args.steps, "ema_copy": ema_copy, "ema_wm": ema_wm, "ema_rb": ema_rb})
    rb.save(args.reasoning_bank_path)
    print(f"[*] Saved curriculum-tuned adapters -> '{args.save_path}' and ReasoningBank -> '{args.reasoning_bank_path}'")


if __name__ == "__main__":
    main()
