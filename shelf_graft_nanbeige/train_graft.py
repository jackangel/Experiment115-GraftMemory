"""
train_graft.py - Production Trainer for Shelf-Grafted Frozen 3B Causal LM
=========================================================================
Freezes a 4-bit NF4 / BF16 pretrained Causal LM (e.g. Nanbeige/Nanbeige4.3-3B)
and trains ONLY the grafted ExternalShelfRetriever + LatentThoughtWorkspace
adapters, while continuously consolidating high-surprisal chunks into the
persistent ExternalShelfBank in Host RAM.

Supports:
  - Multi-dataset Parquet streaming via dataset_mixer.py (--datasets)
  - Single-text-file mode (--data)
  - 8-bit AdamW (--optimizer adamw8bit) / Adafactor / AdamW
  - Cosine LR schedule with linear warmup
  - Chunked cross-entropy for low-VRAM surprisal consolidation
  - Held-out validation, gate/similarity telemetry, and periodic generation
"""

import argparse
import math
import os
import sys
import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from dataset_mixer import (
    DatasetMixer,
    Ledger,
    parse_dataset_specs,
    parse_text_columns,
    reconcile_completed,
    reconcile_positions,
    write_completed_log,
    write_positions_log,
)
from external_shelf_store import ExternalShelfBank, consolidate_surprisal_chunks
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone


def parse_layers(spec: str) -> Tuple[int, ...]:
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def get_lr(step: int, warmup_steps: int, max_steps: int, peak_lr: float, min_lr: float) -> float:
    if step <= warmup_steps:
        return peak_lr * max(1, step) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def chunked_chunk_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int,
    vocab_size: int,
    slice_tokens: int = 256,
) -> Optional[torch.Tensor]:
    """Computes per-chunk mean cross-entropy without materializing [B*T, V] in float32."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    B, T_s, _ = shift_logits.shape
    n_chunks = T_s // chunk_size
    if n_chunks == 0:
        return None
    usable = n_chunks * chunk_size
    losses = torch.empty((B, usable), device=logits.device, dtype=torch.float32)
    for start in range(0, usable, slice_tokens):
        end = min(start + slice_tokens, usable)
        sl = shift_logits[:, start:end, :].reshape(-1, vocab_size).float()
        lb = shift_labels[:, start:end].reshape(-1)
        losses[:, start:end] = F.cross_entropy(sl, lb, reduction="none").view(B, end - start)
    return losses.view(B, n_chunks, chunk_size).mean(dim=-1)


def load_token_stream(data_path: str, tokenizer) -> torch.Tensor:
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training text file '{data_path}' not found.")
    with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long)


def sample_batch_from_stream(tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    max_start = len(tokens) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token stream length ({len(tokens)}) must exceed seq_len ({seq_len}).")
    starts = torch.randint(0, max_start, (batch_size,))
    return torch.stack([tokens[s : s + seq_len] for s in starts]).to(device)


@torch.no_grad()
def evaluate_val(
    model: ShelfGraftedCausalLM,
    val_batches: List[torch.Tensor],
    shelf_bank: ExternalShelfBank,
    device: torch.device,
) -> Optional[float]:
    if not val_batches:
        return None
    model.eval()
    total = 0.0
    for batch in val_batches:
        batch = batch.to(device)
        out = model(input_ids=batch, labels=batch, shelf_bank=shelf_bank)
        total += float(out.loss.detach().item())
    model.train()
    return total / len(val_batches)


def format_adapter_stats(model: ShelfGraftedCausalLM) -> str:
    parts = []
    for k, ad in model.adapters.items():
        st = ad.last_stats
        if not st:
            continue
        eg = st.get("gate_openness")
        sim = st.get("mean_retrieval_sim")
        tg = st.get("thought_gate_mean")
        s_items = []
        if eg is not None:
            s_items.append(f"extG={float(eg):.3f}")
        if sim is not None:
            s_items.append(f"sim={float(sim):.2f}")
        if tg is not None:
            s_items.append(f"thG={float(tg):.3f}")
        if s_items:
            parts.append(f"L{k}({','.join(s_items)})")
    return " ".join(parts) if parts else "-"


def build_optimizer(args, params):
    if args.optimizer == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    if args.optimizer == "adafactor":
        return torch.optim.Adafactor(params, lr=args.lr, weight_decay=0.01)
    return torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)


def main():
    parser = argparse.ArgumentParser(description="Production trainer for shelf-grafted frozen 3B HF Causal LM.")
    parser.add_argument("--base_model", type=str, default="Nanbeige/Nanbeige4.3-3B")
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--graft_layers", type=str, default="10,20", help="Comma-separated decoder layer indices")
    parser.add_argument("--use_thought_blackboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tune_reasoning_only", action="store_true", help="Freeze ExternalShelfRetriever/ThoughtBlackboard and tune only ReasoningBankRetriever + ThoughtStateCarryover")

    # Data sources
    parser.add_argument("--datasets", nargs="+", default=None, metavar="NAME=PATH[:WEIGHT]", help="Mixed parquet specs")
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--mix_temperature", type=float, default=1.0)
    parser.add_argument("--mix_chunk", type=int, default=2048)
    parser.add_argument("--data", type=str, default=os.path.join(_PARENT_DIR, "input.txt"), help="Fallback single text file")

    # Training
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--optimizer", type=str, default="adamw8bit", choices=["adamw8bit", "adafactor", "adamw"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--val_batches", type=int, default=6)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=200)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="checkpoints_nanbeige")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    # Shelf & Continuous Learning
    parser.add_argument("--d_key", type=int, default=64)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--min_sim", type=float, default=0.68)
    parser.add_argument("--init_gate_bias", type=float, default=-3.0)
    parser.add_argument("--bank_size", type=int, default=500_000)
    parser.add_argument("--prepopulate_chunks", type=int, default=2000)
    parser.add_argument("--surprisal_threshold", type=float, default=3.5)
    parser.add_argument("--max_writes_per_step", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"[*] Loading frozen backbone: {args.base_model} (4bit={args.load_in_4bit}, device={args.device})")
    backbone, tokenizer = load_base_backbone(args.base_model, load_in_4bit=args.load_in_4bit, device=args.device)

    cfg = ShelfGraftConfig(
        base_model_name_or_path=args.base_model,
        graft_layers=parse_layers(args.graft_layers),
        d_key=args.d_key,
        chunk_size=args.chunk_size,
        top_k=args.top_k,
        min_sim=args.min_sim,
        init_gate_bias=args.init_gate_bias,
        use_thought_blackboard=args.use_thought_blackboard,
        vocab_size=backbone.config.vocab_size,
        hidden_size=backbone.config.hidden_size,
    )
    model = ShelfGraftedCausalLM(backbone, cfg)
    start_step = 0
    best_val_loss = float("inf")
    if args.resume and os.path.exists(args.resume):
        ckpt = model.load_adapters(args.resume)
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[*] Resumed adapters from '{args.resume}' at step {start_step}")

    print(f"[*] Grafted layers: {model.config.graft_layers} | Trainable: {model.get_trainable_param_count():,} ({model.get_trainable_param_count()/1e6:.2f}M)")

    shelf_bank = ExternalShelfBank(
        d_key=cfg.d_key,
        chunk_size=cfg.chunk_size,
        max_shelves=args.bank_size,
        pin_memory=device.type == "cuda",
        device="cpu",
        vocab_size=cfg.vocab_size,
    )
    bank_path = os.path.join(args.save_dir, "shelf_bank.pt")
    if args.resume and os.path.exists(bank_path):
        shelf_bank.load(bank_path)

    # Setup data source (mixed parquet or single file)
    mixer = None
    ledger = None
    log_path = os.path.join(args.save_dir, "completed_files.json")
    pos_log_path = os.path.join(args.save_dir, "parquet_positions.json")
    val_batches: List[torch.Tensor] = []

    if args.datasets:
        specs = parse_dataset_specs(args.datasets, temperature=args.mix_temperature)
        ledger = Ledger(reconcile_completed(argparse.Namespace(reset_completed=False, completed_log=None), None, log_path))
        positions = reconcile_positions(argparse.Namespace(), None, pos_log_path)
        default_col, col_map = parse_text_columns(args.text_column)
        mixer = DatasetMixer(
            specs,
            tokenizer,
            args.seq_len,
            args.mix_chunk,
            args.mix_temperature,
            default_col,
            col_map,
            ledger,
            seed=args.seed,
            positions=positions,
        )
        print(f"[*] Mixed Parquet streaming active across {len(mixer.active)} dataset(s).")
        for _ in range(args.val_batches):
            xb, _ = mixer.get_batch(args.batch_size, "cpu", seq_len=args.seq_len)
            val_batches.append(xb)
        if shelf_bank.num_shelves == 0 and args.prepopulate_chunks > 0:
            pre_toks = []
            needed_toks = args.prepopulate_chunks * cfg.chunk_size
            while sum(t.numel() for t in pre_toks) < needed_toks:
                xb, _ = mixer.get_batch(1, "cpu", seq_len=args.seq_len)
                pre_toks.append(xb.reshape(-1))
            added = shelf_bank.ingest_tokens(torch.cat(pre_toks)[:needed_toks], overwrite_oldest=True)
            print(f"[*] Pre-populated {added:,} shelves from Parquet mixer.")
    else:
        tokens = load_token_stream(args.data, tokenizer)
        split = int(0.95 * len(tokens))
        train_tokens = tokens[:split]
        val_tokens = tokens[split:]
        print(f"[*] Single-file mode '{args.data}': train={len(train_tokens):,} val={len(val_tokens):,} tokens")
        for _ in range(args.val_batches):
            if len(val_tokens) > args.seq_len + 1:
                val_batches.append(sample_batch_from_stream(val_tokens, args.batch_size, args.seq_len, torch.device("cpu")))
        if shelf_bank.num_shelves == 0 and args.prepopulate_chunks > 0:
            added = shelf_bank.ingest_tokens(train_tokens[: args.prepopulate_chunks * cfg.chunk_size], overwrite_oldest=True)
            print(f"[*] Pre-populated {added:,} shelves from '{args.data}'.")

    if args.tune_reasoning_only:
        for p in model.trainable_parameters():
            p.requires_grad = False
        train_params = list(model.reasoning_parameters())
        for p in train_params:
            p.requires_grad = True
        print(f"[*] --tune_reasoning_only active: tuning {sum(p.numel() for p in train_params):,} reasoning params.")
    else:
        train_params = list(model.trainable_parameters())

    optimizer = build_optimizer(args, train_params)
    print(f"[*] Optimizer: {args.optimizer} ({type(optimizer).__name__})")
    model.train()

    t0 = time.time()
    for step in range(start_step + 1, args.max_steps + 1):
        cur_lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        written_this_step = 0

        for _ in range(args.grad_accum):
            if mixer is not None:
                batch, _ = mixer.get_batch(args.batch_size, args.device, seq_len=args.seq_len)
            else:
                batch = sample_batch_from_stream(train_tokens, args.batch_size, args.seq_len, device)

            out = model(input_ids=batch, labels=batch, shelf_bank=shelf_bank)
            loss = out.loss / args.grad_accum
            loss.backward()
            total_loss += float(out.loss.detach().item()) / args.grad_accum

            if out.logits is not None:
                c_losses = chunked_chunk_losses(out.logits, batch, cfg.chunk_size, cfg.vocab_size)
                if c_losses is not None:
                    written_this_step += consolidate_surprisal_chunks(
                        tokens=batch,
                        chunk_losses=c_losses,
                        shelf_bank=shelf_bank,
                        surprisal_threshold=args.surprisal_threshold,
                        max_chunks_per_step=args.max_writes_per_step,
                        chunk_size=cfg.chunk_size,
                    )

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        optimizer.step()

        if mixer is not None:
            mixer.commit_positions()

        if step % args.log_interval == 0 or step == start_step + 1:
            dt = time.time() - t0
            vram_mb = torch.cuda.memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            gate_str = format_adapter_stats(model)
            print(
                f"Step {step:4d}/{args.max_steps} | Loss: {total_loss:.4f} | LR: {cur_lr:.2e} | "
                f"Shelves: {shelf_bank.num_shelves:,} (+{written_this_step}) | {gate_str} | "
                f"VRAM: {vram_mb:.0f}MB | {dt:.1f}s",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == args.max_steps:
            val_loss = evaluate_val(model, val_batches, shelf_bank, device)
            if val_loss is not None:
                ppl = math.exp(min(20.0, val_loss))
                print(f"[EVAL @ Step {step}] Val Loss: {val_loss:.4f} | Val PPL: {ppl:.2f}", flush=True)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = os.path.join(args.save_dir, "best_adapters.pt")
                    model.save_adapters(best_path, extra={"step": step, "val_loss": val_loss, "best_val_loss": best_val_loss})
                    print(f"[*] Saved new best adapters -> '{best_path}'", flush=True)

            # Quick supervised generation check
            model.eval()
            prompt = "In order to build a sturdy bridge across a wide river, the engineers first"
            p_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
            gen_ids = model.generate(
                p_ids,
                shelf_bank=shelf_bank,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_txt = tokenizer.decode(gen_ids[0, p_ids.shape[1]:], skip_special_tokens=True)
            print(f"[GEN @ Step {step}] {prompt}{gen_txt}", flush=True)
            model.train()

        if step % args.save_interval == 0 or step == args.max_steps:
            adapter_path = os.path.join(args.save_dir, "graft_adapters.pt")
            model.save_adapters(adapter_path, extra={"step": step, "loss": total_loss, "best_val_loss": best_val_loss})
            shelf_bank.save(bank_path)
            if mixer is not None and ledger is not None:
                write_completed_log(log_path, ledger.snapshot(), step)
                write_positions_log(pos_log_path, mixer.get_positions(), step)
            print(f"[*] Saved checkpoint @ step {step} -> '{args.save_dir}'", flush=True)


if __name__ == "__main__":
    main()
