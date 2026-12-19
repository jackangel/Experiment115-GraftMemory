"""
chat_continuous.py - Interactive Continuous-Learning Loop for Shelf-Grafted 3B LM
=================================================================================
Reads from and continuously writes high-surprisal chunks to the persistent
ExternalShelfBank in Host RAM / disk without modifying the frozen 3B weights.

Commands during chat:
  /ingest <path>            Ingest a text/code/markdown file directly into the shelf bank
  /verify pass              Store last reasoning turn as a verified (+1) strategy in ReasoningBank
  /verify fail <correction> Store last turn + correction as a pitfall (-1) in ReasoningBank
  /reset_thought            Clear persistent cross-turn working memory (thought_state)
  /save                     Persist the updated shelf bank & reasoning bank to disk
  /stats                    Show current shelf/reasoning counts and adapter gate openness
  /quit                     Save banks and exit
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank, consolidate_surprisal_chunks
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone
from reasoning_bank import ReasoningBank


@torch.no_grad()
def consolidate_text(model: ShelfGraftedCausalLM, tokenizer, text: str, shelf_bank: ExternalShelfBank, device: torch.device, surprisal_threshold: float = 3.0) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    C = shelf_bank.chunk_size
    if len(ids) < C + 1:
        # Short interaction: pad and ingest directly so it's immediately recallable
        return shelf_bank.ingest_tokens(ids, overwrite_oldest=True)

    toks = torch.tensor([ids[:2048]], dtype=torch.long, device=device)
    out = model(input_ids=toks, labels=toks, shelf_bank=shelf_bank)
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_labels = toks[:, 1:].contiguous()
    tok_losses = F.cross_entropy(
        shift_logits.view(-1, model.config.vocab_size),
        shift_labels.view(-1),
        reduction="none",
    ).view(1, -1)
    n_chunks = tok_losses.shape[1] // C
    if n_chunks == 0:
        return 0
    chunk_losses = tok_losses[:, : n_chunks * C].view(1, n_chunks, C).mean(dim=-1)
    return consolidate_surprisal_chunks(
        tokens=toks,
        chunk_losses=chunk_losses,
        shelf_bank=shelf_bank,
        surprisal_threshold=surprisal_threshold,
        max_chunks_per_step=16,
        chunk_size=C,
    )


def main():
    parser = argparse.ArgumentParser(description="Continuous-learning chat with a shelf-grafted 3B model.")
    parser.add_argument("--base_model", type=str, default="Nanbeige/Nanbeige4.3-3B")
    parser.add_argument("--adapters", type=str, default="checkpoints_nanbeige/best_adapters.pt")
    parser.add_argument("--bank", type=str, default="checkpoints_nanbeige/shelf_bank.pt")
    parser.add_argument("--reasoning_bank", type=str, default="checkpoints_nanbeige/reasoning_bank.pt")
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--surprisal_threshold", type=float, default=3.0)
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
    if os.path.exists(args.reasoning_bank):
        reasoning_bank.load(args.reasoning_bank)

    thought_state = None
    last_turn_text = ""
    last_state_key = None

    print("\n[*] Continuous-learning session ready. Commands: /ingest <file>, /verify pass, /verify fail <fix>, /reset_thought, /stats, /save, /quit.\n")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue

        if user_input == "/quit":
            break
        if user_input == "/reset_thought":
            thought_state = None
            print("[*] Cleared persistent working memory (thought_state).")
            continue
        if user_input == "/save":
            shelf_bank.save(args.bank)
            reasoning_bank.save(args.reasoning_bank)
            print(f"[*] Saved {shelf_bank.num_shelves:,} shelves -> '{args.bank}' and {reasoning_bank.num_entries:,} reasoning entries -> '{args.reasoning_bank}'.")
            continue
        if user_input == "/stats":
            print(f"[*] ExternalShelfBank: {shelf_bank.num_shelves:,} / {shelf_bank.max_shelves:,}")
            print(f"[*] ReasoningBank:     {reasoning_bank.num_entries:,} (+1: {reasoning_bank.num_positive:,}, -1: {reasoning_bank.num_negative:,})")
            print(f"[*] Working Memory:    {'ACTIVE ' + str(tuple(thought_state.shape)) if thought_state is not None else 'EMPTY'}")
            for k, ad in model.adapters.items():
                print(f"    Layer {k}: {ad.last_stats}")
            continue
        if user_input.startswith("/verify "):
            if not last_turn_text or last_state_key is None:
                print("[!] No previous turn to verify.")
                continue
            verdict = user_input[len("/verify "):].strip()
            if verdict == "pass":
                ids = tokenizer.encode(last_turn_text, add_special_tokens=False)
                reasoning_bank.add_entry(last_state_key, ids, polarity=1, score=1.0)
                print(f"[*] Recorded verified (+1) strategy in ReasoningBank (total: {reasoning_bank.num_entries:,}).")
            elif verdict.startswith("fail"):
                correction = verdict[len("fail"):].strip()
                payload = f"PITFALL: {last_turn_text}" + (f" | FIX: {correction}" if correction else "")
                ids = tokenizer.encode(payload, add_special_tokens=False)
                reasoning_bank.add_entry(last_state_key, ids, polarity=-1, score=1.0)
                print(f"[*] Recorded pitfall (-1) in ReasoningBank (total: {reasoning_bank.num_entries:,}).")
            else:
                print("[!] Usage: /verify pass  OR  /verify fail <correction>")
            continue
        if user_input.startswith("/ingest "):
            path = user_input[len("/ingest "):].strip()
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    ids = tokenizer.encode(f.read(), add_special_tokens=False)
                n = shelf_bank.ingest_tokens(ids, overwrite_oldest=True)
                print(f"[*] Ingested {n:,} shelves from '{path}' (total: {shelf_bank.num_shelves:,}).")
            else:
                print(f"[!] File not found: '{path}'")
            continue

        prompt_ids = tokenizer.encode(user_input, return_tensors="pt").to(device)
        out_ids, thought_state = model.generate(
            input_ids=prompt_ids,
            shelf_bank=shelf_bank,
            reasoning_bank=reasoning_bank,
            thought_state=thought_state,
            return_thought_state=True,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )
        reply = tokenizer.decode(out_ids[0, prompt_ids.shape[1]:], skip_special_tokens=True)
        print(f"\nModel> {reply}\n")

        last_turn_text = f"{user_input}\n{reply}"
        last_state_key = model.extract_state_key()

        # Continuous learning: write surprising chunks from this turn into the shelf bank
        added = consolidate_text(model, tokenizer, last_turn_text, shelf_bank, device, args.surprisal_threshold)
        if added > 0:
            print(f"[*] Consolidated +{added} new shelf(ves) (total: {shelf_bank.num_shelves:,}).")

    shelf_bank.save(args.bank)
    reasoning_bank.save(args.reasoning_bank)
    print(f"[*] Session saved ({shelf_bank.num_shelves:,} shelves, {reasoning_bank.num_entries:,} reasoning entries).")


if __name__ == "__main__":
    main()
