# Shelf Graft: Million-Token External Memory & Continuous Learning for Frozen LLMs

**Shelf Graft** is a lightweight, model-agnostic method for equipping any pretrained HuggingFace Causal LM (Llama, Qwen, Mistral, Nanbeige, Gemma, etc.) with **million-token external memory**, **persistent cross-turn working memory**, and **zero-backprop continuous learning** on consumer GPUs (e.g., 12 GB VRAM).

Instead of pretraining a custom architecture from scratch or paying quadratic $O(T^2)$ KV-cache costs, Shelf Graft **freezes** a quantized (4-bit NF4) or BF16 pretrained backbone and attaches trainable memory adapters to a few intermediate decoder layers via forward hooks. Only the grafted adapters are tuned—preserving the backbone's pretrained knowledge while unlocking 4M+ token retrieval and online memory consolidation.

---

## Method Overview

```
Frozen Pretrained Backbone (4-bit NF4, BF16, or GGUF, e.g. 0.5B–35B params)
  │
  ├──▶ Layer 0 .. L_a ──▶ [GraftedLayerAdapter] ──▶ Layer L_a+1 .. L_b ──▶ [GraftedLayerAdapter] ──▶ LM Head
                                │                                                  │
                                ├── 1. ExternalShelfRetriever ◀──▶ ExternalShelfBank (Host RAM / NVMe mmap, 4M+ tokens)
                                ├── 2. ReasoningBankRetriever ◀──▶ ReasoningBank (+1 Strategies / -1 Pitfalls)
                                └── 3. LatentThoughtWorkspace + SymbolicWorkingMemory (Cross-Turn State)
```

### Design Principles (Why It Works on Any Frozen LLM)

1. **Non-Invasive Forward-Hook Grafting:** Instead of modifying the backbone's attention architecture or retraining from scratch, Shelf Graft freezes all pretrained weights and attaches lightweight adapters at 2–3 intermediate decoder layers (typically $\lfloor L/3 \rfloor$ and $\lfloor 2L/3 \rfloor$).
2. **Near-Closed Gate Initialization (`b_init = -3.0`):** Every memory residual gate starts near-closed ($\sigma(-3.0) \approx 4.7\%$) and is attenuated by retrieval cosine similarity. At step 0, the frozen LLM retains its exact pretrained capabilities; as the adapters train, they smoothly open only when retrieved memory reduces loss.
3. **Bounded Active KV Cache + Unlimited Virtual Spillover:** The backbone's live attention window is capped at $W_{\text{active}}$ (e.g., `8K`–`64K` tokens). Overflow tokens spill into `ExternalShelfBank` in Host RAM (`~512 MB` per `1M` shelves / `64M` tokens), keeping GPU VRAM nearly constant ($O(1)$ in session length).

---

### How to Implement Shelf Graft on Any LLM (Architecture-Agnostic Recipe)

You can implement this method on any causal transformer (Llama, Qwen, Mistral, Gemma, Nanbeige, etc.) in either **PyTorch** (for training/fine-tuning) or **C++/GGUF** (for high-speed inference):

#### 1. Chunking & Scale-Invariant Landmark Indexing (`ExternalShelfBank`)
- Partition any overflow context, document corpus, or high-surprisal turn into fixed chunks of $C = 64$ tokens.
- Assign each token ID $t$ a deterministic unit vector from a seed-locked projection table $P \in \mathbb{R}^{V \times d_{\text{key}}}$ ($d_{\text{key}} = 64$). A chunk's **lexical landmark key** is:
  $$k_{\text{lex}} = \mathrm{normalize}\!\left(\sum_{t \in \text{chunk}} P[t]\right) \in \mathbb{R}^{d_{\text{key}}}$$
- Store `(keys, token_ids)` in Host RAM (pinned memory or `mmap` on NVMe). For retrieval from hidden state $h \in \mathbb{R}^{B \times T \times D}$, compute window queries over stride $S$:
  $$q = \mathrm{normalize}\!\left(q_{\text{lex}} + \alpha \cdot \mathrm{normalize}(W_q \bar{h}_{\text{win}})\right)$$
  and fetch the top-$k$ shelves by cosine similarity (`<1 ms` for `64,000` shelves = `4.096M` tokens).
- **Hybrid Rare-Token + Contiguous-Pair Recall:** For exact entity/number lookup over millions of tokens, rerank or scan spilled shelves using rare query token IDs (e.g., high-ID BPE tokens) and retrieve **contiguous pairs** $(s_i, s_i + 1)$ so facts straddling a 64-token boundary are never truncated.

#### 2. RETRO-Style Chunked Cross-Attention & Surprisal Gating
- Embed the retrieved `[B, S, k, C]` token IDs using the **frozen backbone's own input embedding matrix** (`get_input_embeddings()`), avoiding a separate encoder.
- Project keys/values ($K_{\text{mem}}, V_{\text{mem}}$) and run scaled dot-product attention from the layer's hidden states $Q_{\text{fine}} = W_{\text{qf}} h_{\text{win}}$:
  $$m = W_{\text{out}}\,\mathrm{SDPA}(Q_{\text{fine}}, K_{\text{mem}}, V_{\text{mem}})$$
- Attenuate by retrieval confidence $\gamma = \mathrm{clamp}\!\left(\frac{\max(\text{sim}) - \text{sim}_{\min}}{1 - \text{sim}_{\min}}, 0, 1\right)$ and fuse via a learned gate:
  $$g = \sigma(W_g h + b_{\text{init}}), \qquad h' = h + g \odot (\gamma \cdot m)$$

#### 3. Dual-Polarity Procedural Memory (`ReasoningBank`)
- Maintain a second Host RAM bank storing `(state_key, trace_tokens, polarity, score)` where `state_key` $= \mathrm{normalize}(W_s \bar{h})$ captures abstract task structure rather than surface words:
  - **`+1` (Verified Strategies):** Successful reasoning traces retrieved and gated in positively ($+ g_+ \odot m_+$).
  - **`-1` (Pitfalls & Corrections):** Failed attempts paired with fixes retrieved through an **inhibitory projection** ($- g_- \odot m_-$, `init_neg_bias = -4.0`) to steer generation away from known failure modes.

#### 4. Dual Working Memory (Latent + Symbolic)
- **Latent (`LatentThoughtWorkspace` + `ThoughtStateCarryover`):** Compact `[B, 16, 64]` slots updated via causal read-before-write blocks, blended across turns with a learned sigmoid gate, and refined with adaptive deliberation steps when hidden-state variance is high.
- **Symbolic (`SymbolicWorkingMemory`):** Lightweight per-session `key = value` extractor/store (`max_slots = 32`) injected as `[Working Memory: k1 = v1, ...]` so exact multi-digit numbers and variable bindings are preserved without lossy vector compression.

#### 5. Zero-Backprop Continuous Learning
- **Surprisal Write Consolidation:** After any forward pass or chat turn, compute per-chunk cross-entropy loss. Any chunk exceeding `surprisal_threshold` (e.g. `3.5` nats) is immediately written to `ExternalShelfBank` without backpropagation.
- **Verifier Consolidation:** Passing/failing turns can be written to `ReasoningBank` (`+1` / `-1`) via `/verify` or `/v1/memory/verify`.

#### 6. Attaching to PyTorch or C++ (`llama.cpp`) Runtimes
- **PyTorch / HuggingFace (`graft_model.py`):** Locate the decoder `ModuleList` (`model.layers`, `transformer.h`, or `gpt_neox.layers`), register a pre-hook to track `input_ids` across prefill and KV-cached `T=1` decode steps, register forward hooks on your chosen `--graft_layers`, freeze the backbone, and tune only the adapters (`adamw8bit` or `adafactor`).
- **C++ / GGUF Sidecar (`serve_cpp.py`):** Load any GGUF in `llama.cpp` (`n_gpu_layers=-1`, `embedding=True`), extract the live C++ hidden state via `llama_get_embeddings_ith(-1)`, run `ExternalShelfBank` + `ReasoningBank` lookup, and inject recalled context / logit biases in a `logits_processor` at native C++/CUDA decode speed (`36+ tok/s`).

---

## Applying Shelf Graft to Any HuggingFace Model

`ShelfGraftedCausalLM` locates decoder layers automatically across standard HuggingFace architectures (`model.layers`, `transformer.h`, `gpt_neox.layers`). To adapt it to another model:

1. Pass any HF repo ID or local directory via `--base_model` (e.g., `Qwen/Qwen2.5-3B`, `meta-llama/Llama-3.2-3B`, `mistralai/Mistral-7B-v0.3`, `Nanbeige/Nanbeige4.3-3B`).
2. Choose 2–3 evenly spaced decoder layer indices for `--graft_layers` (e.g., `"10,20"` for a 22–24 layer model, or `"10,20,28"` for a 32-layer model).
3. Tune **only** the grafted adapters on your target corpus (or mixed Parquet datasets via `../dataset_mixer.py`).

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r shelf_graft_nanbeige/requirements.txt
```

### 2. Download Pretrained Checkpoints (Optional — Skip Training)
Pretrained adapter and memory bank checkpoints for `Nanbeige/Nanbeige4.3-3B` are hosted on HuggingFace at **[jackangel/NanbeigeMemoryGraft](https://huggingface.co/jackangel/NanbeigeMemoryGraft)** (`best_adapters.pt`, `shelf_bank.pt`, `reasoning_bank.pt`):

```bash
huggingface-cli download jackangel/NanbeigeMemoryGraft \
  best_adapters.pt shelf_bank.pt reasoning_bank.pt \
  --local-dir checkpoints_nanbeige
```

### 3. Tune the Grafted Adapters (12 GB GPU)

**Single text file:**
```bash
python shelf_graft_nanbeige/train_graft.py \
  --base_model "Nanbeige/Nanbeige4.3-3B" \
  --load_in_4bit \
  --graft_layers "10,20" \
  --data input.txt \
  --seq_len 1024 --batch_size 1 --grad_accum 8 \
  --optimizer adamw8bit --lr 3e-4 --max_steps 400 \
  --save_dir checkpoints_nanbeige
```

**Multi-dataset Parquet streaming:**
```bash
python shelf_graft_nanbeige/train_graft.py \
  --base_model "Nanbeige/Nanbeige4.3-3B" \
  --load_in_4bit \
  --graft_layers "10,20" \
  --datasets "FineWeb=/path/to/fineweb:0.55" "ThePile=/path/to/pile:0.25" "Wikipedia=/path/to/wiki:0.05" "GitHubCode=/path/to/code:0.10" "OpenWebMath=/path/to/math:0.02" "Gutenberg=/path/to/books:0.03" \
  --text_column "wiki=text,code=content" \
  --seq_len 1024 --batch_size 1 --grad_accum 8 \
  --optimizer adamw8bit --lr 3e-4 --max_steps 400 \
  --save_dir checkpoints_nanbeige
```

*(Add `--tune_reasoning_only --resume checkpoints_nanbeige/best_adapters.pt` to freeze the shelf retriever and tune only `ReasoningBankRetriever` + `ThoughtStateCarryover`.)*

### 4. Continuous-Learning Interactive Chat
```bash
python shelf_graft_nanbeige/chat_continuous.py \
  --base_model "Nanbeige/Nanbeige4.3-3B" \
  --adapters checkpoints_nanbeige/best_adapters.pt \
  --bank checkpoints_nanbeige/shelf_bank.pt \
  --reasoning_bank checkpoints_nanbeige/reasoning_bank.pt
```
Chat commands:
- `/ingest <path>` — Ingest a file/codebase directly into `ExternalShelfBank`.
- `/verify pass` — Record the last turn as a `+1` verified strategy in `ReasoningBank`.
- `/verify fail <correction>` — Record the last turn + fix as a `-1` pitfall in `ReasoningBank`.
- `/reset_thought` — Clear persistent working memory (`thought_state`) for a new task.
- `/stats` / `/save` / `/quit` — Inspect gate & bank telemetry or persist banks to disk.

### 5. Serve Over HTTP (OpenAI-Compatible + Memory API)

**Option A — High-Speed C++/CUDA GGUF Server (`serve_cpp.py`, 35+ tok/s on RTX 4070):**
```bash
python shelf_graft_nanbeige/serve_cpp.py \
  --gguf_path /path/to/model.gguf \
  --shelf_bank checkpoints_nanbeige/shelf_bank.pt \
  --reasoning_bank checkpoints_nanbeige/reasoning_bank.pt \
  --served_model_name "Nanbeige/Nanbeige4.3-3B" \
  --max_active_tokens 32768 --max_shelves 65536 \
  --host 127.0.0.1 --port 8000
```

**Option B — Pure PyTorch HF Server (`serve.py`):**
All required checkpoints are passed explicitly as CLI arguments:
```bash
python shelf_graft_nanbeige/serve.py \
  --base_model "Nanbeige/Nanbeige4.3-3B" \
  --adapters checkpoints_nanbeige/best_adapters.pt \
  --shelf_bank checkpoints_nanbeige/shelf_bank.pt \
  --reasoning_bank checkpoints_nanbeige/reasoning_bank.pt \
  --host 127.0.0.1 --port 8000
```
Endpoints:
- `GET /health` — Model & memory bank telemetry.
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (supports `session_id`, `consolidate`, `use_shelf_bank`, `use_reasoning_bank`).
- `POST /v1/completions` — Raw prompt completions.
- `POST /v1/memory/ingest` — Ingest text into `ExternalShelfBank`.
- `POST /v1/memory/verify` — Record `+1` strategy or `-1` pitfall into `ReasoningBank`.
- `POST /v1/memory/save` — Persist updated memory banks to disk.

### 6. Verification Suites
- **Backbone preservation + continuous learning check:**
  ```bash
  python shelf_graft_nanbeige/eval_graft.py --base_model "Nanbeige/Nanbeige4.3-3B" --adapters checkpoints_nanbeige/best_adapters.pt --bank checkpoints_nanbeige/shelf_bank.pt
  ```
- **4-Million-Token Virtual Context + Phase 1/2 Reasoning benchmark:**
  ```bash
  python shelf_graft_nanbeige/test_4m_and_reasoning.py --base_model "Nanbeige/Nanbeige4.3-3B" --adapters checkpoints_nanbeige/best_adapters.pt --target_shelves 64000
  ```

---

## Verified Benchmark Snapshot (RTX 4070 12 GB)

All numbers below are from controlled, multi-seed runs (`shelf_graft_nanbeige/benchmark_suite.py`, saved in `results/peer_review_benchmarks.json`).

### 1. 4.096M-Token Virtual Context Haystack (3 seeds × 3 depths = 9 needles, 64,000 shelves)

| Method | 4M Rank-1 Retrieval | Target Loss (nats, mean ± std) | Verbatim EM (%) | Search Latency | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen 3B Backbone (`No Bank`) | — | `3.2301 ± 0.2995` | `0.0%` | — | `4,323.2 MB` |
| Prompt-Stuffing RAG (Top-4 chunks) | `100.0%` | `0.0017 ± 0.0022` | `88.9%` | `0.75 ± 0.09 ms` | — |
| Shelf Graft (`Latent + CopyHead`) | `100.0%` | `0.3021 ± 0.1137` | `22.2%` | `0.75 ± 0.09 ms` | `4,458.0 MB` |
| **Shelf Graft (`Hybrid Rare-Token Recall`)** | **`100.0%`** | **`0.3289 ± 0.7196`** | **`88.9%`** | **`0.75 ± 0.09 ms`** | **`4,458.0 MB`** |

### 2. Memory Module Ablations (10 trials each, `Nanbeige4.3-3B` 4-bit)

- **Phase 2 `ReasoningBank` (`+1` Strategy / `-1` Pitfall):**
  - `OFF`: `0.2527 ± 0.0286` nats
  - `+1 Strategy Only`: `0.0446 ± 0.0793` nats (`5.7×` reduction)
  - **`+1 Strategy & -1 Pitfall`**: **`0.0250 ± 0.0730`** nats (`10.1×` reduction vs. OFF)
- **Phase 1 Working Memory (`ThoughtStateCarryover` vs. `SymbolicWorkingMemory`):**
  - `Carryover OFF`: `1.2534 ± 0.0530` nats
  - `Latent Carryover ON (64-dim)`: `1.2608 ± 0.0555` nats *(continuous 64-dim slots blur exact multi-digit values)*
  - **`SymbolicWorkingMemory ON`**: **`0.8768 ± 0.1888`** nats (`30.0%` loss reduction via explicit pinned key-value bindings)

### 3. Cross-Architecture Generalization (`Qwen/Qwen2.5-0.5B`, `qwen2`)

- Grafted onto layers `[8, 16]` (`28.64M` trainable params): target needle loss dropped **`1.4677 → 0.0003`** in 15 optimization steps.

### Honest Scope & Current Limitations

- **Pure Latent Copy vs. Hybrid Context Recall:** Purely latent/logit copying (`CopyPointerHead` alone: `22.2%` EM) still trails direct KV-window injection, whereas **Hybrid Rare-Token + Contiguous-Pair Recall** matches Prompt-Stuffing RAG (**`88.9%` EM**) across 4.096M tokens while keeping the active KV window bounded.
- **Symbolic vs. Latent Working Memory:** Continuous `64`-dim `ThoughtStateCarryover` slots are best suited for high-level discourse state, while exact multi-digit values and variable bindings are handled by `SymbolicWorkingMemory` (`1.2534 → 0.8768` nats).

---

## Files

| File | Purpose |
| :--- | :--- |
| `graft_model.py` | `ShelfGraftedCausalLM`, `GraftedLayerAdapter`, `CopyPointerHead`, `ThoughtStateCarryover` |
| `symbolic_memory.py` | `SymbolicWorkingMemory` (explicit per-session key-value / constraint slots) |
| `reasoning_bank.py` | `ReasoningBank` (`+1`/`-1` Host RAM store) & `ReasoningBankRetriever` (positive + inhibitory cross-attention) |
| `train_graft.py` | Adapter trainer supporting single-file & multi-Parquet streaming + `--tune_reasoning_only` |
| `train_curriculum.py` | Fast multi-task curriculum tuning (`CopyPointerHead`, `ThoughtStateCarryover`, `ReasoningBankRetriever`) |
| `chat_continuous.py` | Interactive continuous-learning CLI with `/ingest`, `/verify`, `/reset_thought`, `/save` |
| `serve.py` | PyTorch HuggingFace OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/memory/*`) |
| `serve_cpp.py` | High-speed `llama.cpp` C++/CUDA GGUF server with live hidden-state graft (`36+ tok/s`) |
| `loop_breaker.py` | Online periodic-cycle & n-gram repetition breaker (`LoopBreaker`) for decode-time loop recovery |
| `eval_graft.py` | Backbone preservation, ephemeral shelf, and surprisal-write verification |
| `eval_reasoning.py` | Phase 1 (working memory) & Phase 2 (`ReasoningBank`) verification |
| `test_4m_and_reasoning.py` | Full 4.096M-token haystack + Phase 1/2 end-to-end benchmark |
| `benchmark_suite.py` | Multi-seed peer-review benchmark & ablation suite (No-Bank vs. RAG vs. Shelf Graft + Qwen2 check) |
| `requirements.txt` | Python dependencies for `shelf_graft_nanbeige` |

---

## Where We Can Go From Here

1. **Minimal Active Context ("Just-What-You-Need" Working Window)**
   - Cap the frozen backbone's live KV cache to a tiny sliding window (e.g., `256–512` tokens) and automatically **evict older context chunks into `ExternalShelfBank`** as a rolling shelf stream. The GPU only ever attends over the immediate active tokens + the top-$k$ retrieved shelves that the current thought actually needs—cutting inference latency and VRAM to near-constant $O(1)$ regardless of session length.
2. **Verbatim Copy / Pointer-Generator Gate**
   - Add a lightweight copy-attention bias from retrieved shelf tokens directly onto the output vocabulary logits (trained with a small QA/copy objective) so exact numbers, identifiers, and API keys in a 4M-token shelf bank are reproduced verbatim rather than paraphrased by backbone priors.
3. **Automated Verifier-in-the-Loop Continuous Learning**
   - Connect `ReasoningBank` (`/verify pass|fail`) to automated execution feedback—unit tests, Python sandboxes, type checkers, or symbolic math verifiers—so the model autonomously promotes successful reasoning traces (`+1`) and quarantines failing patterns (`-1`) without human labeling.
4. **NVMe MMap & Hierarchical ANN Indexing (100M+ Tokens)**
   - Swap the flat cosine scan above ~1.5M shelves for a two-level IVF/PQ or HNSW index backed by `ExternalShelfBank`'s `mmap` mode on NVMe SSD, scaling persistent memory from 4M tokens in Host RAM to 100M+ tokens.
5. **Hot-Swappable Domain Memory Packs**
   - Because the 3B/7B backbone and grafted adapters remain invariant, users can mount, share, or hot-swap standalone `shelf_bank.pt` + `reasoning_bank.pt` packs (e.g., a specific codebase, legal corpus, or personal knowledge base) at runtime with zero retraining.
