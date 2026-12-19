# LMServer — Shelf-Grafted External Memory & KV-Paged Inference Server

**LMServer** is an OpenAI-compatible local LLM inference server that equips frozen GGUF and HuggingFace models with **multi-million-token external memory**, **native C++ KV-cache shelf paging**, **dual-polarity procedural memory**, and **zero-backprop continuous learning**.

Instead of paying quadratic $O(T^2)$ KV-cache VRAM costs on long contexts, LMServer caps the active GPU attention window ($W_{\text{active}}$, e.g. `32K`–`131K` tokens) and spills overflow context into an external Host RAM / NVMe-backed **Shelf Bank** and **KV-Cache Backing Store**, recalling relevant chunks on demand at native C++/CUDA decode speed.

---

## How Memory Grafting Works

```
Incoming Prompt (up to 4M–8M+ virtual tokens)
  │
  ├──▶ [Active KV Window (W_active in GPU VRAM)]
  │       ▲
  │       │  Native C++ KV-Shelf Paging & Quest/InfLLM Block Routing
  │       ▼
  ├──▶ [ExternalShelfBank] ── 64-token chunks in Host RAM (int8 keys + int32 tokens)
  │                           + Bounded KV-Cache Shelf Store (Host RAM LRU + NVMe mmap)
  │
  ├──▶ [ReasoningBank] ────── Dual-polarity procedural memory:
  │                             +1 Verified Strategies / -1 Pitfalls & Corrections
  │
  ├──▶ [SymbolicWorkingMemory] Exact key=value slot store (numbers, IDs, variables)
  │
  ├──▶ [SelfModifyingWeights]  Online fast-weight deltas without full-model backprop
  │
  └──▶ [LoopBreaker] ───────── Decode-time cycle & n-gram repetition guard
```

1. **ExternalShelfBank (`external_shelf_store.py`)**: Partitions overflow context and ingested documents into 64-token chunks indexed by scale-invariant lexical + hidden-state landmark keys (`int8` quantized keys, `int32` token IDs). Supports hybrid dense + rare-token recall and contiguous-pair retrieval so facts straddling chunk boundaries stay intact.
2. **Native C++ KV-Shelf Paging (`kv_shelf_bindings.py` + `llama-cpp-ext-memory`)**: Exports evicted KV cache blocks from `llama.cpp` into a bounded Host-RAM LRU cache with optional NVMe disk-mmap spillover (`--kv_backing_dir`), and pulls/restores relevant KV shelves back into the active window or routes per-layer attention via Quest/InfLLM block keys (`--kv_block_routing`).
3. **ReasoningBank (`reasoning_bank.py`)**: Stores abstract task-state keys paired with `+1` verified strategies and `-1` pitfall/correction traces, updated online via `/v1/memory/verify`.
4. **Zero-Backprop Surprisal Consolidation**: High-surprisal turns (`--auto_consolidate`) are automatically written into `ExternalShelfBank` without backpropagation.

---

## 1. Prerequisites & Building `llama-cpp-ext-memory`

`serve_cpp.py` relies on custom C-ABI KV-shelf paging, hidden-state extraction, and block-routing APIs (`llama_kv_shelf_*`, `llama_kv_block_routing_*`) that are **not** in upstream `llama.cpp`. You must build the custom fork first:

👉 **C++ Engine Repo:** [jackangel/llama-cpp-ext-memory](https://github.com/jackangel/llama-cpp-ext-memory)

### Build Instructions

```bash
git clone https://github.com/jackangel/llama-cpp-ext-memory.git
cd llama-cpp-ext-memory

# Example: Windows / Linux with CUDA
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=ON
cmake --build build --config Release -j
```

### Install the Built Shared Libraries

Copy the compiled shared libraries (`llama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-cuda.dll` on Windows; or `libllama.so` / `libggml*.so` on Linux) into the `bin/` directory of the server variant you are running:

- For **Nanbeige / general GGUF** (`shelf_graft_nanbeige/`): place them in `shelf_graft_nanbeige/bin/`
- For **MiniCPM5 MoE** (`shelf_graft_minicpm5/`): place them in `shelf_graft_minicpm5/bin/`

Alternatively, set `LLAMA_CPP_LIB_PATH=/path/to/built/bin` (or `LLAMA_CPP_LIB=/path/to/llama.dll`) in your environment.

### Python Dependencies

```bash
pip install -r shelf_graft_nanbeige/requirements.txt
pip install llama-cpp-python
```

---

## 2. Pretrained Memory Graft Checkpoints (Hugging Face)

Pretrained adapter and memory bank `.pt` files are published on Hugging Face:

| Model | Hugging Face Repo | Target Directory |
| :--- | :--- | :--- |
| **Nanbeige4.3-3B** | [jackangel/NanbeigeMemoryGraft](https://huggingface.co/jackangel/NanbeigeMemoryGraft) | `checkpoints_nanbeige/` |
| **MiniCPM5-15B-A2.5B** | [jackangel/MiniCPM5MemoryGraft](https://huggingface.co/jackangel/MiniCPM5MemoryGraft) | `checkpoints_minicpm5/` |
| **Qwen4-35B-A3B** | [jackangel/Qwen4_35B_MemoryGraft](https://huggingface.co/jackangel/Qwen4_35B_MemoryGraft) | `checkpoints_qwen4/` |

Download them with `huggingface-cli` (or `hf download`):

```bash
# Nanbeige4.3-3B checkpoints
huggingface-cli download jackangel/NanbeigeMemoryGraft --local-dir checkpoints_nanbeige

# MiniCPM5-15B-A2.5B checkpoints
huggingface-cli download jackangel/MiniCPM5MemoryGraft --local-dir checkpoints_minicpm5

# Qwen4-35B-A3B checkpoints
huggingface-cli download jackangel/Qwen4_35B_MemoryGraft --local-dir checkpoints_qwen4
```

You will also need the corresponding base GGUF model file (e.g., `Nanbeige4.3-3B-Q6_K.gguf`, `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`, or `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf`) placed in `models/` or referenced via `GGUF_PATH`.

---

## 3. Quick Start

### Option A: MiniCPM5-15B-A2.5B (KV-Paged C++ Server)

Using the Windows launcher (override `GGUF_PATH` / `PYTHON_EXE` if needed):
```bat
set GGUF_PATH=C:\path\to\MiniCPM5-15B-A2.5B-Q4_K_M.gguf
launch_minicpm5_server.bat
```

Or directly with Python:
```bash
python -u shelf_graft_minicpm5/serve_cpp.py \
  --gguf_path models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --shelf_bank checkpoints_minicpm5/shelf_bank.pt \
  --reasoning_bank checkpoints_minicpm5/reasoning_bank.pt \
  --adapters checkpoints_minicpm5/best_adapters.pt \
  --self_weights checkpoints_minicpm5/self_modified_weights.pt \
  --served_model_name "openbmb/MiniCPM5-15B-A2.5B" \
  --max_active_tokens 32768 \
  --max_shelves 131072 \
  --max_kv_ram_mb 16384 \
  --kv_paging_mode kv \
  --kv_recall_band 4096 \
  --kv_backing_dir checkpoints_minicpm5/kv_cache_backing \
  --kv_block_routing \
  --kv_block_top_k 64 \
  --shelf_key_quant int8 \
  --shelf_token_dtype int32 \
  --auto_consolidate \
  --host 127.0.0.1 --port 8000
```

### Option B: Nanbeige4.3-3B (KV-Paged C++ Server)

```bat
set GGUF_PATH=C:\path\to\Nanbeige4.3-3B-Q6_K.gguf
launch_nanbeige_server.bat
```

Or directly with Python:
```bash
python -u shelf_graft_nanbeige/serve_cpp.py \
  --gguf_path models/Nanbeige4.3-3B-Q6_K.gguf \
  --shelf_bank checkpoints_nanbeige/shelf_bank.pt \
  --reasoning_bank checkpoints_nanbeige/reasoning_bank.pt \
  --self_weights checkpoints_nanbeige/self_modified_weights.pt \
  --served_model_name "Nanbeige/Nanbeige4.3-3B" \
  --max_active_tokens 32768 \
  --max_shelves 131072 \
  --max_kv_ram_mb 16384 \
  --kv_paging_mode kv \
  --kv_recall_band 4096 \
  --kv_backing_dir checkpoints_nanbeige/kv_cache_backing \
  --kv_block_routing \
  --kv_block_top_k 64 \
  --shelf_key_quant int8 \
  --shelf_token_dtype int32 \
  --auto_consolidate \
  --host 127.0.0.1 --port 8000
```

*(See [shelf_graft_nanbeige/README.md](shelf_graft_nanbeige/README.md) for PyTorch HF training, `train_graft.py`, `chat_continuous.py`, and benchmark details.)*

### Option C: Qwen4-35B-A3B (KV-Paged C++ Server)

Using the Windows launcher (use `launch_qwen4_server_no_thinking.bat` for `--thinking_level off`):
```bat
set GGUF_PATH=C:\path\to\Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf
launch_qwen4_server.bat
```

Or directly with Python:
```bash
python -u shelf_graft_minicpm5/serve_cpp.py \
  --gguf_path models/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf \
  --shelf_bank checkpoints_qwen4/shelf_bank.pt \
  --reasoning_bank checkpoints_qwen4/reasoning_bank.pt \
  --adapters checkpoints_qwen4/best_adapters.pt \
  --self_weights checkpoints_qwen4/self_modified_weights.pt \
  --served_model_name "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO" \
  --chat_format auto \
  --max_active_tokens 131072 \
  --kv_type q8_0 \
  --tensor_split 0.62,0.38 \
  --device cpu \
  --max_shelves 131072 \
  --max_kv_ram_mb 16384 \
  --kv_paging_mode kv \
  --kv_recall_band 4096 \
  --kv_backing_dir checkpoints_qwen4/kv_cache_backing \
  --kv_block_routing \
  --kv_block_top_k 64 \
  --shelf_key_quant int8 \
  --shelf_token_dtype int32 \
  --auto_consolidate \
  --thinking_level high \
  --host 127.0.0.1 --port 8000
```

---

## 4. HTTP API Endpoints

- `GET /health` — Server status, active window size, virtual context capacity, and memory bank counts.
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (streaming & non-streaming, tool calls, `session_id`, `consolidate`, `use_shelf_bank`, `use_reasoning_bank`, `include_global`).
- `POST /v1/completions` — OpenAI-compatible raw text completions.
- `POST /v1/memory/ingest` — Ingest documents or text directly into `ExternalShelfBank`.
- `POST /v1/memory/query` — Query `ExternalShelfBank` for matching shelves (`query`, optional `session_id`, `top_k`, `include_global`).
- `POST /v1/memory/verify` — Record a `+1` verified strategy or `-1` pitfall/correction into `ReasoningBank`.
- `POST /v1/memory/save` — Persist `ExternalShelfBank`, `ReasoningBank`, and `SelfModifyingWeights` to disk.

---

## 5. Repository Structure

```
.
├── external_shelf_store.py              # Host-RAM / mmap ExternalShelfBank + Bounded KV Shelf Store
├── hierarchical_memory.py               # Multi-horizon unitary holographic & cross-attentive memory
├── launch_nanbeige_server.bat           # Windows launcher for Nanbeige4.3-3B
├── launch_minicpm5_server.bat           # Windows launcher for MiniCPM5-15B-A2.5B
├── launch_qwen4_server.bat              # Windows launcher for Qwen4-35B-A3B (thinking high)
├── launch_qwen4_server_no_thinking.bat  # Windows launcher for Qwen4-35B-A3B (thinking off)
├── shelf_graft_nanbeige/          # Nanbeige / general HF + GGUF Shelf Graft server, trainer & benchmarks
│   ├── serve_cpp.py               # High-speed C++/CUDA GGUF server
│   ├── serve.py                   # Pure PyTorch HuggingFace server
│   ├── graft_model.py             # Forward-hook adapter grafting for HF models
│   ├── kv_shelf_bindings.py       # ctypes bindings to llama-cpp-ext-memory
│   ├── reasoning_bank.py          # +1 / -1 procedural memory bank
│   ├── symbolic_memory.py         # Per-session key=value working memory
│   ├── self_modifying_weights.py  # Online fast-weight updates
│   ├── loop_breaker.py            # Decode-time cycle & n-gram repetition guard
│   ├── train_graft.py             # Adapter training script
│   └── README.md                  # Detailed method & training documentation
└── shelf_graft_minicpm5/          # MiniCPM5-15B-A2.5B MoE-specialized server & tests
    ├── serve_cpp.py
    ├── kv_shelf_bindings.py
    ├── train_gguf_graft.py
    └── test_*.py                  # Unit & contract tests
```

---

## 6. Running Unit Tests

```bash
python -m unittest discover -s shelf_graft_minicpm5 -p "test_*.py"
```
