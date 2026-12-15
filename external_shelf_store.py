"""
external_shelf_store.py - External Persistent Memory Shelf Store (Host RAM / Disk mmap)
========================================================================================
Architecture:
  - External non-parametric chunk/shelf bank storing millions of factual chunks.
  - Stored in Host RAM (pin_memory) or memory-mapped on NVMe SSD, bypassing GPU VRAM.
  - Each chunk/shelf has:
      1. Landmark Key Vector (dimension d_key, e.g. 64 or 128) for fast coarse search.
      2. Token IDs or compressed hidden states (e.g. chunk_size = 64 tokens) for fine reading.
  - Asynchronous / Zero-Copy GPU Dispatch:
      - GPU generates query landmark.
      - Coarse search computes cosine similarity against host/RAM keys (or partitioned GPU cache).
      - Top-k candidate shelves are fetched into GPU tensors on-the-fly via PCIe.
"""

import math
import os
import time
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExternalShelfBank:
    """
    Non-parametric persistent shelf storage backed by Host RAM or memory-mapped disk.
    
    Layout:
      - keys: torch.Tensor [N_shelves, d_key] in host RAM (float32 or float16)
      - tokens: torch.Tensor [N_shelves, chunk_size] in host RAM (int32 or int16)
      - Optionally caches the most active keys on GPU for sub-millisecond retrieval.
    """
    def __init__(
        self,
        d_key: int = 64,
        chunk_size: int = 64,
        max_shelves: int = 100_000,
        backing_path: Optional[str] = None,
        pin_memory: bool = True,
        device: str = "cpu",
        vocab_size: int = 32000,
        key_quant: str = "none",
        token_dtype: str = "int32",
    ):
        if key_quant not in ("none", "float16", "int8"):
            raise ValueError(f"Unsupported key_quant='{key_quant}'. Expected 'none', 'float16', or 'int8'.")
        if token_dtype not in ("int32", "int64"):
            raise ValueError(f"Unsupported token_dtype='{token_dtype}'. Expected 'int32' or 'int64'.")

        self.d_key = d_key
        self.chunk_size = chunk_size
        self.max_shelves = max_shelves
        self.backing_path = backing_path
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.vocab_size = vocab_size
        self.key_quant = key_quant
        self.token_dtype = token_dtype
        self._tok_torch_dtype = torch.int32 if token_dtype == "int32" else torch.long
        self.num_shelves = 0
        self.write_ptr = 0

        # Storage buffers in host RAM
        if backing_path and os.path.exists(backing_path + "_keys.npy"):
            self.keys = np.load(backing_path + "_keys.npy", mmap_mode="r+")
            self.tokens = np.load(backing_path + "_tokens.npy", mmap_mode="r+")
            self.key_scales = (
                np.load(backing_path + "_scales.npy", mmap_mode="r+")
                if os.path.exists(backing_path + "_scales.npy")
                else None
            )
            self.num_shelves = self.keys.shape[0]
            self.is_mmap = True
        else:
            if key_quant == "int8":
                self.keys = torch.zeros((max_shelves, d_key), dtype=torch.int8)
                self.key_scales = torch.ones((max_shelves, 1), dtype=torch.float16)
            elif key_quant == "float16":
                self.keys = torch.zeros((max_shelves, d_key), dtype=torch.float16)
                self.key_scales = None
            else:
                self.keys = torch.zeros((max_shelves, d_key), dtype=torch.float32)
                self.key_scales = None

            self.tokens = torch.zeros((max_shelves, chunk_size), dtype=self._tok_torch_dtype)
            if self.pin_memory:
                self.keys = self.keys.pin_memory()
                self.tokens = self.tokens.pin_memory()
                if self.key_scales is not None:
                    self.key_scales = self.key_scales.pin_memory()
            self.is_mmap = False

        self._gpu_keys: Optional[torch.Tensor] = None
        self._gpu_key_scales: Optional[torch.Tensor] = None
        self._gpu_keys_valid_count: int = 0
        self._gpu_tokens: Optional[torch.Tensor] = None
        self._gpu_tokens_valid_count: int = 0
        self._temp_base_num: Optional[int] = None

    def _quantize_keys(self, norm_keys: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.key_quant == "int8":
            scales = norm_keys.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8) / 127.0
            q_keys = torch.round(norm_keys / scales).clamp(-127, 127).to(torch.int8)
            return q_keys, scales.to(torch.float16)
        if self.key_quant == "float16":
            return norm_keys.to(torch.float16), None
        return norm_keys.to(torch.float32), None

    def memory_footprint_bytes(self) -> Dict[str, int]:
        def _nbytes(t):
            if t is None:
                return 0
            if isinstance(t, np.ndarray):
                return int(t.nbytes)
            return int(t.numel() * t.element_size())

        host_keys = _nbytes(self.keys)
        host_scales = _nbytes(self.key_scales)
        host_tokens = _nbytes(self.tokens)
        gpu_total = _nbytes(self._gpu_keys) + _nbytes(self._gpu_key_scales) + _nbytes(self._gpu_tokens)
        return {
            "host_keys_bytes": host_keys,
            "host_scales_bytes": host_scales,
            "host_tokens_bytes": host_tokens,
            "host_total_bytes": host_keys + host_scales + host_tokens,
            "gpu_total_bytes": gpu_total,
        }

    def add_shelves(
        self,
        new_keys: torch.Tensor,
        new_tokens: torch.Tensor,
        overwrite_oldest: bool = True,
    ) -> int:
        """
        Appends new shelves into the persistent external store.
        Args:
            new_keys: [K, d_key] key vectors
            new_tokens: [K, chunk_size] raw token IDs
            overwrite_oldest: whether to wrap around circularly if max_shelves is reached
        Returns:
            start_index: beginning index of newly inserted shelves
        """
        num_new = new_keys.shape[0]
        if num_new == 0:
            return self.write_ptr

        if not overwrite_oldest and self.num_shelves + num_new > self.max_shelves:
            raise ValueError(f"ExternalShelfBank capacity exceeded: {self.num_shelves + num_new} > {self.max_shelves}")

        # Normalize keys onto unit hypersphere for fast dot-product search
        norm_keys = F.normalize(new_keys.detach().cpu().to(torch.float32), p=2, dim=-1)
        q_keys, q_scales = self._quantize_keys(norm_keys)
        tokens_cpu = new_tokens.detach().cpu().to(self._tok_torch_dtype)

        start_idx = self.write_ptr
        # Contiguous slices for fast copy
        len1 = min(num_new, self.max_shelves - self.write_ptr)
        len2 = num_new - len1

        # First slice
        if self.is_mmap:
            self.keys[self.write_ptr : self.write_ptr + len1] = q_keys[:len1].numpy()
            self.tokens[self.write_ptr : self.write_ptr + len1] = tokens_cpu[:len1].numpy()
            if q_scales is not None and self.key_scales is not None:
                self.key_scales[self.write_ptr : self.write_ptr + len1] = q_scales[:len1].numpy()
        else:
            self.keys[self.write_ptr : self.write_ptr + len1].copy_(q_keys[:len1])
            self.tokens[self.write_ptr : self.write_ptr + len1].copy_(tokens_cpu[:len1])
            if q_scales is not None and self.key_scales is not None:
                self.key_scales[self.write_ptr : self.write_ptr + len1].copy_(q_scales[:len1])

        # Second slice (if wrapping around)
        if len2 > 0:
            if self.is_mmap:
                self.keys[:len2] = q_keys[len1:].numpy()
                self.tokens[:len2] = tokens_cpu[len1:].numpy()
                if q_scales is not None and self.key_scales is not None:
                    self.key_scales[:len2] = q_scales[len1:].numpy()
            else:
                self.keys[:len2].copy_(q_keys[len1:])
                self.tokens[:len2].copy_(tokens_cpu[len1:])
                if q_scales is not None and self.key_scales is not None:
                    self.key_scales[:len2].copy_(q_scales[len1:])

        self.write_ptr = (self.write_ptr + num_new) % self.max_shelves
        self.num_shelves = min(self.max_shelves, self.num_shelves + num_new)
        if self.num_shelves == self.max_shelves and self.write_ptr < num_new:
            # Wrap-around occurred; invalidate GPU caches so overwritten slice syncs
            if self._gpu_keys is not None:
                self._gpu_keys_valid_count = 0
            if self._gpu_tokens is not None:
                self._gpu_tokens_valid_count = 0
        return start_idx

    def ingest_tokens(
        self,
        tokens: Union[torch.Tensor, List[int]],
        batch_size: int = 1024,
        overwrite_oldest: bool = False,
    ) -> int:
        """
        Chunks a 1D token sequence of arbitrary length (e.g. 1M tokens) into
        chunk_size shelves, computes landmark keys, and appends them to the bank.
        Returns the number of shelves added.
        """
        if not isinstance(tokens, torch.Tensor):
            tok_t = torch.tensor(tokens, dtype=torch.long)
        else:
            tok_t = tokens.detach().cpu().to(torch.long).reshape(-1)

        total_len = int(tok_t.numel())
        if total_len == 0:
            return 0

        C = self.chunk_size
        rem = total_len % C
        if rem != 0:
            tok_t = F.pad(tok_t, (0, C - rem), value=0)
        chunks = tok_t.view(-1, C)  # [N_chunks, C]
        n_chunks = chunks.shape[0]

        for start in range(0, n_chunks, batch_size):
            end = min(start + batch_size, n_chunks)
            c_batch = chunks[start:end]
            keys = compute_chunk_landmarks(
                c_batch, vocab_size=self.vocab_size, d_key=self.d_key, device=torch.device("cpu")
            )
            self.add_shelves(keys, c_batch, overwrite_oldest=overwrite_oldest)
        return n_chunks

    @contextmanager
    def temporary_shelves(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        batch_size: int = 1024,
    ):
        """
        Context manager for temporary (ephemeral) inference-time corpus ingestion.
        Appends shelves for the duration of the `with` block and restores the bank
        to its exact prior state on exit without touching disk.
        """
        saved_num = self.num_shelves
        saved_ptr = self.write_ptr
        saved_temp_base = self._temp_base_num
        if self._temp_base_num is None:
            self._temp_base_num = saved_num
        try:
            if tokens is not None:
                self.ingest_tokens(tokens, batch_size=batch_size, overwrite_oldest=False)
            yield self
        finally:
            self.num_shelves = saved_num
            self.write_ptr = saved_ptr
            self._temp_base_num = saved_temp_base
            self._gpu_keys_valid_count = min(self._gpu_keys_valid_count, saved_num)
            self._gpu_tokens_valid_count = min(self._gpu_tokens_valid_count, saved_num)

    def save(self, file_path: str):
        """Saves current memory bank state to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        keys_to_save = self.keys[:self.num_shelves]
        tokens_to_save = self.tokens[:self.num_shelves]
        scales_to_save = self.key_scales[:self.num_shelves] if self.key_scales is not None else None
        if self.is_mmap:
            keys_to_save = torch.from_numpy(keys_to_save)
            tokens_to_save = torch.from_numpy(tokens_to_save)
            if scales_to_save is not None:
                scales_to_save = torch.from_numpy(scales_to_save)
        payload = {
            "num_shelves": self.num_shelves,
            "write_ptr": self.write_ptr,
            "d_key": self.d_key,
            "chunk_size": self.chunk_size,
            "max_shelves": self.max_shelves,
            "key_quant": self.key_quant,
            "token_dtype": self.token_dtype,
            "keys": keys_to_save.clone(),
            "tokens": tokens_to_save.clone(),
        }
        if scales_to_save is not None:
            payload["key_scales"] = scales_to_save.clone()
        torch.save(payload, file_path)

    def load(self, file_path: str):
        """Loads memory bank state from disk (auto-converting legacy float32/int64 checkpoints)."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"ExternalShelfBank checkpoint '{file_path}' not found.")
        data = torch.load(file_path, map_location="cpu", weights_only=False)
        num = min(data["num_shelves"], self.max_shelves)
        self.num_shelves = num
        self.write_ptr = data.get("write_ptr", num % self.max_shelves)

        loaded_keys = data["keys"][:num]
        loaded_scales = data.get("key_scales")
        if loaded_scales is not None:
            loaded_scales = loaded_scales[:num]
        loaded_quant = data.get("key_quant", "none")

        if loaded_quant != self.key_quant:
            # Dequantize to float32 first if needed, then convert to target key_quant
            if loaded_quant == "int8" and loaded_scales is not None:
                fk = loaded_keys.to(torch.float32) * loaded_scales.to(torch.float32)
            else:
                fk = loaded_keys.to(torch.float32)
            fk = F.normalize(fk, p=2, dim=-1)
            target_keys, target_scales = self._quantize_keys(fk)
        else:
            target_keys = loaded_keys
            target_scales = loaded_scales

        target_tokens = data["tokens"][:num].to(self._tok_torch_dtype)
        if self.is_mmap:
            self.keys[:num] = target_keys.numpy()
            self.tokens[:num] = target_tokens.numpy()
            if target_scales is not None and self.key_scales is not None:
                self.key_scales[:num] = target_scales.numpy()
        else:
            self.keys[:num].copy_(target_keys)
            self.tokens[:num].copy_(target_tokens)
            if target_scales is not None and self.key_scales is not None:
                self.key_scales[:num].copy_(target_scales)
        self._gpu_keys_valid_count = 0
        self._gpu_tokens_valid_count = 0
        print(
            f"[*] Loaded ExternalShelfBank with {self.num_shelves:,} active shelves "
            f"(key_quant={self.key_quant}, token_dtype={self.token_dtype}) from '{file_path}'.",
            flush=True,
        )

    def _sync_gpu_keys(self, device: torch.device, dtype: torch.dtype):
        """
        Incrementally synchronizes host keys to GPU memory with a preallocated capacity buffer.
        Eliminates per-step VRAM reallocations and minimizes PCIe transfer overhead.
        """
        N = self.num_shelves
        if N == 0:
            return

        target_dtype = torch.int8 if self.key_quant == "int8" else dtype
        needed_capacity = min(self.max_shelves, max(32768, int(N * 1.5)))
        if (
            self._gpu_keys is None
            or self._gpu_keys.device != device
            or self._gpu_keys.dtype != target_dtype
            or self._gpu_keys.shape[0] < N
        ):
            self._gpu_keys = torch.empty((needed_capacity, self.d_key), device=device, dtype=target_dtype)
            raw_k = torch.from_numpy(self.keys[:N]) if self.is_mmap else self.keys[:N]
            self._gpu_keys[:N].copy_(raw_k.to(device=device, dtype=target_dtype, non_blocking=True))
            if self.key_quant == "int8" and self.key_scales is not None:
                self._gpu_key_scales = torch.empty((needed_capacity, 1), device=device, dtype=torch.float16)
                raw_s = torch.from_numpy(self.key_scales[:N]) if self.is_mmap else self.key_scales[:N]
                self._gpu_key_scales[:N].copy_(raw_s.to(device=device, dtype=torch.float16, non_blocking=True))
            self._gpu_keys_valid_count = N
        elif self._gpu_keys_valid_count < N:
            start = self._gpu_keys_valid_count
            new_slice = torch.from_numpy(self.keys[start:N]) if self.is_mmap else self.keys[start:N]
            self._gpu_keys[start:N].copy_(new_slice.to(device=device, dtype=target_dtype, non_blocking=True))
            if self.key_quant == "int8" and self.key_scales is not None and self._gpu_key_scales is not None:
                new_s = torch.from_numpy(self.key_scales[start:N]) if self.is_mmap else self.key_scales[start:N]
                self._gpu_key_scales[start:N].copy_(new_s.to(device=device, dtype=torch.float16, non_blocking=True))
            self._gpu_keys_valid_count = N

    def _sync_gpu_tokens(self, device: torch.device):
        """
        Incrementally mirrors shelf tokens to GPU as int32 (<=1M shelves -> <=256MB VRAM)
        so top-k gather stays 100% on GPU with zero CPU round-trip stalls.
        """
        N = self.num_shelves
        if N == 0:
            return

        needed_capacity = min(self.max_shelves, max(32768, int(N * 1.5)))
        if (
            self._gpu_tokens is None
            or self._gpu_tokens.device != device
            or self._gpu_tokens.shape[0] < N
        ):
            self._gpu_tokens = torch.empty((needed_capacity, self.chunk_size), device=device, dtype=torch.int32)
            raw_t = torch.from_numpy(self.tokens[:N]) if self.is_mmap else self.tokens[:N]
            self._gpu_tokens[:N].copy_(raw_t.to(device=device, dtype=torch.int32, non_blocking=True))
            self._gpu_tokens_valid_count = N
        elif self._gpu_tokens_valid_count < N:
            start = self._gpu_tokens_valid_count
            new_slice = torch.from_numpy(self.tokens[start:N]) if self.is_mmap else self.tokens[start:N]
            self._gpu_tokens[start:N].copy_(new_slice.to(device=device, dtype=torch.int32, non_blocking=True))
            self._gpu_tokens_valid_count = N

    def _select_topk_with_reserved(
        self, sim: torch.Tensor, top_k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        When temporary/spilled shelves exist [temp_base, total), reserves up to
        max(1, top_k - 1) slots for them and 1 slot for persistent shelves [0, temp_base),
        returning true unbiased similarity scores.
        """
        total = sim.shape[-1]
        actual_k = min(top_k, total)
        temp_base = self._temp_base_num
        if temp_base is None or temp_base <= 0 or temp_base >= total or actual_k <= 1:
            return sim.topk(actual_k, dim=-1)

        n_temp = total - temp_base
        k_temp = min(n_temp, max(1, actual_k - 1))
        k_base = min(temp_base, actual_k - k_temp)

        s_temp, idx_temp = sim[:, temp_base:].topk(k_temp, dim=-1)
        idx_temp = idx_temp + temp_base
        if k_base > 0:
            s_base, idx_base = sim[:, :temp_base].topk(k_base, dim=-1)
            return torch.cat([s_temp, s_base], dim=-1), torch.cat([idx_temp, idx_base], dim=-1)
        return s_temp, idx_temp

    def search(
        self,
        query: torch.Tensor,
        top_k: int = 4,
        gpu_chunk_transfer: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Searches external memory for the most relevant knowledge shelves.
        Args:
            query: [B, T_or_heads, d_key] query vectors on target device (e.g. GPU)
            top_k: number of candidate shelves to retrieve
            gpu_chunk_transfer: whether to transfer retrieved token shelves directly to query.device
        Returns:
            scores: [B, T_or_heads, top_k] cosine similarity scores
            shelf_indices: [B, T_or_heads, top_k] retrieved shelf IDs
            retrieved_tokens: [B, T_or_heads, top_k, chunk_size] token contents on query.device
        """
        if self.num_shelves == 0:
            dev = query.device
            sh = query.shape[:-1] + (top_k,)
            return (
                torch.zeros(sh, device=dev, dtype=query.dtype),
                torch.zeros(sh, device=dev, dtype=torch.long),
                torch.zeros(sh + (self.chunk_size,), device=dev, dtype=torch.long),
            )

        q_flat = F.normalize(query, p=2, dim=-1) # [..., d_key]
        orig_shape = q_flat.shape[:-1]
        q_2d = q_flat.reshape(-1, self.d_key)   # [M, d_key]
        device = query.device

        # Fast search: transfer active keys to query device or do batched dot-product
        # For N_shelves up to 1M-1.5M, int8 keys on GPU take only ~64-96MB VRAM
        if self.num_shelves <= 1_500_000 and str(device).startswith("cuda"):
            self._sync_gpu_keys(device=device, dtype=query.dtype)
            if self.key_quant == "int8" and self._gpu_key_scales is not None:
                k_dequant = self._gpu_keys[:self.num_shelves].to(query.dtype) * self._gpu_key_scales[:self.num_shelves].to(query.dtype)
                sim = torch.matmul(q_2d, k_dequant.t())
            else:
                sim = torch.matmul(q_2d, self._gpu_keys[:self.num_shelves].t())  # [M, N_shelves]
            scores_2d, topk_idx_2d = self._select_topk_with_reserved(sim, top_k)
        else:
            # CPU RAM linear scan (chunked when int8 to keep scratch RAM tiny)
            q_cpu = q_2d.detach().cpu().to(torch.float32)
            if self.key_quant == "int8" and self.key_scales is not None:
                N = self.num_shelves
                chunk_scan = 65536
                sim_parts = []
                for st in range(0, N, chunk_scan):
                    en = min(st + chunk_scan, N)
                    kc = self.keys[st:en]
                    sc = self.key_scales[st:en]
                    if isinstance(kc, np.ndarray):
                        kc = torch.from_numpy(kc)
                    if isinstance(sc, np.ndarray):
                        sc = torch.from_numpy(sc)
                    k_f = kc.to(torch.float32) * sc.to(torch.float32)
                    sim_parts.append(torch.matmul(q_cpu, k_f.t()))
                sim = torch.cat(sim_parts, dim=-1)
            else:
                keys_active = self.keys[:self.num_shelves]
                if isinstance(keys_active, np.ndarray):
                    keys_active = torch.from_numpy(keys_active)
                sim = torch.matmul(q_cpu, keys_active.to(torch.float32).t())
            scores_2d, topk_idx_2d = self._select_topk_with_reserved(sim, top_k)
            scores_2d = scores_2d.to(device=device, dtype=query.dtype)
            topk_idx_2d = topk_idx_2d.to(device=device)

        scores = scores_2d.view(*orig_shape, -1)
        shelf_indices = topk_idx_2d.view(*orig_shape, -1)

        # Gather retrieved token IDs: 100% on GPU when <= 1M shelves on CUDA (zero CPU sync)
        if gpu_chunk_transfer:
            if self.num_shelves <= 1_000_000 and str(device).startswith("cuda"):
                self._sync_gpu_tokens(device=device)
                retrieved_tokens = self._gpu_tokens[shelf_indices]
            else:
                flat_indices = topk_idx_2d.reshape(-1).cpu()
                if self.is_mmap:
                    retrieved_cpu = torch.from_numpy(self.tokens[flat_indices.numpy()])
                else:
                    retrieved_cpu = self.tokens[flat_indices]
                actual_k = min(top_k, self.num_shelves)
                retrieved_tokens = retrieved_cpu.to(device=device, non_blocking=True).view(*orig_shape, actual_k, self.chunk_size)
        else:
            retrieved_tokens = None

        return scores, shelf_indices, retrieved_tokens


# ==============================================================================
# Stable Landmark Projections (Scale-Invariant, Hash-Preserved Hypersphere Keys)
# ==============================================================================
_PROJ_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_TOKEN_LANDMARK_CACHE: Dict[Tuple[int, int, int], torch.Tensor] = {}

def get_landmark_projection(chunk_size: int = 64, d_key: int = 64, seed: int = 42) -> torch.Tensor:
    key = (chunk_size, d_key)
    if key not in _PROJ_CACHE:
        g = torch.Generator().manual_seed(seed)
        _PROJ_CACHE[key] = torch.randn(chunk_size, d_key, generator=g)
    return _PROJ_CACHE[key]


def get_token_landmark_table(
    vocab_size: int = 32000,
    d_key: int = 64,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Deterministic, seed-locked unit random projection vectors for token IDs.
    Guarantees stable metric space for coarse memory retrieval without parameter drift.
    Cached per (vocab_size, d_key, seed, device) to avoid repeated H2D copies.
    """
    dev_key = str(device) if device is not None else "cpu"
    cache_key = (vocab_size, d_key, seed, dev_key)
    if cache_key not in _TOKEN_LANDMARK_CACHE:
        cpu_key = (vocab_size, d_key, seed, "cpu")
        if cpu_key not in _TOKEN_LANDMARK_CACHE:
            g = torch.Generator().manual_seed(seed)
            table = torch.randn(vocab_size, d_key, generator=g)
            _TOKEN_LANDMARK_CACHE[cpu_key] = F.normalize(table, p=2, dim=-1)
        if dev_key == "cpu":
            return _TOKEN_LANDMARK_CACHE[cpu_key]
        _TOKEN_LANDMARK_CACHE[cache_key] = _TOKEN_LANDMARK_CACHE[cpu_key].to(device)
    return _TOKEN_LANDMARK_CACHE[cache_key]


def compute_chunk_landmarks(
    tokens: torch.Tensor,
    vocab_size: int = 32000,
    d_key: int = 64,
    device: Optional[torch.device] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Computes stable, scale-invariant landmark key vectors from token chunks on the unit hypersphere.
    Args:
        tokens: [..., chunk_size] integer token IDs
        mask: optional [..., chunk_size] float/bool mask (1 for valid tokens, 0 for padding)
    Returns:
        [..., d_key] normalized landmark key vectors
    """
    target_dev = device if device is not None else tokens.device
    table = get_token_landmark_table(vocab_size=vocab_size, d_key=d_key, device=target_dev)
    tok_clamped = tokens.clamp(0, vocab_size - 1)
    landmarks = table[tok_clamped] # [..., chunk_size, d_key]
    if mask is not None:
        m = mask.to(landmarks.dtype).unsqueeze(-1)
        pooled = (landmarks * m).sum(dim=-2) / m.sum(dim=-2).clamp(min=1.0)
    else:
        pooled = landmarks.mean(dim=-2)
    return F.normalize(pooled, p=2, dim=-1)


# ==============================================================================
# Neural Interface: External Shelf Memory Retriever Sublayer
# ==============================================================================
class ExternalShelfRetriever(nn.Module):
    """
    Connects the model hidden state to the ExternalShelfBank with granular
    Chunked Token Cross-Attention (RETRO-style) and calibrated Surprisal Gating.
    
    Workflow:
      1. Generates query landmarks from context window tokens and hidden state.
      2. Dispatches query to ExternalShelfBank in host RAM / SSD.
      3. Retrieves top-k candidate shelves [B, S, top_k, chunk_size].
      4. Embeds all candidate tokens: [B, S, top_k * chunk_size, dim].
      5. Granular Cross-Attention: sequence query tokens in the window attend
         directly to individual tokens in the retrieved chunks.
      6. Fuses memory representations through the calibrated SurprisalMemoryGate.
    """
    def __init__(
        self,
        dim: int,
        d_key: int = 64,
        chunk_size: int = 64,
        top_k: int = 4,
        init_gate_bias: float = -2.0,
        vocab_size: int = 32000,
        stride: Optional[int] = None,
        min_sim: float = 0.68,
    ):
        super().__init__()
        self.dim = dim
        self.d_key = d_key
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.vocab_size = vocab_size
        self.stride = stride if stride is not None else chunk_size
        self.min_sim = min_sim

        # Query projections
        self.q_proj = nn.Linear(dim, d_key, bias=False)
        self.q_fine = nn.Linear(dim, d_key, bias=False)

        # Cross-attention memory projection layers
        self.k_proj = nn.Linear(dim, d_key, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        # Output projection back to model hidden dimension
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        
        # Calibrated surprisal memory gate
        from hierarchical_memory import SurprisalMemoryGate
        self.gate = SurprisalMemoryGate(dim, init_bias=init_gate_bias)

    def forward(
        self,
        h: torch.Tensor,
        shelf_bank: ExternalShelfBank,
        token_embedding: nn.Embedding,
        token_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Args:
            h: [B, T, D] current hidden representations
            shelf_bank: ExternalShelfBank in host RAM / disk
            token_embedding: shared token embedding matrix from DyadicShelfLM
            token_ids: optional [B, T] token IDs for stable landmark query guidance
        Returns:
            fused: [B, T, D] fused representations enriched with external memory
            gate: [B, T, D] gate values
            stats: dict of retrieval statistics
        """
        B, T, D = h.shape
        if shelf_bank.num_shelves == 0:
            return h, torch.zeros_like(h), {"retrieval_active": False}

        stride = self.stride if self.stride is not None else self.chunk_size
        stride = max(1, stride)
        S = (T + stride - 1) // stride
        pad_len = S * stride - T
        h_pad = F.pad(h, (0, 0, 0, pad_len)) if pad_len > 0 else h

        # Validity mask so padded tail positions never dilute query landmarks
        valid_toks = torch.ones((B, T), device=h.device, dtype=h.dtype)
        if pad_len > 0:
            valid_toks = F.pad(valid_toks, (0, pad_len), value=0.0)
        valid_win = valid_toks.view(B, S, stride)
        valid_counts = valid_win.sum(dim=2, keepdim=True).clamp(min=1.0)

        # 1. Generate coarse retrieval query landmarks per window
        h_win = h_pad.contiguous().view(B, S, stride, D)
        h_mean = (h_win * valid_win.unsqueeze(-1)).sum(dim=2) / valid_counts
        q_neu = F.normalize(self.q_proj(h_mean), p=2, dim=-1) # [B, S, d_key]

        if token_ids is not None:
            toks_pad = F.pad(token_ids, (0, pad_len), value=0) if pad_len > 0 else token_ids
            toks_win = toks_pad.contiguous().view(B, S, stride)
            q_lex = compute_chunk_landmarks(
                toks_win, vocab_size=self.vocab_size, d_key=self.d_key, device=h.device, mask=valid_win
            )
            q_sampled = F.normalize(q_lex + 0.1 * q_neu, p=2, dim=-1)
        else:
            q_sampled = q_neu

        # 2. Query external RAM/SSD shelf bank
        if not self.training and T == 1 and getattr(self, "_cached_decode_search", None) is not None:
            scores, indices, retrieved_toks = self._cached_decode_search
        else:
            scores, indices, retrieved_toks = shelf_bank.search(
                query=q_sampled,
                top_k=self.top_k,
                gpu_chunk_transfer=True,
            ) # retrieved_toks: [B, S, top_k, chunk_size]
            if not self.training and T > 1:
                self._cached_decode_search = (
                    scores[:, -1:, :],
                    indices[:, -1:, :],
                    retrieved_toks[:, -1:, :, :],
                )

        # 3. Fine Token-Level Cross-Attention:
        # Embed candidate tokens and allow query tokens in each window to attend directly to all K * C tokens
        B_ret, S_ret, K_ret, C_ret = retrieved_toks.shape
        flat_cand = retrieved_toks.reshape(B_ret, S_ret, K_ret * C_ret) # [B, S, K*C]
        cand_emb = token_embedding(flat_cand) # [B, S, K*C, D]
        k_mem = self.k_proj(cand_emb)         # [B, S, K*C, d_key]
        v_mem = self.v_proj(cand_emb)         # [B, S, K*C, D]

        q_fine = self.q_fine(h_win)           # [B, S, stride, d_key]

        # Fused scaled dot-product attention (Flash / memory-efficient SDPA kernel)
        mem_readout = F.scaled_dot_product_attention(q_fine, k_mem, v_mem) # [B, S, stride, D]

        # Similarity confidence gating: suppress external readout when retrieved shelves are below min_sim
        if self.min_sim > 0.0:
            max_sim = scores.max(dim=-1, keepdim=True).values # [B, S, 1]
            denom = max(1.0 - self.min_sim, 1e-4)
            sim_scale = ((max_sim - self.min_sim) / denom).clamp(0.0, 1.0) # [B, S, 1]
            mem_readout = mem_readout * sim_scale.unsqueeze(-1).to(mem_readout.dtype)
        else:
            sim_scale = torch.ones((B, S, 1), device=h.device, dtype=h.dtype)

        if getattr(self, "capture_copy_data", False):
            self._last_copy_data = (flat_cand, q_fine, k_mem, cand_emb, sim_scale, C_ret)

        mem_vec = self.out_proj(mem_readout.contiguous().view(B, S * stride, D)[:, :T, :]) # [B, T, D]

        # 4. Surprisal Gate fusion
        fused, gate = self.gate(h, mem_vec)
        effective_gate = gate * sim_scale.repeat_interleave(stride, dim=1)[:, :T, :].to(gate.dtype)

        if self.training:
            stats = {
                "retrieval_active": True,
                "mean_retrieval_sim": scores.detach().mean(),
                "gate_openness": effective_gate.detach().mean(),
                "shelves_searched": shelf_bank.num_shelves,
            }
        else:
            stats = {
                "retrieval_active": True,
                "mean_retrieval_sim": float(scores.mean().item()),
                "gate_openness": float(effective_gate.mean().item()),
                "shelves_searched": shelf_bank.num_shelves,
            }
        return fused, gate, stats


# ==============================================================================
# Dynamic Surprisal-Driven Memory Consolidation
# ==============================================================================
@torch.no_grad()
def consolidate_surprisal_chunks(
    tokens: torch.Tensor,
    chunk_losses: torch.Tensor,
    shelf_bank: ExternalShelfBank,
    surprisal_threshold: float = 4.5,
    max_chunks_per_step: int = 16,
    chunk_size: int = 64,
    token_embedding: Optional[nn.Embedding] = None,
    q_proj: Optional[nn.Linear] = None,
) -> int:
    """
    Consolidates high-perplexity (surprising) chunks into the ExternalShelfBank in Host RAM
    using scale-invariant landmark indexing.
    
    Args:
        tokens: [B, T] input token sequence (on GPU or CPU)
        chunk_losses: [B, num_chunks] per-chunk cross-entropy loss in nats
        shelf_bank: ExternalShelfBank instance in Host RAM
        surprisal_threshold: loss threshold in nats above which a chunk is deemed surprising
        max_chunks_per_step: max chunks to write per optimization step (prevents bank flooding)
        chunk_size: number of tokens per chunk (default 64)
        token_embedding: optional token embedding to generate semantic keys
        q_proj: optional linear projection to project token embeddings to key dim
    Returns:
        count of newly added shelves
    """
    if shelf_bank is None or chunk_losses is None:
        return 0

    B, num_chunks = chunk_losses.shape
    mask = chunk_losses > surprisal_threshold
    if not mask.any():
        return 0

    # Extract coordinates of surprising chunks
    surprising_indices = mask.nonzero(as_tuple=False)
    if surprising_indices.shape[0] > max_chunks_per_step:
        surprising_vals = chunk_losses[mask]
        _, top_surprising = torch.topk(surprising_vals, max_chunks_per_step)
        surprising_indices = surprising_indices[top_surprising]

    chunks_list = []
    for b_idx, c_idx in surprising_indices:
        start_tok = c_idx * chunk_size
        end_tok = start_tok + chunk_size
        if end_tok <= tokens.shape[1]:
            chunk = tokens[b_idx, start_tok:end_tok]
            chunks_list.append(chunk)

    if not chunks_list:
        return 0

    new_chunks_gpu = torch.stack(chunks_list)
    v_size = getattr(shelf_bank, "vocab_size", 32000)
    new_keys_gpu = compute_chunk_landmarks(
        new_chunks_gpu, vocab_size=v_size, d_key=shelf_bank.d_key, device=new_chunks_gpu.device
    )

    new_keys = new_keys_gpu.cpu()
    new_chunks = new_chunks_gpu.cpu()

    shelf_bank.add_shelves(new_keys, new_chunks, overwrite_oldest=True)
    return len(chunks_list)

