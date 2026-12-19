"""
serve_cpp.py - High-Speed C++/CUDA GGUF Server for MiniCPM5-15B-A2.5B with Hidden-State Shelf Graft
====================================================================================================
Runs MiniCPM5-15B-A2.5B-Q4_K_M.gguf (`minicpm5_moe`) through llama.cpp C++/CUDA kernels
while grafting quantized ExternalShelfBank (4M+ virtual tokens), SymbolicWorkingMemory,
ReasoningBank (+1/-1), and LoopBreaker via live C++ hidden-state extraction
(`llama_get_embeddings_ith`) and an in-place `logits_processor` sidecar.
"""

import argparse
import ctypes
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import select
import socket
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# If a custom llama.cpp build with minicpm5_moe support exists in shelf_graft_minicpm5/bin,
# prepend it to PATH / DLL search path before importing llama_cpp.
_LOCAL_BIN = os.path.join(_THIS_DIR, "bin")
if os.path.isdir(_LOCAL_BIN):
    os.environ["PATH"] = _LOCAL_BIN + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_LOCAL_BIN)
    os.environ.setdefault("LLAMA_CPP_LIB_PATH", _LOCAL_BIN)
    os.environ.setdefault("LLAMA_CPP_LIB", os.path.join(_LOCAL_BIN, "llama.dll"))

import llama_cpp
from llama_cpp import Llama
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from external_shelf_store import ExternalShelfBank, KVShelfStore, compute_chunk_landmarks
from kv_shelf_bindings import KVShelfLib
from loop_breaker import LoopBreaker
from reasoning_bank import ReasoningBank
from self_modifying_weights import SelfModifyingWeightLayer
from symbolic_memory import SymbolicWorkingMemory


class _RequestCancelledError(Exception):
    pass


@dataclass
class ActiveKVState:
    """Tracks the exact token sequence and evicted ranges resident in seq_id=0 KV cache."""

    active_tokens: List[int] = field(default_factory=list)
    sys_end: int = 0
    history_len: int = 0
    recall_len: int = 0
    recall_shelf_ids: List[int] = field(default_factory=list)
    virtual_pos_offset: int = 0
    evicted_ranges: List[Tuple[int, int, int]] = field(default_factory=list)
    total_decoded_tokens: int = 0
    last_delta_decoded: int = 0
    evictions_count: int = 0
    kv_shelves_paged: int = 0
    last_kv_hits: int = 0
    last_text_fallbacks: int = 0
    session_id: str = ""
    next_chunk_group_id: int = 0


class CppHiddenStateGraft(nn.Module):
    """
    Lightweight PyTorch sidecar grafted onto llama.cpp's live C++ hidden states
    and output logits.
    """

    def __init__(
        self,
        n_embd: int,
        n_vocab: int,
        d_key: int = 64,
        chunk_size: int = 64,
        top_k: int = 4,
        min_sim: float = 0.85,
        copy_gain: float = 4.0,
        enable_copy_bias: bool = True,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.n_vocab = n_vocab
        self.d_key = d_key
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.min_sim = min_sim
        self.copy_gain = copy_gain
        self.enable_copy_bias = enable_copy_bias

        self.state_proj = nn.Linear(n_embd, d_key, bias=False)
        nn.init.orthogonal_(self.state_proj.weight)
        self.last_state_key: Optional[torch.Tensor] = None

    @torch.no_grad()
    def project_hidden(self, h_np: np.ndarray) -> torch.Tensor:
        h_t = torch.from_numpy(h_np).to(self.state_proj.weight.device, dtype=self.state_proj.weight.dtype)
        key = F.normalize(self.state_proj(h_t), p=2, dim=-1)
        self.last_state_key = key.detach().cpu()
        return key


class MiniCPM5ShelfGraftEngine:
    """Thread-safe C++/CUDA GGUF engine for MiniCPM5-15B-A2.5B with quantized ExternalShelfBank & ReasoningBank."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.created_ts = int(time.time())
        self.model_id = args.served_model_name or os.path.basename(args.gguf_path)
        dev_str = str(args.device)
        if dev_str == "cuda" and torch.cuda.is_available():
            dev_str = "cuda:0"
        self.device = torch.device(dev_str)

        if not os.path.exists(args.gguf_path):
            raise FileNotFoundError(f"GGUF model not found: '{args.gguf_path}'")

        print(
            f"[*] Loading MiniCPM5 GGUF '{args.gguf_path}' "
            f"(n_gpu_layers={args.n_gpu_layers}, n_ctx={args.max_active_tokens})...",
            flush=True,
        )
        tensor_split: Optional[List[float]] = None
        raw_split = getattr(args, "tensor_split", None)
        if raw_split:
            tensor_split = [float(x.strip()) for x in str(raw_split).split(",") if x.strip()]
        if tensor_split:
            print(f"[*] Multi-GPU tensor_split={tensor_split}", flush=True)

        kv_type_map = {"f16": None, "q8_0": 8, "q4_0": 2}
        kv_type_id = kv_type_map.get(str(getattr(args, "kv_type", "f16")).lower())

        llama_kwargs: Dict[str, Any] = {
            "model_path": args.gguf_path,
            "n_gpu_layers": args.n_gpu_layers,
            "n_ctx": args.max_active_tokens,
            "n_threads": args.n_threads,
            "embedding": True,
            "flash_attn": args.flash_attn,
            "verbose": False,
        }
        if kv_type_id is not None:
            llama_kwargs["type_k"] = kv_type_id
            llama_kwargs["type_v"] = kv_type_id
        if tensor_split:
            llama_kwargs["tensor_split"] = tensor_split
        _n_seq_max = int(getattr(args, "n_seq_max", 1))
        if _n_seq_max > 0:
            import llama_cpp._internals as _li

            _orig_init_from_model = _li.llama_cpp.llama_init_from_model

            def _capped_init_from_model(model, params):
                params.n_seq_max = max(1, _n_seq_max)
                return _orig_init_from_model(model, params)

            _li.llama_cpp.llama_init_from_model = _capped_init_from_model
            try:
                self.llm = Llama(**llama_kwargs)
            finally:
                _li.llama_cpp.llama_init_from_model = _orig_init_from_model
        else:
            self.llm = Llama(**llama_kwargs)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(self.device)
        self.n_embd = int(self.llm.n_embd())
        self.n_vocab = int(self.llm.n_vocab())

        _meta = getattr(self.llm, "metadata", None) or {}
        self.chat_format = self._resolve_chat_format(
            getattr(args, "chat_format", "auto"),
            _meta,
            served_model_name=getattr(args, "served_model_name", "") or "",
            gguf_path=getattr(args, "gguf_path", "") or "",
        )
        raw_tpl = _meta.get("tokenizer.chat_template")
        self._chat_template_str: Optional[str] = (
            str(raw_tpl) if isinstance(raw_tpl, str) and raw_tpl.strip() else None
        )
        self._jinja_warned = False
        print(
            f"[*] Chat format resolved to '{self.chat_format}' "
            f"(jinja_template={'yes' if self._chat_template_str else 'no'})",
            flush=True,
        )

        self.sidecar = CppHiddenStateGraft(
            n_embd=self.n_embd,
            n_vocab=self.n_vocab,
            d_key=args.d_key,
            chunk_size=args.chunk_size,
            top_k=args.top_k,
            min_sim=args.min_sim,
            copy_gain=args.copy_gain,
            enable_copy_bias=args.use_copy_bias,
        ).to(self.device)

        if args.adapters and os.path.exists(args.adapters):
            ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
            if "sidecar_state_dict" in ckpt:
                self.sidecar.load_state_dict(ckpt["sidecar_state_dict"], strict=False)
                print(f"[*] Loaded MiniCPM5 sidecar weights from '{args.adapters}'.", flush=True)

        try:
            self.kv_lib: Optional[KVShelfLib] = KVShelfLib()
        except Exception as exc:
            print(f"[!] KVShelfLib init failed ({exc}); using text_fallback.", flush=True)
            self.kv_lib = None

        self.kv_block_routing = bool(
            getattr(args, "kv_block_routing", True)
            and self.kv_lib is not None
            and self.kv_lib.has_block_routing
        )
        self.kv_block_top_k = int(getattr(args, "kv_block_top_k", 64))
        self.kv_recall_band = int(getattr(args, "kv_recall_band", 1536))
        self._block_k_scales_f32: Optional[Any] = None

        bk_n_layer, bk_n_head_kv, bk_d_head_k = (
            self._resolve_block_key_dims() if self.kv_block_routing else (0, 0, 0)
        )
        bk_quant = args.shelf_key_quant if args.shelf_key_quant in ("int8", "float16") else "int8"

        self.shelf_bank = ExternalShelfBank(
            d_key=args.d_key,
            chunk_size=args.chunk_size,
            max_shelves=args.max_shelves,
            pin_memory=self.device.type == "cuda",
            device="cpu",
            vocab_size=self.n_vocab,
            key_quant=args.shelf_key_quant,
            token_dtype=args.shelf_token_dtype,
            n_layer=bk_n_layer,
            n_head_kv=bk_n_head_kv,
            d_head_k=bk_d_head_k,
            block_key_quant=bk_quant,
        )
        if args.shelf_bank and os.path.exists(args.shelf_bank):
            self.shelf_bank.load(args.shelf_bank)

        self.reasoning_bank: Optional[ReasoningBank] = None
        if args.reasoning_bank:
            self.reasoning_bank = ReasoningBank(d_key=args.d_key, chunk_size=args.chunk_size)
            if os.path.exists(args.reasoning_bank):
                self.reasoning_bank.load(args.reasoning_bank)

        self.self_weights: Optional[SelfModifyingWeightLayer] = None
        self_weights_path = getattr(args, "self_weights", None)
        if self_weights_path:
            snap_dir = getattr(args, "self_weights_snapshots_dir", None)
            if not snap_dir:
                snap_dir = os.path.join(os.path.dirname(os.path.abspath(self_weights_path)), "snapshots")
            self.self_weights = SelfModifyingWeightLayer(
                n_embd=self.n_embd,
                n_vocab=self.n_vocab,
                d_fast=int(getattr(args, "self_weights_d_fast", 256)),
                kl_weight=float(getattr(args, "self_weights_kl", 0.1)),
                l2_weight=float(getattr(args, "self_weights_l2", 0.01)),
                lr=float(getattr(args, "self_weights_lr", 1e-4)),
                device=self.device,
                weights_path=self_weights_path,
                snapshots_dir=snap_dir,
            )
            if os.path.exists(self_weights_path):
                self.self_weights.load(self_weights_path)
                print(
                    f"[*] Loaded SelfModifyingWeightLayer from '{self_weights_path}' "
                    f"(step={self.self_weights.step_count}).",
                    flush=True,
                )

        self.max_active_tokens = int(args.max_active_tokens)
        self.virtual_context_tokens = int(args.max_shelves) * int(args.chunk_size)
        self.sessions: Dict[str, Dict[str, Any]] = {}

        self.kv_paging_mode = str(getattr(args, "kv_paging_mode", "kv") or "kv")
        self.kv_store = KVShelfStore(
            max_kv_ram_mb=getattr(args, "max_kv_ram_mb", 4096),
            backing_dir=getattr(args, "kv_backing_dir", None),
            shelf_bank=self.shelf_bank,
        )
        self._active_kv_session_id: Optional[str] = None
        self._kv_states: Dict[str, ActiveKVState] = {}
        self._configured_sink_blocks: Optional[int] = None
        if self.kv_lib is not None and hasattr(self.llm, "_ctx") and hasattr(self.llm._ctx, "ctx"):
            self._set_embeddings(self.llm._ctx.ctx, False)
            if self.kv_block_routing:
                self._configure_block_routing(self.llm._ctx.ctx, sys_end=0)
                if self.shelf_bank.has_block_keys and self.shelf_bank.num_shelves > 0:
                    self._register_block_router_bank(self.llm._ctx.ctx)

    def _configure_block_routing(self, ctx_ptr: Any, sys_end: int = 0) -> None:
        if (
            not getattr(self, "kv_block_routing", False)
            or getattr(self, "kv_lib", None) is None
            or not hasattr(self.kv_lib, "configure_block_routing")
        ):
            return
        chunk_size = max(1, int(getattr(getattr(self, "shelf_bank", None), "chunk_size", 64) or 64))
        n_sink_blocks = max(48, (int(sys_end) + chunk_size - 1) // chunk_size) if int(sys_end) > 0 else 48
        if self._configured_sink_blocks == n_sink_blocks:
            return
        self._configured_sink_blocks = n_sink_blocks
        self.kv_lib.configure_block_routing(
            ctx_ptr,
            enabled=True,
            block_size=chunk_size,
            top_k_blocks=int(getattr(self, "kv_block_top_k", 64)),
            n_sink_blocks=n_sink_blocks,
            n_recent_blocks=64,
            recall_band_tokens=int(getattr(self, "kv_recall_band", 1536)),
        )

    def _resolve_block_key_dims(self) -> Tuple[int, int, int]:
        n_layer = 0
        n_head = 0
        n_head_kv = 0
        n_embd = self.n_embd
        if self.kv_lib is not None and hasattr(self.llm, "_model") and hasattr(self.llm._model, "model"):
            n_layer, n_head, n_head_kv, embd = self.kv_lib.get_model_kv_dims(self.llm._model.model)
            if embd > 0:
                n_embd = embd
        meta = getattr(self.llm, "metadata", None) or {}
        d_head_k = 0
        for k, v in meta.items():
            if k.endswith(".block_count") and n_layer <= 0:
                try:
                    n_layer = int(v)
                except Exception:
                    pass
            elif k.endswith(".attention.head_count_kv") and n_head_kv <= 0:
                try:
                    n_head_kv = int(v)
                except Exception:
                    pass
            elif k.endswith(".attention.head_count") and n_head <= 0:
                try:
                    n_head = int(v)
                except Exception:
                    pass
            elif k.endswith(".attention.key_length") and d_head_k <= 0:
                try:
                    d_head_k = int(v)
                except Exception:
                    pass
        if d_head_k <= 0 and n_head > 0 and n_embd > 0:
            d_head_k = n_embd // n_head
        return (n_layer, n_head_kv, d_head_k)

    def _on_block_router_pull(
        self,
        user_data: Any,
        layer_id: int,
        shelf_ids_ptr: Any,
        n_shelves: int,
        dst_p0: int,
    ) -> bool:
        if self.kv_lib is None or not hasattr(self.llm, "_ctx") or not hasattr(self.llm._ctx, "ctx"):
            return False
        ctx_ptr = self.llm._ctx.ctx
        kv_state = self._kv_states.get(self._active_kv_session_id or "")
        if kv_state is None:
            return False
        n_sel = int(n_shelves)
        if n_sel <= 0:
            return False

        cur_dst_p0 = int(dst_p0) if int(dst_p0) >= 0 else len(kv_state.active_tokens)
        pulled_any = False
        for i in range(n_sel):
            sid = int(shelf_ids_ptr[i])
            if sid in kv_state.recall_shelf_ids:
                continue
            kv_entry = self.kv_store.get(sid)
            if kv_entry is None:
                continue
            raw_kv_bytes, orig_p0, _orig_p1, entry_n = kv_entry
            if entry_n <= 0 or cur_dst_p0 + entry_n > self.max_active_tokens:
                break
            rope_shift = cur_dst_p0 - orig_p0
            imported = self.kv_lib.import_range(
                ctx_ptr, 0, cur_dst_p0, raw_kv_bytes, rope_shift
            )
            if imported > 0:
                row = self.shelf_bank.tokens[sid]
                s_toks = [int(t) for t in (row.tolist() if hasattr(row, "tolist") else list(row))]
                kv_state.active_tokens.extend(s_toks[:entry_n])
                kv_state.recall_len += entry_n
                kv_state.recall_shelf_ids.append(sid)
                kv_state.kv_shelves_paged += 1
                cur_dst_p0 += entry_n
                pulled_any = True
        return pulled_any

    def _register_block_router_bank(self, ctx_ptr: Any) -> bool:
        if not (
            getattr(self, "kv_block_routing", False)
            and self.kv_lib is not None
            and getattr(self.kv_lib, "has_block_routing", False)
            and getattr(self.shelf_bank, "has_block_keys", False)
            and self.shelf_bank.num_shelves > 0
        ):
            return False
        k_min_ptr, k_max_ptr, _k_rep_ptr, _scales_ptr, _orig_p0_ptr, num_shelves, is_int8 = (
            self.shelf_bank.get_block_key_bank_ptrs()
        )
        if num_shelves <= 0 or k_min_ptr == 0 or k_max_ptr == 0:
            return False

        scales_ptr = 0
        if is_int8 and self.shelf_bank.block_k_scales is not None:
            sc_raw = self.shelf_bank.block_k_scales[:num_shelves]
            if isinstance(sc_raw, np.ndarray):
                sc_f32 = np.ascontiguousarray(sc_raw, dtype=np.float32)
                scales_ptr = int(sc_f32.ctypes.data)
            else:
                sc_f32 = sc_raw.detach().cpu().to(torch.float32).contiguous()
                scales_ptr = int(sc_f32.data_ptr())
            self._block_k_scales_f32 = sc_f32
        else:
            self._block_k_scales_f32 = None

        return self.kv_lib.set_block_router_bank(
            ctx_ptr=ctx_ptr,
            k_min_ptr=k_min_ptr,
            k_max_ptr=k_max_ptr,
            scales_ptr=scales_ptr,
            n_shelves=num_shelves,
            n_layer=self.shelf_bank.n_layer,
            n_head_kv=self.shelf_bank.n_head_kv,
            d_head=self.shelf_bank.d_head_k,
            is_int8=is_int8,
            pull_cb=None,
        )

    def _set_embeddings(self, ctx_ptr: Any, enabled: bool) -> None:
        if self.kv_lib is not None and hasattr(self.kv_lib, "set_embeddings"):
            self.kv_lib.set_embeddings(ctx_ptr, enabled)

    def _use_kv_paging(self) -> bool:
        return (
            self.kv_paging_mode == "kv"
            and self.kv_lib is not None
            and self.kv_lib.has_kv_shelf_api()
        )

    def _get_live_hidden_state(self) -> Optional[np.ndarray]:
        ptr = llama_cpp.llama_get_embeddings_ith(self.llm._ctx.ctx, -1)
        if not ptr:
            return None
        arr = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)),
            shape=(self.n_embd,),
        )
        return arr.copy()

    def _compact_tail_preserving_assistant(self, tail_ids: List[int], room: int) -> List[int]:
        """Keep the tail aligned to `<|im_start|>` and ensure at least one completed
        assistant turn stays in the active window so huge tool outputs never make
        the model think it is on Turn 1 and repeat its initial `<think>`."""
        if room <= 0 or not tail_ids:
            return []
        trimmed = list(tail_ids[-room:])
        im_start_toks = self.llm.tokenize(b"<|im_start|>", add_bos=False, special=True)
        im_end_toks = self.llm.tokenize(b"<|im_end|>", add_bos=False, special=True)
        asst_toks = self.llm.tokenize(b"<|im_start|>assistant", add_bos=False, special=True)
        if not im_start_toks:
            return trimmed

        im_start_id = int(im_start_toks[0])
        im_end_id = int(im_end_toks[0]) if im_end_toks else None

        def _count_asst_starts(seq: List[int]) -> int:
            if not asst_toks:
                return 0
            k_len = len(asst_toks)
            cnt = 0
            for idx in range(0, max(0, len(seq) - k_len + 1)):
                if seq[idx : idx + k_len] == asst_toks:
                    cnt += 1
            return cnt

        for k in range(min(len(trimmed) - 1, max(2048, len(trimmed) // 2))):
            if int(trimmed[k]) == im_start_id:
                trimmed = trimmed[k:]
                break

        # If at least 2 `<|im_start|>assistant` markers exist (1+ completed turn + current prompt),
        # the model already sees prior assistant context.
        if _count_asst_starts(trimmed) >= 2:
            return trimmed

        # Split tail_ids into `<|im_start|>...` message blocks and compact oversized blocks
        # (typically giant tool outputs) so the last completed assistant turns fit inside `room`.
        starts = [idx for idx, tok in enumerate(tail_ids) if int(tok) == im_start_id]
        if len(starts) >= 2:
            blocks = [
                list(tail_ids[starts[j] : (starts[j + 1] if j + 1 < len(starts) else len(tail_ids))])
                for j in range(len(starts))
            ]
            # Keep up to the last 8 message blocks that include at least 2 assistant blocks
            selected = blocks[-8:]
            if _count_asst_starts([t for b in selected for t in b]) < 2:
                for b_idx in range(len(blocks) - 1, -1, -1):
                    if _count_asst_starts(blocks[b_idx]) > 0:
                        if b_idx < len(blocks) - 1:
                            selected = blocks[max(0, b_idx - 1) :]
                            break
            total_sel = sum(len(b) for b in selected)
            if total_sel > room and len(selected) > 1:
                # Preserve the last block (ephemeral + assistant prompt) and shrink earlier blocks
                per_block_cap = max(384, (room - len(selected[-1]) - 64) // max(1, len(selected) - 1))
                trunc_marker = self.llm.tokenize(
                    b"\n...[middle truncated to preserve session continuity]...\n",
                    add_bos=False,
                    special=False,
                )
                compacted: List[int] = []
                for idx, blk in enumerate(selected):
                    if idx < len(selected) - 1 and len(blk) > per_block_cap and per_block_cap > len(trunc_marker) + 64:
                        keep = per_block_cap - len(trunc_marker) - (1 if im_end_id is not None else 0)
                        head_k = max(32, int(keep * 0.6))
                        tail_k = max(16, keep - head_k)
                        blk = blk[:head_k] + trunc_marker + blk[-tail_k:]
                        if im_end_id is not None and int(blk[-1]) != im_end_id:
                            blk = blk + [im_end_id]
                    compacted.extend(blk)
                trimmed = compacted[-room:]
            else:
                trimmed = [t for b in selected for t in b][-room:]
            for k in range(min(len(trimmed) - 1, max(2048, len(trimmed) // 2))):
                if int(trimmed[k]) == im_start_id:
                    trimmed = trimmed[k:]
                    break

        if _count_asst_starts(trimmed) < 2:
            anchor = self.llm.tokenize(
                b"<|im_start|>assistant\n<think>\nContinuing an in-progress multi-step session (not Turn 1). I will use the latest tool outputs and progress summary below rather than restarting.\n</think>\nContinuing from the latest tool results.<|im_end|>\n",
                add_bos=False,
                special=True,
            )
            if len(anchor) + 256 < room:
                trimmed = anchor + trimmed[-(room - len(anchor)) :]
        return trimmed

    def _split_virtual_context(self, tokens: List[int], use_shelf_bank: bool):
        total_len = len(tokens)
        headroom = min(8192, max(2048, self.max_active_tokens // 4))
        max_keep = max(512, self.max_active_tokens - headroom)
        if total_len <= max_keep:
            return tokens, None, total_len, 0

        # Pin leading system prompt + <tools> schema + initial user task prompt so
        # the model never loses its objective or tool definitions on 4M+ virtual context spills.
        sys_end = 0
        im_end_toks = self.llm.tokenize(b"<|im_end|>", add_bos=False, special=True)
        if im_end_toks:
            im_end_id = int(im_end_toks[0])
            search_limit = min(len(tokens), max_keep - 4096, 18432)
            ends_found = 0
            for idx in range(search_limit):
                if int(tokens[idx]) == im_end_id:
                    sys_end = idx + 1
                    ends_found += 1
                    if ends_found >= 2:
                        break
        pinned_sys = tokens[:sys_end]
        tail_keep = max(512, max_keep - len(pinned_sys))
        overflow_len = max(0, (total_len - sys_end) - tail_keep)
        if overflow_len == 0:
            return tokens, None, total_len, 0
        overflow_ids = tokens[sys_end : sys_end + overflow_len]
        tail_ids = tokens[total_len - tail_keep :]
        active_ids = pinned_sys + self._compact_tail_preserving_assistant(tail_ids, tail_keep)
        if not use_shelf_bank:
            return active_ids, None, total_len, overflow_len

        base_shelves = self.shelf_bank.num_shelves
        avail_shelves = max(0, int(self.shelf_bank.max_shelves) - base_shelves)
        max_spill_tokens = avail_shelves * int(self.shelf_bank.chunk_size)
        if max_spill_tokens == 0:
            return active_ids, None, total_len, overflow_len
        if len(overflow_ids) > max_spill_tokens:
            overflow_ids = overflow_ids[-max_spill_tokens:]
        ctx = self.shelf_bank.temporary_shelves(overflow_ids)
        ctx.__enter__()
        try:
            q_src = active_ids
            if len(q_src) > 16:
                tail_txt = self.llm.detokenize(q_src[-24:]).decode("utf-8", errors="ignore")
                if "<|im_start|>assistant" in tail_txt:
                    for cut in range(1, min(24, len(q_src))):
                        if "<|im_end|>" in self.llm.detokenize(q_src[-cut:]).decode("utf-8", errors="ignore"):
                            q_src = q_src[:-cut]
                            break
                # Strip [Ephemeral Turn Context ...] (which can exceed 1000+ tokens when ProgressLedger is full)
                # and extract the query from the latest meaningful assistant/user context.
                eph_tail = self.llm.detokenize(q_src[-min(2048, len(q_src)):]).decode("utf-8", errors="ignore")
                if "[Ephemeral Turn Context" in eph_tail:
                    before_eph = eph_tail.split("[Ephemeral Turn Context", 1)[0]
                else:
                    before_eph = eph_tail
                # Prefer the latest <think> or user/tool block, stripping boilerplate lines
                before_eph = re.sub(r"\[Truncated by line window:[^\]]*\]", " ", before_eph)
                before_eph = re.sub(r"</?(?:im_start|im_end|tool_response|think|function|param)[^>]*>", " ", before_eph)
                q_tail_list = self.llm.tokenize(
                    before_eph.encode("utf-8", errors="ignore"),
                    add_bos=False,
                    special=False,
                )[-96:]
            else:
                q_tail_list = q_src[-min(96, len(q_src)):]
            if not q_tail_list:
                q_tail_list = q_src[-min(48, len(q_src)):]

            q_tail = torch.tensor(q_tail_list, dtype=torch.long, device=self.device).unsqueeze(0)
            q_lex = compute_chunk_landmarks(
                q_tail, vocab_size=self.n_vocab, d_key=self.shelf_bank.d_key, device=self.device
            )
            coarse_k = min(64, self.shelf_bank.num_shelves)
            scores, indices, _ = self.shelf_bank.search(
                q_lex.unsqueeze(1), top_k=coarse_k, gpu_chunk_transfer=False
            )

            # Combine dense landmark similarity with IDF-weighted rare-token overlap
            # so common formatting tokens (e.g. "Truncated", "read_file", "lines") do not
            # lock onto the same shelf every turn.
            q_unique = list({int(t) for t in q_tail_list if int(t) > 256})
            candidate_scores: Dict[int, Tuple[int, float]] = {}

            if indices is not None and scores is not None:
                for r_idx, r_sim in zip(indices[0, 0].cpu().tolist(), scores[0, 0].cpu().tolist()):
                    idx_i = int(r_idx)
                    if 0 <= idx_i < self.shelf_bank.num_shelves:
                        candidate_scores[idx_i] = (0, float(r_sim))

            if q_unique:
                n_active = self.shelf_bank.num_shelves
                search_start = base_shelves if n_active > base_shelves else 0
                tok_mat = self.shelf_bank.tokens[search_start:n_active]
                if not isinstance(tok_mat, torch.Tensor):
                    tok_mat = torch.from_numpy(tok_mat)
                n_rows = tok_mat.shape[0]
                if n_rows > 0:
                    # Keep only tokens that appear in < 10% of spilled shelves (true rare/content tokens)
                    rare_q: List[int] = []
                    for qt in q_unique[:64]:
                        df = int((tok_mat == qt).any(dim=1).sum().item())
                        if 0 < df <= max(4, n_rows // 10):
                            rare_q.append(qt)
                    if rare_q:
                        hits = torch.zeros((n_rows,), dtype=torch.int16)
                        for qt in rare_q[:32]:
                            hits += (tok_mat == qt).any(dim=1).to(torch.int16)
                        top_ov_vals, top_ov_idx = torch.topk(hits, k=min(12, n_rows))
                        for ov_v, ov_i in zip(top_ov_vals.tolist(), top_ov_idx.tolist()):
                            if ov_v > 0:
                                abs_idx = int(search_start + ov_i)
                                prev_ov, prev_sim = candidate_scores.get(abs_idx, (0, 0.0))
                                candidate_scores[abs_idx] = (max(prev_ov, int(ov_v)), max(prev_sim, 0.85))

            best_shelves = sorted(
                ((ov, sim, s_idx) for s_idx, (ov, sim) in candidate_scores.items()),
                key=lambda x: (x[0], x[1]),
                reverse=True,
            )

            max_sim = best_shelves[0][1] if best_shelves else 0.0
            max_ov = best_shelves[0][0] if best_shelves else 0
            print(
                f"[4M RECALL] shelves={self.shelf_bank.num_shelves:,} "
                f"top={[(x[2], x[0], round(x[1], 3)) for x in best_shelves[:4]]}",
                flush=True,
            )
            if best_shelves and (max_ov >= 2 or max_sim >= 0.45):
                recalled_toks: List[int] = []
                seen_idx = set()
                for _, _, s_i in best_shelves[:10]:
                    cand_pair: List[int] = []
                    for cand_i in (s_i, s_i + 1):
                        if 0 <= cand_i < self.shelf_bank.num_shelves and cand_i not in seen_idx:
                            row = self.shelf_bank.tokens[cand_i]
                            cand_pair.extend(row.tolist() if hasattr(row, "tolist") else list(row))
                    if not cand_pair:
                        continue
                    cand_txt = self.llm.detokenize(cand_pair).decode("utf-8", errors="ignore")
                    # Skip shelves that are just stale tool errors, truncation notices, or raw tool-call XML fragments
                    if "Tool error:" in cand_txt or "invalid tool arguments" in cand_txt:
                        continue
                    if cand_txt.count("[Truncated by line window:") > 0 and len(cand_txt.strip()) < 220:
                        continue
                    for cand_i in (s_i, s_i + 1):
                        if 0 <= cand_i < self.shelf_bank.num_shelves and cand_i not in seen_idx:
                            seen_idx.add(cand_i)
                            row = self.shelf_bank.tokens[cand_i]
                            recalled_toks.extend(row.tolist() if hasattr(row, "tolist") else list(row))
                    if len(recalled_toks) >= 1536:
                        break
                recalled_text = self._clean_recall_text(
                    self.llm.detokenize(recalled_toks).decode("utf-8", errors="ignore") if recalled_toks else ""
                )
                if recalled_text:
                    print(f"[4M RECALL TEXT] {recalled_text[:220]!r}", flush=True)
                    recall_hdr = self.llm.tokenize(
                        f"<|im_start|>system\n[Archival Reference from 4M+ Memory — already completed earlier, do NOT repeat these steps]\n{recalled_text}\n[/Archival Reference]<|im_end|>\n".encode("utf-8", errors="ignore"),
                        add_bos=False,
                        special=True,
                    )
                    room = max(256, tail_keep - len(recall_hdr))
                    trimmed = self._compact_tail_preserving_assistant(tail_ids, room)
                    active_ids = pinned_sys + recall_hdr + trimmed
        except Exception as exc:
            print(f"[!] Virtual context recall error: {exc}", flush=True)
        return active_ids, ctx, total_len, overflow_len

    def _build_logits_processor(
        self,
        prompt_tokens: List[int],
        use_shelf_bank: bool,
        use_reasoning_bank: bool,
        allow_copy_bias: bool = True,
        prior_think_tokens: Optional[List[int]] = None,
        max_think_tokens_override: Optional[int] = None,
    ):
        effective_max_think_tokens = (
            self.args.max_think_tokens
            if max_think_tokens_override is None
            else max_think_tokens_override
        )
        state = {
            "cand_flat": None,
            "sim_weight": 0.0,
            "step": 0,
            "top_sim": 0.0,
            "in_think": False,
            "think_steps": 0,
            "in_tool_call": False,
            "gen_ids": [],
            "prompt_len": len(prompt_tokens),
        }
        think_open_toks = self.llm.tokenize(b"<think>", add_bos=False, special=True)
        think_close_toks = self.llm.tokenize(b"</think>", add_bos=False, special=True)
        tc_open_toks = self.llm.tokenize(b"<tool_call>", add_bos=False, special=True)
        tc_close_toks = self.llm.tokenize(b"</tool_call>", add_bos=False, special=True)
        fn_open_toks = self.llm.tokenize(b"<function", add_bos=False, special=True)
        fn_close_toks = self.llm.tokenize(b"</function>", add_bos=False, special=True)

        think_open_id = int(think_open_toks[0]) if think_open_toks else None
        think_close_id = int(think_close_toks[0]) if think_close_toks else None
        tc_open_id = int(tc_open_toks[0]) if tc_open_toks else None
        tc_close_id = int(tc_close_toks[0]) if tc_close_toks else None
        fn_open_id = int(fn_open_toks[0]) if len(fn_open_toks) == 1 else None
        fn_close_id = int(fn_close_toks[0]) if len(fn_close_toks) == 1 else None

        if think_open_id is not None and think_open_id in prompt_tokens[-6:]:
            if think_close_id is None or think_close_id not in prompt_tokens[-6:]:
                state["in_think"] = True

        protected_ids = {self.llm.token_eos(), self.llm.token_bos()}
        for sp_tok in (
            b"<|im_end|>",
            b"<|im_start|>",
            b"<think>",
            b"</think>",
            b"<tool_call>",
            b"</tool_call>",
            b"</function>",
        ):
            for tid in self.llm.tokenize(sp_tok, add_bos=False, special=True):
                protected_ids.add(int(tid))

        escape_ids: List[int] = []
        for esc_bytes in (b"\n", b"</think>"):
            for tid in self.llm.tokenize(esc_bytes, add_bos=False, special=True):
                if int(tid) not in escape_ids:
                    escape_ids.append(int(tid))

        loop_breaker = (
            LoopBreaker(
                prompt_len=len(prompt_tokens),
                ngram_size=self.args.loop_ngram_size,
                max_period=self.args.loop_max_period,
                escape_token_ids=escape_ids,
                eos_token_id=self.llm.token_eos(),
                prior_think_tokens=prior_think_tokens,
            )
            if self.args.loop_breaker
            else None
        )

        if use_shelf_bank and self.shelf_bank.num_shelves > 0 and len(prompt_tokens) > 0:
            q_src = prompt_tokens
            if len(q_src) > 16:
                tail_txt = self.llm.detokenize(q_src[-20:]).decode("utf-8", errors="ignore")
                if "<|im_start|>assistant" in tail_txt:
                    for cut in range(1, min(20, len(q_src))):
                        if "<|im_end|>" in self.llm.detokenize(q_src[-cut:]).decode("utf-8", errors="ignore"):
                            q_src = q_src[:-cut]
                            break
            q_slice = q_src[-(self.shelf_bank.chunk_size + 16) :]
            q_tail = torch.tensor(q_slice[-self.shelf_bank.chunk_size :], dtype=torch.long, device=self.device).unsqueeze(0)
            q_lex = compute_chunk_landmarks(
                q_tail, vocab_size=self.n_vocab, d_key=self.shelf_bank.d_key, device=self.device
            )
            scores, _, ret_toks = self.shelf_bank.search(
                q_lex.unsqueeze(1), top_k=self.sidecar.top_k, gpu_chunk_transfer=True
            )
            max_sim = float(scores.max().item())
            state["top_sim"] = max_sim
            if max_sim >= self.sidecar.min_sim and ret_toks is not None:
                state["cand_flat"] = ret_toks[0, 0].reshape(-1).cpu().tolist()
                state["sim_weight"] = min(
                    1.0, (max_sim - self.sidecar.min_sim) / max(1.0 - self.sidecar.min_sim, 1e-4)
                )

        def _processor(input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
            if len(input_ids) > state["prompt_len"]:
                state["gen_ids"] = input_ids[state["prompt_len"] :].tolist()
            need_self_weights = (
                self.self_weights is not None
                and self.self_weights.enabled
                and self.self_weights.step_count > 0
            )
            h_np = None
            if state["step"] % self.shelf_bank.chunk_size == 0 or need_self_weights:
                h_np = self._get_live_hidden_state()
                if h_np is not None:
                    state["last_hidden_state"] = h_np
                    state["last_scores"] = np.array(scores, copy=True)
            if state["step"] % self.shelf_bank.chunk_size == 0 and h_np is not None:
                key = self.sidecar.project_hidden(h_np)
                if use_reasoning_bank and self.reasoning_bank is not None and self.reasoning_bank.num_entries > 0:
                    pos_s, pos_t, neg_s, neg_t = self.reasoning_bank.search(
                        key.unsqueeze(0), top_k_pos=1, top_k_neg=1
                    )
                    state["pos_tids"] = (
                        pos_t[0, 0].tolist()[:16]
                        if (pos_t is not None and pos_s is not None and float(pos_s[0, 0]) > 0.6)
                        else None
                    )
                    state["neg_tids"] = (
                        neg_t[0, 0].tolist()[:16]
                        if (neg_t is not None and neg_s is not None and float(neg_s[0, 0]) > 0.6)
                        else None
                    )

            if need_self_weights and h_np is not None:
                with torch.no_grad():
                    delta_np = self.self_weights.forward_logit_delta(h_np).detach().cpu().numpy()
                if len(delta_np) == len(scores):
                    for pid in protected_ids:
                        if 0 <= pid < len(delta_np):
                            delta_np[pid] = 0.0
                    scores += delta_np

            if state.get("pos_tids"):
                for tid in state["pos_tids"]:
                    if 0 < tid < len(scores) and tid not in protected_ids:
                        scores[tid] += 0.5
            if state.get("neg_tids"):
                for tid in state["neg_tids"]:
                    if 0 < tid < len(scores) and tid not in protected_ids:
                        scores[tid] -= 0.5

            if (
                allow_copy_bias
                and not state["in_think"]
                and not state["in_tool_call"]
                and self.sidecar.enable_copy_bias
                and state["cand_flat"] is not None
                and len(input_ids) >= 3
            ):
                cand = state["cand_flat"]
                t_prev3, t_prev2, t_prev1 = int(input_ids[-3]), int(input_ids[-2]), int(input_ids[-1])
                bonus = self.sidecar.copy_gain * state["sim_weight"]
                for j in range(2, len(cand) - 1):
                    if cand[j] == t_prev1 and cand[j - 1] == t_prev2 and cand[j - 2] == t_prev3:
                        nxt = int(cand[j + 1])
                        if 0 < nxt < len(scores) and nxt not in protected_ids:
                            scores[nxt] += bonus

            if state["step"] > 0 and len(input_ids) > 0:
                last_tok = int(input_ids[-1])
                if think_open_id is not None and last_tok == think_open_id:
                    state["in_think"] = True
                    state["think_steps"] = 0
                elif think_close_id is not None and last_tok == think_close_id:
                    state["in_think"] = False
                    if loop_breaker is not None:
                        # Do not let <think> text ban identical file paths/code emitted after </think>
                        loop_breaker.prompt_len = len(input_ids)
                if (tc_open_id is not None and last_tok == tc_open_id) or (
                    fn_open_id is not None and last_tok == fn_open_id
                ):
                    state["in_tool_call"] = True
                elif (tc_close_id is not None and last_tok == tc_close_id) or (
                    fn_close_id is not None and last_tok == fn_close_id
                ):
                    state["in_tool_call"] = False
                elif len(state["gen_ids"]) >= 2:
                    recent_tail = self.llm.detokenize(state["gen_ids"][-10:]).decode("utf-8", errors="ignore")
                    if recent_tail.endswith("<function") or recent_tail.endswith("<tool_call>"):
                        state["in_tool_call"] = True
                    elif recent_tail.endswith("</function>") or recent_tail.endswith("</tool_call>"):
                        state["in_tool_call"] = False

            if loop_breaker is not None and not state["in_tool_call"]:
                prev_breaks = loop_breaker.breaks_triggered
                scores = loop_breaker.process_numpy(input_ids, scores)
                if (
                    state["in_think"]
                    and think_close_id is not None
                    and loop_breaker.breaks_triggered > prev_breaks
                    and 0 < think_close_id < len(scores)
                ):
                    scores[think_close_id] = float(np.max(scores)) + 50.0

            if state["in_think"]:
                state["think_steps"] += 1
                if (
                    effective_max_think_tokens > 0
                    and state["think_steps"] >= effective_max_think_tokens
                    and think_close_id is not None
                    and 0 < think_close_id < len(scores)
                ):
                    scores[think_close_id] = float(np.max(scores)) + 50.0

            state["step"] += 1
            return scores

        _processor._state = state
        return _processor

    @staticmethod
    def _resolve_chat_format(
        chat_format_arg: Optional[str],
        metadata: Optional[Dict[str, Any]],
        served_model_name: str = "",
        gguf_path: str = "",
    ) -> str:
        explicit = str(chat_format_arg or "auto").strip().lower()
        if explicit in ("qwen4", "minicpm5"):
            return explicit
        meta = metadata or {}
        arch = str(meta.get("general.architecture", "") or "").strip().lower()
        has_template = bool(meta.get("tokenizer.chat_template"))
        name_hint = f"{served_model_name or ''} {gguf_path or ''}".lower()
        if arch.startswith("qwen4"):
            return "qwen4"
        if arch.startswith("qwen") and (has_template or "qwen4" in name_hint or "qwen-4" in name_hint):
            return "qwen4"
        if not arch and ("qwen4" in name_hint or "qwen-4" in name_hint):
            return "qwen4"
        return "minicpm5"

    @staticmethod
    def _extract_content(raw_content: Any) -> str:
        if raw_content is None:
            return ""
        if isinstance(raw_content, list):
            return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw_content)
        return str(raw_content)

    @staticmethod
    def _format_tool_call_minicpm5(tc: Dict[str, Any]) -> str:
        fn = tc.get("function", tc)
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        parts = [f'<function name="{name}">']
        for k, v in args.items():
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            if isinstance(v, str) and ("<" in v_str or "&" in v_str or "\n" in v_str):
                parts.append(f'<param name="{k}"><![CDATA[{v_str}]]></param>')
            else:
                parts.append(f'<param name="{k}">{v_str}</param>')
        parts.append("</function>")
        return "".join(parts)

    @staticmethod
    def _format_tool_call_qwen4(tc: Dict[str, Any]) -> str:
        fn = tc.get("function", tc)
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        parts = ["<tool_call>", f"<function={name}>"]
        for k, v in args.items():
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            parts.append(f"<parameter={k}>\n{v_str}\n</parameter>")
        parts.append("</function>")
        parts.append("</tool_call>")
        return "\n".join(parts)

    def _normalize_qwen4_messages(self, messages: list) -> List[Dict[str, Any]]:
        norm: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            content = self._extract_content(m.get("content"))
            item: Dict[str, Any] = {"role": role, "content": content}
            if role == "assistant":
                reasoning_content = m.get("reasoning_content")
                if not isinstance(reasoning_content, str):
                    reasoning_content = ""
                    if "</think>" in content:
                        reasoning_content = (
                            content.split("</think>", 1)[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                        )
                        content = content.split("</think>", 1)[1].strip()
                    elif "<think>" in content:
                        before_t, after_t = content.split("<think>", 1)
                        reasoning_content = after_t.lstrip("\n")
                        content = before_t.strip()
                item["content"] = content.strip()
                if reasoning_content.strip():
                    item["reasoning_content"] = reasoning_content.strip()
                raw_tcs = m.get("tool_calls") or []
                if raw_tcs:
                    norm_tcs = []
                    for tc in raw_tcs:
                        fn = tc.get("function", tc)
                        fn_name = fn.get("name", "")
                        fn_args = fn.get("arguments", {})
                        if isinstance(fn_args, str):
                            try:
                                parsed_args = json.loads(fn_args) if fn_args.strip() else {}
                                if isinstance(parsed_args, dict):
                                    fn_args = parsed_args
                            except Exception:
                                pass
                        norm_tcs.append(
                            {
                                "id": tc.get("id", ""),
                                "type": tc.get("type", "function"),
                                "function": {"name": fn_name, "arguments": fn_args},
                            }
                        )
                    item["tool_calls"] = norm_tcs
            elif role == "tool":
                if m.get("name"):
                    item["name"] = m["name"]
                if m.get("tool_call_id"):
                    item["tool_call_id"] = m["tool_call_id"]
            norm.append(item)
        return norm

    def _format_chat_prompt_qwen4_fallback(
        self, messages: list, tools: Optional[list] = None, skip_thinking: bool = False
    ) -> str:
        tools_block = ""
        if tools:
            tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            tools_block = (
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                f"<tools>\n{tool_lines}\n</tools>\n\n"
                "For each function call, return a function call within <tool_call></tool_call> XML tags:\n"
                "<tool_call>\n"
                "<function=example_function>\n"
                "<parameter=example_param>\n"
                "example_value\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )

        parts: List[str] = []
        has_system = any(m.get("role") == "system" for m in messages)
        attached_tools = False
        if not has_system and tools_block:
            parts.append(f"<|im_start|>system\n{tools_block}<|im_end|>")
            attached_tools = True

        i = 0
        while i < len(messages):
            m = messages[i]
            role = m.get("role", "user")
            content = self._extract_content(m.get("content"))

            if role == "system":
                if not attached_tools and tools_block:
                    if "<tool_def_sep>" in content:
                        sys_txt = content.replace("<tool_def_sep>", tools_block)
                    else:
                        sys_txt = f"{content}\n\n{tools_block}"
                else:
                    sys_txt = content
                attached_tools = True
                parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>")
                i += 1
            elif role == "assistant":
                reasoning_content = m.get("reasoning_content")
                if not isinstance(reasoning_content, str):
                    reasoning_content = ""
                    if "</think>" in content:
                        reasoning_content = (
                            content.split("</think>", 1)[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                        )
                        content = content.split("</think>", 1)[1].strip()
                    elif "<think>" in content:
                        before_t, after_t = content.split("<think>", 1)
                        reasoning_content = after_t.lstrip("\n")
                        content = before_t.strip()
                content_clean = content.strip()
                reasoning_clean = reasoning_content.strip()
                tcs = m.get("tool_calls") or []
                tc_str = "\n".join(self._format_tool_call_qwen4(tc) for tc in tcs)
                if content_clean and tc_str:
                    visible = f"{content_clean}\n{tc_str}"
                else:
                    visible = tc_str or content_clean
                think_hdr = f"<think>\n{reasoning_clean}\n</think>\n\n" if reasoning_clean else ""
                parts.append(f"<|im_start|>assistant\n{think_hdr}{visible}<|im_end|>")
                i += 1
            elif role == "tool":
                tool_resps = []
                while i < len(messages) and messages[i].get("role") == "tool":
                    tc_content = self._extract_content(messages[i].get("content"))
                    tool_resps.append(f"<tool_response>\n{tc_content}\n</tool_response>")
                    i += 1
                parts.append("<|im_start|>user\n" + "\n".join(tool_resps) + "<|im_end|>")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
                i += 1

        if skip_thinking:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n")
        return "\n".join(parts)

    def _format_chat_prompt_qwen4(
        self, messages: list, tools: Optional[list] = None, skip_thinking: bool = False
    ) -> str:
        norm_messages = self._normalize_qwen4_messages(messages)
        tpl_str = getattr(self, "_chat_template_str", None)
        if tpl_str:
            try:
                import jinja2

                env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
                env.filters["tojson"] = lambda v, **kw: json.dumps(
                    v, ensure_ascii=False, indent=kw.get("indent")
                )

                def _raise_exception(msg: str):
                    raise ValueError(msg)

                env.globals["raise_exception"] = _raise_exception
                tpl = env.from_string(tpl_str)
                rendered = tpl.render(
                    messages=norm_messages,
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=not skip_thinking,
                    bos_token="",
                    eos_token="<|im_end|>",
                )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except Exception as exc:
                if not getattr(self, "_jinja_warned", False):
                    print(
                        f"[!] Qwen4 Jinja chat_template render failed ({exc}); using Qwen4 fallback formatter.",
                        flush=True,
                    )
                    self._jinja_warned = True
        return self._format_chat_prompt_qwen4_fallback(norm_messages, tools=tools, skip_thinking=skip_thinking)

    def _format_chat_prompt(self, messages: list, tools: Optional[list] = None, skip_thinking: bool = False) -> str:
        if getattr(self, "chat_format", "minicpm5") == "qwen4":
            return self._format_chat_prompt_qwen4(messages, tools=tools, skip_thinking=skip_thinking)
        tools_block = ""
        if tools:
            tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            tools_block = (
                "# Tools\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                f"<tools>\n{tool_lines}\n</tools>\n\n"
                "Tool usage guidelines:\n"
                "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
                '- When calling a function, return an XML object within <function ... </function> using:\n'
                '<function name="function-name"><param name="param-name">param-value</param></function>\n'
                '- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: '
                '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
            )

        parts = []
        has_system = any(m.get("role") == "system" for m in messages)
        attached_tools = False
        if not has_system and tools_block:
            parts.append(f"<|im_start|>system\n{tools_block}<|im_end|>")
            attached_tools = True

        i = 0
        while i < len(messages):
            m = messages[i]
            role = m.get("role", "user")
            content = self._extract_content(m.get("content"))

            if role == "system":
                if not attached_tools and tools_block:
                    if "<tool_def_sep>" in content:
                        sys_txt = content.replace("<tool_def_sep>", tools_block)
                    else:
                        sys_txt = f"{content}\n\n{tools_block}"
                else:
                    sys_txt = content
                attached_tools = True
                parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>")
                i += 1
            elif role == "assistant":
                reasoning_content = m.get("reasoning_content")
                if not isinstance(reasoning_content, str):
                    reasoning_content = ""
                    if "</think>" in content:
                        reasoning_content = content.split("</think>", 1)[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                        content = content.split("</think>", 1)[1].strip()
                    elif "<think>" in content:
                        before_t, after_t = content.split("<think>", 1)
                        reasoning_content = after_t.lstrip("\n")
                        content = before_t.strip()
                content_clean = content.strip()
                reasoning_clean = reasoning_content.strip()
                tcs = m.get("tool_calls") or []
                tc_xml = "\n".join(self._format_tool_call_minicpm5(tc) for tc in tcs)
                if content_clean and tc_xml:
                    visible = f"{content_clean}\n{tc_xml}"
                else:
                    visible = tc_xml or content_clean
                think_hdr = f"<think>\n{reasoning_clean}\n</think>\n\n"
                parts.append(f"<|im_start|>assistant\n{think_hdr}{visible}<|im_end|>")
                i += 1
            elif role == "tool":
                tool_resps = []
                while i < len(messages) and messages[i].get("role") == "tool":
                    tc_content = self._extract_content(messages[i].get("content"))
                    tool_resps.append(f"<tool_response>\n{tc_content}\n</tool_response>")
                    i += 1
                parts.append("<|im_start|>user\n" + "\n".join(tool_resps) + "<|im_end|>")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
                i += 1

        if skip_thinking:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n")
        return "\n".join(parts)

    @staticmethod
    def _strip_cdata(val: str) -> str:
        s = val.strip()
        if s.startswith("<![![CDATA[") and s.endswith("]]>"):
            return s[11:-3]
        if s.startswith("<![CDATA[") and s.endswith("]]>"):
            return s[9:-3]
        return val

    @staticmethod
    def _build_tool_schema_map(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, str]]:
        schema_map: Dict[str, Dict[str, str]] = {}
        if not tools:
            return schema_map
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            name = fn.get("name")
            if not name:
                continue
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            prop_types: Dict[str, str] = {}
            if isinstance(props, dict):
                for p_name, p_spec in props.items():
                    if isinstance(p_spec, dict) and isinstance(p_spec.get("type"), str):
                        prop_types[p_name] = p_spec["type"]
            schema_map[name] = prop_types
        return schema_map

    @staticmethod
    def _coerce_arg_value(p_raw: str, expected_type: Optional[str]) -> Any:
        p_stripped = p_raw.strip()
        if expected_type == "string":
            return p_raw
        if expected_type == "boolean":
            if p_stripped.lower() == "true":
                return True
            if p_stripped.lower() == "false":
                return False
        if expected_type == "integer":
            try:
                return int(p_stripped)
            except Exception:
                pass
        if expected_type == "number":
            try:
                return float(p_stripped)
            except Exception:
                pass
        if p_stripped.lower() == "true":
            return True
        if p_stripped.lower() == "false":
            return False
        try:
            return json.loads(p_stripped)
        except Exception:
            return p_raw

    @classmethod
    def _parse_qwen4_tool_calls(
        cls, text: str, schema_map: Dict[str, Dict[str, str]]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        tool_calls: List[Dict[str, Any]] = []
        tc_pat = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
        param_pat = re.compile(
            r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=|</function>|</tool_call>|$))",
            re.DOTALL,
        )

        def _extract_from_inner(inner: str) -> Optional[Dict[str, Any]]:
            fn_match = re.search(r"<function=([^>\n]+)>", inner)
            if fn_match:
                fn_name = fn_match.group(1).strip()
                prop_types = schema_map.get(fn_name, {})
                args: Dict[str, Any] = {}
                for pm in param_pat.finditer(inner):
                    p_name = pm.group(1).strip()
                    p_raw = pm.group(2).strip()
                    args[p_name] = cls._coerce_arg_value(p_raw, prop_types.get(p_name))
                return {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            try:
                obj = json.loads(inner)
                fn_name = obj.get("name") or obj.get("function", {}).get("name", "")
                raw_args = obj.get("arguments")
                if raw_args is None:
                    raw_args = obj.get("function", {}).get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        parsed_args = raw_args
                else:
                    parsed_args = raw_args
                if isinstance(parsed_args, dict):
                    prop_types = schema_map.get(fn_name, {})
                    coerced_args: Dict[str, Any] = {}
                    for k, v in parsed_args.items():
                        if isinstance(v, str) and k in prop_types:
                            coerced_args[k] = cls._coerce_arg_value(v, prop_types.get(k))
                        else:
                            coerced_args[k] = v
                    args_str = json.dumps(coerced_args, ensure_ascii=False)
                else:
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                if fn_name:
                    return {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args_str},
                    }
            except Exception:
                pass
            return None

        for match in tc_pat.finditer(text):
            inner = match.group(1).strip()
            if not inner:
                continue
            tc_obj = _extract_from_inner(inner)
            if tc_obj is not None:
                tool_calls.append(tc_obj)

        if tool_calls:
            clean_text = tc_pat.sub("", text).strip()
            return clean_text, tool_calls

        bare_fn_pat = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.DOTALL)
        for match in bare_fn_pat.finditer(text):
            tc_obj = _extract_from_inner(match.group(0))
            if tc_obj is not None:
                tool_calls.append(tc_obj)

        clean_text = bare_fn_pat.sub("", text).strip() if tool_calls else text
        return clean_text, tool_calls

    @classmethod
    def _parse_minicpm5_xml_tool_calls(
        cls, text: str, schema_map: Dict[str, Dict[str, str]]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        tool_calls: List[Dict[str, Any]] = []
        fn_pat = re.compile(
            r'<function\s+name="([^"]+)"(?:\s*/>|>(.*?)(?:</function>|$))',
            re.DOTALL,
        )
        param_pat = re.compile(r'<param\s+name="([^"]+)">(.*?)</param>', re.DOTALL)
        for match in fn_pat.finditer(text):
            fn_name = match.group(1).strip()
            inner = match.group(2) or ""
            prop_types = schema_map.get(fn_name, {})
            args: Dict[str, Any] = {}
            for pm in param_pat.finditer(inner):
                p_name = pm.group(1).strip()
                p_raw = cls._strip_cdata(pm.group(2))
                args[p_name] = cls._coerce_arg_value(p_raw, prop_types.get(p_name))
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )

        if tool_calls:
            clean_text = re.sub(r"<tool_call>\s*</tool_call>", "", fn_pat.sub("", text)).strip()
            return clean_text, tool_calls
        return text, []

    @classmethod
    def _parse_tool_calls(
        cls,
        text: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        chat_format: str = "minicpm5",
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Parses MiniCPM5 XML (<function name="..."><param name="...">...</param></function>,
        self-closing <function name="..." />, or unclosed EOF <function>), Qwen4
        <tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>,
        or JSON <tool_call> blocks, coercing values against `tools` schema.
        """
        schema_map = cls._build_tool_schema_map(tools)

        if chat_format == "qwen4":
            clean_text, tool_calls = cls._parse_qwen4_tool_calls(text, schema_map)
            if tool_calls:
                return clean_text, tool_calls
            return cls._parse_minicpm5_xml_tool_calls(text, schema_map)

        # 1. Primary MiniCPM5 format: <function name="...">...</function> or <function name="..." />
        clean_text, tool_calls = cls._parse_minicpm5_xml_tool_calls(text, schema_map)
        if tool_calls:
            return clean_text, tool_calls

        # 2. Fallback: <tool_call><function=...> or JSON inside <tool_call>
        return cls._parse_qwen4_tool_calls(text, schema_map)

    @staticmethod
    def _split_reasoning_and_content(text: str, prompt_in_think: bool = False) -> Tuple[str, str]:
        if "</think>" in text:
            think_raw, visible_raw = text.split("</think>", 1)
            reasoning = think_raw.strip()
            if reasoning.startswith("<think>"):
                reasoning = reasoning[len("<think>"):].strip()
            visible = visible_raw.strip()
            return reasoning, visible
        if prompt_in_think:
            return text.strip(), ""
        if "<think>" in text:
            before_raw, after_raw = text.split("<think>", 1)
            return after_raw.strip(), before_raw.strip()
        return "", text

    @staticmethod
    def _clean_reply(text: str) -> str:
        return MiniCPM5ShelfGraftEngine._split_reasoning_and_content(text)[1]

    def _consolidate_text(self, text: str) -> int:
        cleaned = text
        for tag in (
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ):
            cleaned = cleaned.replace(tag, "")
        toks = self.llm.tokenize(cleaned.encode("utf-8", errors="ignore"), add_bos=False)
        if len(toks) < self.shelf_bank.chunk_size:
            return 0
        return self.shelf_bank.ingest_tokens(toks, overwrite_oldest=True)

    @staticmethod
    def _inject_working_memory(prompt: str, sym_hdr: str) -> str:
        if not sym_hdr or "[Working Memory:" in prompt:
            return prompt
        wrapped = f"<|im_start|>system\n<working_memory>\n{sym_hdr.strip()}\n</working_memory><|im_end|>\n"
        tool_resp_marker = "<|im_start|>user\n<tool_response>"
        tr_idx = prompt.rfind(tool_resp_marker)
        if tr_idx != -1:
            return f"{prompt[:tr_idx]}{wrapped}{prompt[tr_idx:]}"
        marker = "<|im_start|>assistant"
        idx = prompt.rfind(marker)
        if idx != -1:
            return f"{prompt[:idx]}{wrapped}{prompt[idx:]}"
        return f"{wrapped}{prompt}"

    def _find_sys_end(self, tokens: List[int], max_keep: int) -> int:
        sys_end = 0
        im_end_toks = self.llm.tokenize(b"<|im_end|>", add_bos=False, special=True)
        if im_end_toks:
            im_end_id = int(im_end_toks[0])
            reserve = min(4096, max(64, max_keep // 4))
            search_limit = min(len(tokens), max(64, max_keep - reserve))
            ends_found = 0
            for idx in range(search_limit):
                if int(tokens[idx]) == im_end_id:
                    sys_end = idx + 1
                    ends_found += 1
                    if ends_found >= 2:
                        break
        return sys_end

    def _get_or_reset_kv_state(self, ctx_ptr: Any, session_id: Optional[str]) -> ActiveKVState:
        sess_key = session_id or "__default__"
        if self._active_kv_session_id is not None and self._active_kv_session_id != sess_key:
            if self.kv_lib is not None:
                self.kv_lib.seq_rm(ctx_ptr, 0, -1, -1)
            self._kv_states[sess_key] = ActiveKVState(session_id=sess_key)
        self._active_kv_session_id = sess_key
        state = self._kv_states.setdefault(sess_key, ActiveKVState(session_id=sess_key))
        state.session_id = sess_key
        return state

    def _evict_middle_kv_chunk(
        self,
        ctx_ptr: Any,
        kv_state: ActiveKVState,
        max_keep: int,
        use_shelf_bank: bool,
        min_evict_tokens: int = 0,
    ) -> bool:
        if self.kv_lib is None:
            return False
        chunk_size = max(1, int(self.shelf_bank.chunk_size))
        evict_p0 = kv_state.sys_end
        min_tail = min(2048, max(chunk_size, max_keep // 4))
        protected_tail = min_tail + kv_state.recall_len
        hist_bound = (
            kv_state.history_len
            if kv_state.history_len > 0
            else max(0, len(kv_state.active_tokens) - evict_p0 - kv_state.recall_len)
        )
        available_middle = min(hist_bound, len(kv_state.active_tokens) - evict_p0 - protected_tail)
        if available_middle < chunk_size:
            min_tail = min(chunk_size, max(16, max_keep // 8))
            protected_tail = min_tail + kv_state.recall_len
            available_middle = min(hist_bound, len(kv_state.active_tokens) - evict_p0 - protected_tail)
            if available_middle < chunk_size:
                return False

        raw_block = max(int(getattr(self.args, "kv_evict_block", 2048) or chunk_size), int(min_evict_tokens or 0))
        aligned_block = max(chunk_size, ((raw_block + chunk_size - 1) // chunk_size) * chunk_size)
        n_chunks = min(aligned_block // chunk_size, available_middle // chunk_size)
        if n_chunks <= 0:
            return False
        block_len = n_chunks * chunk_size
        evict_p1 = evict_p0 + block_len

        t_ev0 = time.perf_counter()
        kv_block_routing = bool(
            getattr(self, "kv_block_routing", False)
            and getattr(self.kv_lib, "has_block_routing", False)
            and getattr(self.shelf_bank, "has_block_keys", False)
        )
        t_bk0 = time.perf_counter()
        bk_batch = None
        if kv_block_routing:
            bk_batch = self.kv_lib.export_block_keys(ctx_ptr, 0, evict_p0, evict_p1)
        t_bk1 = time.perf_counter()
        exported_chunks: List[Tuple[int, int, List[int], bytes, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]]]] = []
        for b_idx, offset in enumerate(range(0, block_len, chunk_size)):
            c_p0 = evict_p0 + offset
            c_p1 = c_p0 + chunk_size
            evict_toks = list(kv_state.active_tokens[c_p0:c_p1])
            kv_bytes = self.kv_lib.export_range(ctx_ptr, 0, c_p0, c_p1)
            bk = None
            if bk_batch is not None:
                bk_min, bk_max, bk_rep, b_nl, b_nh, b_dh = bk_batch
                if bk_min.ndim == 4 and b_idx < bk_min.shape[0]:
                    bk = (bk_min[b_idx], bk_max[b_idx], bk_rep[b_idx], b_nl, b_nh, b_dh)
                elif bk_min.ndim == 3:
                    bk = bk_batch if b_idx == 0 else self.kv_lib.export_block_keys(ctx_ptr, 0, c_p0, c_p1)
            exported_chunks.append((c_p0, c_p1, evict_toks, kv_bytes, bk))
        t_exp1 = time.perf_counter()

        rc = self.kv_lib.window_slide(ctx_ptr, 0, evict_p0, evict_p1)
        t_slide1 = time.perf_counter()
        if rc < -1:
            # Hybrid/recurrent or MRoPE (n_pos_per_embd > 1) models cannot shift KV positions in-place:
            # reset seq=0 and re-prefill the kept window (sys + post-evict tail) while still archiving evicted shelves.
            kept_tokens = kv_state.active_tokens[:evict_p0] + kv_state.active_tokens[evict_p1:]
            self.kv_lib.seq_rm(ctx_ptr, 0, -1, -1)
            if kept_tokens:
                self._set_embeddings(ctx_ptr, False)
                for off in range(0, len(kept_tokens), 512):
                    sub = kept_tokens[off : off + 512]
                    dec_rc = self.kv_lib.decode_tokens(
                        ctx_ptr,
                        sub,
                        start_pos=off,
                        seq_id=0,
                        n_batch=min(512, len(sub)),
                        logits_last_only=(off + len(sub) >= len(kept_tokens)),
                    )
                    if dec_rc != 0:
                        return False
            print(
                f"[KV-EVICT] window_slide unsupported (rc={rc}); reset seq=0 and re-prefilled {len(kept_tokens)} kept tokens",
                flush=True,
            )
        elif rc < 0:
            return False

        chunk_group_id = kv_state.next_chunk_group_id
        kv_state.next_chunk_group_id += 1
        sess_id = kv_state.session_id or ""

        for c_p0, c_p1, evict_toks, kv_bytes, bk in exported_chunks:
            if use_shelf_bank:
                tok_t = torch.tensor(evict_toks, dtype=torch.long).unsqueeze(0)
                key = compute_chunk_landmarks(
                    tok_t,
                    vocab_size=self.n_vocab,
                    d_key=self.shelf_bank.d_key,
                    device=torch.device("cpu"),
                )
                shelf_id = self.shelf_bank.add_shelves(
                    key,
                    tok_t,
                    overwrite_oldest=True,
                    session_id=sess_id,
                    chunk_group_id=chunk_group_id,
                )
                if bk is not None and self.shelf_bank.has_block_keys:
                    k_min, k_max, k_rep, _, _, _ = bk
                    self.shelf_bank.write_block_keys(
                        shelf_id=shelf_id,
                        k_min=k_min,
                        k_max=k_max,
                        k_rep=k_rep,
                        orig_p0=c_p0,
                    )
                self.kv_store.put(
                    shelf_id=shelf_id,
                    kv_bytes=kv_bytes,
                    orig_p0=c_p0,
                    orig_p1=c_p1,
                    n_tokens=len(evict_toks),
                    landmark_key=key[0],
                    session_id=sess_id,
                    chunk_group_id=chunk_group_id,
                )
            else:
                shelf_id = kv_state.evictions_count

            kv_state.evicted_ranges.append((shelf_id, c_p0, c_p1))
            kv_state.evictions_count += 1

        if use_shelf_bank and kv_block_routing:
            self._register_block_router_bank(ctx_ptr)
        t_end = time.perf_counter()

        del kv_state.active_tokens[evict_p0:evict_p1]
        if kv_state.history_len > 0:
            kv_state.history_len = max(0, kv_state.history_len - block_len)
        kv_state.virtual_pos_offset += block_len
        print(
            f"[KV-EVICT] block={block_len} active_after={len(kv_state.active_tokens)} "
            f"bk_ms={(t_bk1 - t_bk0)*1000:.0f} exp_ms={(t_exp1 - t_bk1)*1000:.0f} "
            f"slide_ms={(t_slide1 - t_exp1)*1000:.0f} store_ms={(t_end - t_slide1)*1000:.0f} "
            f"total_ms={(t_end - t_ev0)*1000:.0f}",
            flush=True,
        )
        return True

    def _select_recall_shelves(
        self,
        query_tokens: List[int],
        max_recall_tokens: int,
        session_id: Optional[str] = None,
        include_global: bool = True,
    ) -> List[int]:
        if self.shelf_bank.num_shelves <= 0 or max_recall_tokens <= 0 or not query_tokens:
            return []

        q_src = query_tokens
        if len(q_src) > 16:
            tail_txt = self.llm.detokenize(q_src[-24:]).decode("utf-8", errors="ignore")
            if "<|im_start|>assistant" in tail_txt:
                for cut in range(1, min(24, len(q_src))):
                    if "<|im_end|>" in self.llm.detokenize(q_src[-cut:]).decode("utf-8", errors="ignore"):
                        q_src = q_src[:-cut]
                        break
            eph_tail = self.llm.detokenize(q_src[-min(2048, len(q_src)):]).decode("utf-8", errors="ignore")
            if "[Ephemeral Turn Context" in eph_tail:
                before_eph = eph_tail.split("[Ephemeral Turn Context", 1)[0]
            else:
                before_eph = eph_tail
            before_eph = re.sub(r"\[Truncated by line window:[^\]]*\]", " ", before_eph)
            before_eph = re.sub(r"</?(?:im_start|im_end|tool_response|think|function|param)[^>]*>", " ", before_eph)
            q_tail_list = self.llm.tokenize(
                before_eph.encode("utf-8", errors="ignore"),
                add_bos=False,
                special=False,
            )[-96:]
        else:
            q_tail_list = q_src[-min(96, len(q_src)):]
        if not q_tail_list:
            q_tail_list = q_src[-min(48, len(q_src)):]
        if not q_tail_list:
            return []

        chunk_sz = max(1, int(self.shelf_bank.chunk_size))
        q_tail = torch.tensor(q_tail_list, dtype=torch.long, device=self.device).unsqueeze(0)
        q_lex = compute_chunk_landmarks(
            q_tail, vocab_size=self.n_vocab, d_key=self.shelf_bank.d_key, device=self.device
        )
        coarse_k = min(max(64, (max_recall_tokens // chunk_sz) * 2), self.shelf_bank.num_shelves)
        scores, indices, _ = self.shelf_bank.search(
            q_lex.unsqueeze(1),
            top_k=coarse_k,
            gpu_chunk_transfer=False,
            session_id=session_id,
            include_global=include_global,
        )

        q_unique = list({int(t) for t in q_tail_list if int(t) > 256})
        candidate_scores: Dict[int, Tuple[int, float]] = {}

        if indices is not None and scores is not None and indices.shape[-1] > 0:
            for r_idx, r_sim in zip(indices[0, 0].cpu().tolist(), scores[0, 0].cpu().tolist()):
                idx_i = int(r_idx)
                if 0 <= idx_i < self.shelf_bank.num_shelves:
                    candidate_scores[idx_i] = (0, float(r_sim))

        if q_unique:
            n_active = self.shelf_bank.num_shelves
            tok_mat = self.shelf_bank.tokens[:n_active]
            if not isinstance(tok_mat, torch.Tensor):
                tok_mat = torch.from_numpy(tok_mat)
            valid_rows: Optional[torch.Tensor] = None
            if session_id is not None and hasattr(self.shelf_bank, "get_session_mask"):
                sess_mask = self.shelf_bank.get_session_mask(session_id, include_global=include_global)
                valid_rows = torch.nonzero(sess_mask, as_tuple=False).squeeze(-1)
                sub_tok_mat = tok_mat[valid_rows] if valid_rows.numel() > 0 else tok_mat[:0]
            else:
                sub_tok_mat = tok_mat
            n_rows = sub_tok_mat.shape[0]
            if n_rows > 0:
                rare_q: List[int] = []
                for qt in q_unique[:64]:
                    df = int((sub_tok_mat == qt).any(dim=1).sum().item())
                    if 0 < df <= max(4, n_rows // 10):
                        rare_q.append(qt)
                if rare_q:
                    hits = torch.zeros((n_rows,), dtype=torch.int16)
                    for qt in rare_q[:32]:
                        hits += (sub_tok_mat == qt).any(dim=1).to(torch.int16)
                    top_k_ov = min(max(12, max_recall_tokens // chunk_sz), n_rows)
                    top_ov_vals, top_ov_idx = torch.topk(hits, k=top_k_ov)
                    for ov_v, ov_i in zip(top_ov_vals.tolist(), top_ov_idx.tolist()):
                        if ov_v > 0:
                            abs_idx = int(valid_rows[int(ov_i)].item()) if valid_rows is not None else int(ov_i)
                            prev_ov, prev_sim = candidate_scores.get(abs_idx, (0, 0.0))
                            candidate_scores[abs_idx] = (max(prev_ov, int(ov_v)), max(prev_sim, 0.85))

        best_shelves = sorted(
            ((ov, sim, s_idx) for s_idx, (ov, sim) in candidate_scores.items()),
            key=lambda x: (x[0], x[1]),
            reverse=True,
        )
        max_sim = best_shelves[0][1] if best_shelves else 0.0
        max_ov = best_shelves[0][0] if best_shelves else 0
        if not best_shelves or (max_ov < 2 and max_sim < 0.45):
            return []

        selected_ids: List[int] = []
        seen_idx = set()
        total_toks = 0
        for _, _, s_i in best_shelves:
            row = self.shelf_bank.tokens[s_i]
            row_toks = row.tolist() if hasattr(row, "tolist") else list(row)
            cand_txt = self.llm.detokenize(row_toks).decode("utf-8", errors="ignore")
            if (
                "Tool error:" in cand_txt
                or "invalid tool arguments" in cand_txt
                or "<runtime_metadata>" in cand_txt
                or "[Ephemeral Turn Context" in cand_txt
                or "[Progress Ledger]" in cand_txt
            ):
                continue
            if cand_txt.count("[Truncated by line window:") > 0 and len(cand_txt.strip()) < 220:
                continue
            cands = [s_i]
            if not hasattr(self.shelf_bank, "can_pair_neighbor") or self.shelf_bank.can_pair_neighbor(s_i, s_i + 1):
                cands.append(s_i + 1)
            for cand_i in cands:
                if 0 <= cand_i < self.shelf_bank.num_shelves and cand_i not in seen_idx:
                    if total_toks + chunk_sz > max_recall_tokens:
                        break
                    seen_idx.add(cand_i)
                    selected_ids.append(cand_i)
                    total_toks += chunk_sz
            if total_toks >= max_recall_tokens:
                break
        return selected_ids

    @staticmethod
    def _clean_recall_text(text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"<function\b[^>]*>.*?</function>", " ", text, flags=re.DOTALL)
        text = re.sub(r"<tool_call>.*?</tool_call>", " ", text, flags=re.DOTALL)
        text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
        text = re.sub(r"</?(?:function|tool_call|param)\b[^>]*>", " ", text)
        text = re.sub(r'\bname="[^"]*">\s*', " ", text)
        for tag in (
            "<|im_start|>assistant",
            "<|im_start|>user",
            "<|im_start|>system",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
        ):
            text = text.replace(tag, " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    def query_memory_shelves(
        self,
        session_id: Optional[str],
        query: str,
        top_k: int = 8,
        include_global: bool = False,
    ) -> Dict[str, Any]:
        """Read-only query against ExternalShelfBank without mutating active KV state."""
        if not isinstance(query, str) or not query.strip():
            return {"ok": True, "matches": [], "summary_text": ""}
        if not include_global and not session_id:
            return {"ok": True, "matches": [], "summary_text": ""}
        k = max(1, min(int(top_k), 32))

        with self.lock:
            if self.shelf_bank.num_shelves <= 0:
                return {"ok": True, "matches": [], "summary_text": ""}

            query_tokens = self.llm.tokenize(
                query.encode("utf-8", errors="ignore"),
                add_bos=False,
                special=False,
            )
            if not query_tokens:
                return {"ok": True, "matches": [], "summary_text": ""}

            effective_session_id = None if include_global else session_id
            q_tail_list = query_tokens[-min(96, len(query_tokens)):]
            q_tail = torch.tensor(q_tail_list, dtype=torch.long, device=self.device).unsqueeze(0)
            q_lex = compute_chunk_landmarks(
                q_tail, vocab_size=self.n_vocab, d_key=self.shelf_bank.d_key, device=self.device
            )
            coarse_k = min(max(64, k * 4), self.shelf_bank.num_shelves)
            scores, indices, _ = self.shelf_bank.search(
                q_lex.unsqueeze(1), top_k=coarse_k, gpu_chunk_transfer=False, session_id=effective_session_id
            )

            candidate_scores: Dict[int, Tuple[int, float]] = {}
            if indices is not None and scores is not None and indices.shape[-1] > 0:
                for r_idx, r_sim in zip(indices[0, 0].cpu().tolist(), scores[0, 0].cpu().tolist()):
                    idx_i = int(r_idx)
                    if 0 <= idx_i < self.shelf_bank.num_shelves:
                        candidate_scores[idx_i] = (0, float(r_sim))

            q_unique = list({int(t) for t in q_tail_list if int(t) > 256})
            if q_unique:
                n_active = self.shelf_bank.num_shelves
                tok_mat = self.shelf_bank.tokens[:n_active]
                if not isinstance(tok_mat, torch.Tensor):
                    tok_mat = torch.from_numpy(tok_mat)
                valid_rows: Optional[torch.Tensor] = None
                if effective_session_id is not None and hasattr(self.shelf_bank, "get_session_mask"):
                    sess_mask = self.shelf_bank.get_session_mask(effective_session_id)
                    valid_rows = torch.nonzero(sess_mask, as_tuple=False).squeeze(-1)
                    sub_tok_mat = tok_mat[valid_rows] if valid_rows.numel() > 0 else tok_mat[:0]
                else:
                    sub_tok_mat = tok_mat
                n_rows = sub_tok_mat.shape[0]
                if n_rows > 0:
                    rare_q: List[int] = []
                    for qt in q_unique[:64]:
                        df = int((sub_tok_mat == qt).any(dim=1).sum().item())
                        if 0 < df <= max(4, n_rows // 10):
                            rare_q.append(qt)
                    if rare_q:
                        hits = torch.zeros((n_rows,), dtype=torch.int16)
                        for qt in rare_q[:32]:
                            hits += (sub_tok_mat == qt).any(dim=1).to(torch.int16)
                        top_k_ov = min(max(12, k * 2), n_rows)
                        top_ov_vals, top_ov_idx = torch.topk(hits, k=top_k_ov)
                        for ov_v, ov_i in zip(top_ov_vals.tolist(), top_ov_idx.tolist()):
                            if ov_v > 0:
                                abs_idx = int(valid_rows[int(ov_i)].item()) if valid_rows is not None else int(ov_i)
                                prev_ov, prev_sim = candidate_scores.get(abs_idx, (0, 0.0))
                                candidate_scores[abs_idx] = (max(prev_ov, int(ov_v)), max(prev_sim, 0.85))

            best_shelves = sorted(
                ((ov, sim, s_idx) for s_idx, (ov, sim) in candidate_scores.items()),
                key=lambda x: (x[0], x[1]),
                reverse=True,
            )
            max_sim = best_shelves[0][1] if best_shelves else 0.0
            max_ov = best_shelves[0][0] if best_shelves else 0
            if not best_shelves or (max_ov < 2 and max_sim < 0.45):
                return {"ok": True, "matches": [], "summary_text": ""}

            matches: List[Dict[str, Any]] = []
            seen_idx = set()
            primary_count = 0
            for ov, sim, s_i in best_shelves:
                if primary_count >= k:
                    break
                row = self.shelf_bank.tokens[s_i]
                row_toks = row.tolist() if hasattr(row, "tolist") else list(row)
                cand_txt = self.llm.detokenize(row_toks).decode("utf-8", errors="ignore")
                if "Tool error:" in cand_txt or "invalid tool arguments" in cand_txt:
                    continue
                if cand_txt.count("[Truncated by line window:") > 0 and len(cand_txt.strip()) < 220:
                    continue
                if s_i in seen_idx:
                    continue
                seen_idx.add(s_i)
                primary_count += 1

                span_toks = list(row_toks)
                if not hasattr(self.shelf_bank, "can_pair_neighbor") or self.shelf_bank.can_pair_neighbor(s_i, s_i + 1):
                    if 0 <= (s_i + 1) < self.shelf_bank.num_shelves and (s_i + 1) not in seen_idx:
                        seen_idx.add(s_i + 1)
                        n_row = self.shelf_bank.tokens[s_i + 1]
                        n_toks = n_row.tolist() if hasattr(n_row, "tolist") else list(n_row)
                        span_toks.extend(n_toks)

                raw_text = self.llm.detokenize(span_toks).decode("utf-8", errors="ignore")
                clean_text = self._clean_recall_text(raw_text)
                if not clean_text:
                    continue
                sess_val = ""
                if hasattr(self.shelf_bank, "shelf_sessions") and 0 <= s_i < len(self.shelf_bank.shelf_sessions):
                    sess_val = str(self.shelf_bank.shelf_sessions[s_i])
                matches.append(
                    {
                        "shelf_idx": int(s_i),
                        "score": float(ov) + float(sim),
                        "session_id": sess_val,
                        "text": clean_text,
                    }
                )

            summary_text = "\n\n---\n\n".join(m["text"] for m in matches)
            return {
                "ok": True,
                "matches": matches,
                "summary_text": summary_text,
            }

    def _split_stable_and_ephemeral(
        self, full_toks: List[int], sys_end: int
    ) -> Tuple[List[int], List[int]]:
        """Split full_toks[sys_end:] into (stable_history_prefix, ephemeral_tail)."""
        n = len(full_toks)
        if n <= sys_end:
            return [], []

        search_start = max(sys_end, n - 8192)
        tail_region = full_toks[search_start:]
        tail_str = self.llm.detokenize(tail_region).decode("utf-8", errors="ignore")

        split_pos = n
        eph_marker = None
        for cand_marker in (
            "<|im_start|>system\n<working_memory>",
            "[Session Status]",
            "<|im_start|>system\n<runtime_metadata>",
            "[Ephemeral Turn Context",
        ):
            if cand_marker in tail_str:
                eph_marker = cand_marker
                break
        if eph_marker is not None:
            lo, hi = 0, len(tail_region)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if eph_marker in self.llm.detokenize(tail_region[:mid]).decode("utf-8", errors="ignore"):
                    hi = mid - 1
                else:
                    lo = mid
            split_pos = search_start + lo

        user_toks = self.llm.tokenize(b"<|im_start|>user", add_bos=False, special=True)
        u_len = len(user_toks) if user_toks else 0
        if u_len > 0 and len(tail_region) >= u_len:
            for idx in range(len(tail_region) - u_len, -1, -1):
                if tail_region[idx : idx + u_len] == user_toks:
                    user_split = search_start + idx
                    if user_split < split_pos:
                        split_pos = user_split
                    break

        if split_pos == n:
            asst_toks = self.llm.tokenize(b"<|im_start|>assistant", add_bos=False, special=True)
            k_len = len(asst_toks) if asst_toks else 0
            if k_len > 0 and len(tail_region) >= k_len:
                for idx in range(len(tail_region) - k_len, -1, -1):
                    if tail_region[idx : idx + k_len] == asst_toks:
                        split_pos = search_start + idx
                        break

        return full_toks[sys_end:split_pos], full_toks[split_pos:]

    def _page_recall_shelves(
        self,
        ctx_ptr: Any,
        kv_state: ActiveKVState,
        query_tokens: List[int],
        max_keep: int,
        use_shelf_bank: bool,
        ephemeral_len: int = 0,
        include_global: bool = True,
    ) -> bool:
        if self.kv_lib is None:
            return False

        sys_end = kv_state.sys_end
        old_recall_len = kv_state.recall_len
        chunk_size = max(1, int(self.shelf_bank.chunk_size))
        min_tail = min(2048, max(chunk_size, max_keep // 4))
        history_end = sys_end + (
            kv_state.history_len
            if kv_state.history_len > 0
            else max(0, len(kv_state.active_tokens) - sys_end - old_recall_len)
        )
        recall_cap = min(
            int(getattr(self.args, "kv_recall_band", 1536) or 0),
            max(0, max_keep - sys_end - max(min_tail, ephemeral_len)),
        )

        shelf_ids: List[int] = []
        sess_filter = kv_state.session_id or ""
        if use_shelf_bank and self.shelf_bank.num_shelves > 0 and recall_cap > 0:
            try:
                shelf_ids = self._select_recall_shelves(
                    query_tokens, recall_cap, session_id=sess_filter, include_global=include_global
                )
            except TypeError:
                shelf_ids = self._select_recall_shelves(query_tokens, recall_cap, session_id=sess_filter)

        if shelf_ids == kv_state.recall_shelf_ids and (old_recall_len > 0 or not shelf_ids):
            if not shelf_ids and old_recall_len == 0:
                kv_state.last_kv_hits = 0
                kv_state.last_text_fallbacks = 0
                kv_state.recall_len = 0
                kv_state.recall_shelf_ids = []
            return False

        plan: List[Tuple[int, Optional[Tuple[bytes, int, int, int]], List[int], int]] = []
        new_recall_len = 0
        for sid in shelf_ids:
            row = self.shelf_bank.tokens[sid]
            s_toks = [int(t) for t in (row.tolist() if hasattr(row, "tolist") else list(row))]
            kv_entry = self.kv_store.get(sid)
            n_tok = int(kv_entry[3]) if kv_entry is not None else len(s_toks)
            if n_tok <= 0 or new_recall_len + n_tok > recall_cap:
                continue
            plan.append((sid, kv_entry, s_toks, n_tok))
            new_recall_len += n_tok

        # Drop old recall + any trailing ephemeral tail after history_end (tail-injected recall)
        if len(kv_state.active_tokens) > history_end:
            if not self.kv_lib.seq_rm(ctx_ptr, 0, history_end, -1):
                return False
            kv_state.active_tokens = kv_state.active_tokens[:history_end]
            kv_state.recall_len = 0

        # Ensure room for new_recall_len + ephemeral_len by evicting from stable history middle
        while len(kv_state.active_tokens) + new_recall_len + ephemeral_len > max_keep:
            if not self._evict_middle_kv_chunk(ctx_ptr, kv_state, max_keep, use_shelf_bank):
                break
        avail_after = max(0, max_keep - len(kv_state.active_tokens) - ephemeral_len)
        while new_recall_len > avail_after and plan:
            _, _, _, dropped_n = plan.pop()
            new_recall_len -= dropped_n

        history_end = len(kv_state.active_tokens)
        cur_recall_dst_p0 = history_end
        recalled_toks: List[int] = []
        kv_hits = 0
        text_fallbacks = 0
        bytes_transferred = 0
        rope_shifts: List[int] = []

        can_defer_update = hasattr(self.kv_lib, "memory_update")
        need_deferred_update = False
        for sid, kv_entry, s_toks, n_tok in plan:
            used_kv = False
            if kv_entry is not None:
                raw_kv_bytes, orig_p0, _orig_p1, entry_n = kv_entry
                rope_shift = cur_recall_dst_p0 - orig_p0
                if can_defer_update:
                    imported = self.kv_lib.import_range(
                        ctx_ptr, 0, cur_recall_dst_p0, raw_kv_bytes, rope_shift, defer_update=True
                    )
                else:
                    imported = self.kv_lib.import_range(
                        ctx_ptr, 0, cur_recall_dst_p0, raw_kv_bytes, rope_shift
                    )
                if imported > 0:
                    cur_recall_dst_p0 += entry_n
                    recalled_toks.extend(s_toks[:entry_n])
                    kv_hits += 1
                    bytes_transferred += len(raw_kv_bytes)
                    rope_shifts.append(rope_shift)
                    used_kv = True
                    if can_defer_update and rope_shift != 0:
                        need_deferred_update = True
            if not used_kv:
                if need_deferred_update:
                    self.kv_lib.memory_update(ctx_ptr)
                    need_deferred_update = False
                # Decode fallback shelf tokens directly onto seq_id=0 at cur_recall_dst_p0
                # (causally valid position, no pos=0 BOS-less seq_id=1 decode).
                self._set_embeddings(ctx_ptr, False)
                rc = self.kv_lib.decode_tokens(
                    ctx_ptr,
                    s_toks,
                    start_pos=cur_recall_dst_p0,
                    seq_id=0,
                    n_batch=min(512, len(s_toks)),
                    logits_last_only=False,
                )
                if rc != 0:
                    raise RuntimeError(f"Recall text-prefill fallback failed with rc={rc}")
                cur_recall_dst_p0 += len(s_toks)
                recalled_toks.extend(s_toks)
                text_fallbacks += 1

        if need_deferred_update:
            self.kv_lib.memory_update(ctx_ptr)

        kv_state.active_tokens = kv_state.active_tokens[:history_end] + recalled_toks
        kv_state.recall_len = len(recalled_toks)
        kv_state.recall_shelf_ids = [item[0] for item in plan]
        kv_state.last_kv_hits = kv_hits
        kv_state.last_text_fallbacks = text_fallbacks
        kv_state.kv_shelves_paged += kv_hits

        if plan or old_recall_len > 0:
            print(
                f"[4M KV-RECALL] shelves={len(plan)} kv_hits={kv_hits} "
                f"text_fallbacks={text_fallbacks} bytes={bytes_transferred:,} "
                f"rope_shifts={rope_shifts[:4]}",
                flush=True,
            )
        return True

    def _decode_prefill_with_embedding_toggle(
        self,
        ctx_ptr: Any,
        kv_state: ActiveKVState,
        tokens: List[int],
        max_keep: int,
        use_shelf_bank: bool,
        need_final_embeddings: bool,
        is_history: bool = False,
    ) -> None:
        assert self.kv_lib is not None
        if not tokens:
            return
        decode_step = min(4096, max(512, max_keep // 2))
        total_toks = len(tokens)
        for offset in range(0, total_toks, decode_step):
            ev = getattr(self, "_active_cancel_event", None)
            if ev is not None and ev.is_set():
                raise _RequestCancelledError("Client disconnected / request cancelled")
            sub_chunk = tokens[offset : offset + decode_step]
            while len(kv_state.active_tokens) + len(sub_chunk) > max_keep:
                needed = len(kv_state.active_tokens) + len(sub_chunk) - max_keep
                if not self._evict_middle_kv_chunk(
                    ctx_ptr, kv_state, max_keep, use_shelf_bank, min_evict_tokens=min(16384, needed)
                ):
                    break
            is_final_chunk = (offset + len(sub_chunk)) >= total_toks
            if is_final_chunk and need_final_embeddings and len(sub_chunk) > 1:
                head_part = sub_chunk[:-1]
                tail_tok = sub_chunk[-1:]
                self._set_embeddings(ctx_ptr, False)
                rc = self.kv_lib.decode_tokens(
                    ctx_ptr,
                    head_part,
                    start_pos=len(kv_state.active_tokens),
                    seq_id=0,
                    n_batch=min(512, len(head_part)),
                    logits_last_only=False,
                )
                if rc != 0:
                    raise RuntimeError(f"Incremental llama_decode failed with rc={rc}")
                kv_state.active_tokens.extend(head_part)
                kv_state.total_decoded_tokens += len(head_part)
                if is_history:
                    kv_state.history_len += len(head_part)

                self._set_embeddings(ctx_ptr, True)
                rc = self.kv_lib.decode_tokens(
                    ctx_ptr,
                    tail_tok,
                    start_pos=len(kv_state.active_tokens),
                    seq_id=0,
                    n_batch=1,
                    logits_last_only=True,
                )
                self._set_embeddings(ctx_ptr, False)
                if rc != 0:
                    raise RuntimeError(f"Incremental llama_decode failed with rc={rc}")
                kv_state.active_tokens.extend(tail_tok)
                kv_state.total_decoded_tokens += 1
                if is_history:
                    kv_state.history_len += 1
            else:
                enable_emb = bool(is_final_chunk and need_final_embeddings and len(sub_chunk) == 1)
                self._set_embeddings(ctx_ptr, enable_emb)
                rc = self.kv_lib.decode_tokens(
                    ctx_ptr,
                    sub_chunk,
                    start_pos=len(kv_state.active_tokens),
                    seq_id=0,
                    n_batch=min(512, len(sub_chunk)),
                    logits_last_only=is_final_chunk,
                )
                if enable_emb:
                    self._set_embeddings(ctx_ptr, False)
                if rc != 0:
                    raise RuntimeError(f"Incremental llama_decode failed with rc={rc}")
                kv_state.active_tokens.extend(sub_chunk)
                kv_state.total_decoded_tokens += len(sub_chunk)
                if is_history:
                    kv_state.history_len += len(sub_chunk)

    def _full_reset_and_prefill(
        self,
        ctx_ptr: Any,
        kv_state: ActiveKVState,
        full_toks: List[int],
        sys_end: int,
        stable_history_full: List[int],
        ephemeral_tail: List[int],
        max_keep: int,
        use_shelf_bank: bool,
        need_emb: bool,
        clear_seq: bool,
        include_global: bool = True,
        recall_on_short: bool = False,
    ) -> int:
        assert self.kv_lib is not None
        if clear_seq:
            self.kv_lib.seq_rm(ctx_ptr, 0, -1, -1)
        kv_state.active_tokens = []
        kv_state.sys_end = sys_end
        kv_state.history_len = 0
        kv_state.recall_len = 0
        kv_state.recall_shelf_ids = []
        kv_state.last_kv_hits = 0
        kv_state.last_text_fallbacks = 0
        kv_state.virtual_pos_offset = 0
        kv_state.evicted_ranges.clear()
        kv_state.evictions_count = 0

        # Decode sys + stable_history_full first, then recall_band, then ephemeral_tail
        sys_and_hist = full_toks[: sys_end + len(stable_history_full)]
        self._decode_prefill_with_embedding_toggle(
            ctx_ptr,
            kv_state,
            sys_and_hist,
            max_keep,
            use_shelf_bank,
            need_final_embeddings=need_emb and not ephemeral_tail,
            is_history=False,
        )
        kv_state.history_len = max(0, len(kv_state.active_tokens) - sys_end)
        should_recall = (
            (len(full_toks) > max_keep)
            or (kv_state.virtual_pos_offset > 0)
            or (kv_state.evictions_count > 0)
            or recall_on_short
        )
        if use_shelf_bank and self.shelf_bank.num_shelves > 0 and should_recall:
            self._page_recall_shelves(
                ctx_ptr,
                kv_state,
                full_toks,
                max_keep,
                use_shelf_bank,
                ephemeral_len=len(ephemeral_tail),
                include_global=include_global,
            )
        if ephemeral_tail:
            self._decode_prefill_with_embedding_toggle(
                ctx_ptr,
                kv_state,
                ephemeral_tail,
                max_keep,
                use_shelf_bank,
                need_final_embeddings=need_emb,
                is_history=False,
            )
        elif kv_state.recall_len > 0 and len(kv_state.active_tokens) > sys_end:
            last_pos = len(kv_state.active_tokens) - 1
            if self.kv_lib.seq_rm(ctx_ptr, 0, last_pos, -1):
                last_tok = [kv_state.active_tokens.pop()]
                self._decode_prefill_with_embedding_toggle(
                    ctx_ptr,
                    kv_state,
                    last_tok,
                    max_keep,
                    use_shelf_bank,
                    need_final_embeddings=need_emb,
                    is_history=False,
                )
        return len(full_toks)

    def _prepare_kv_for_prompt(
        self,
        ctx_ptr: Any,
        kv_state: ActiveKVState,
        full_toks: List[int],
        max_keep: int,
        use_shelf_bank: bool,
        include_global: bool = True,
        recall_on_short: bool = False,
    ) -> Tuple[int, int]:
        assert self.kv_lib is not None
        t_prep0 = time.perf_counter()
        sys_end = self._find_sys_end(full_toks, max_keep)
        self._configure_block_routing(ctx_ptr, sys_end=sys_end)
        stable_history_full, ephemeral_tail = self._split_stable_and_ephemeral(full_toks, sys_end)
        need_emb = (getattr(self, "sidecar", None) is not None) or (
            getattr(self, "self_weights", None) is not None and self.self_weights.enabled
        )

        miss_reason = "ok"
        if not kv_state.active_tokens:
            miss_reason = "empty_active"
        elif kv_state.sys_end != sys_end:
            miss_reason = f"sys_end({kv_state.sys_end}!={sys_end})"
        elif len(full_toks) < sys_end:
            miss_reason = f"len<sys_end({len(full_toks)}<{sys_end})"
        elif full_toks[:sys_end] != kv_state.active_tokens[:sys_end]:
            diff_i = next((i for i in range(sys_end) if full_toks[i] != kv_state.active_tokens[i]), -1)
            miss_reason = f"sys_tok_diff@{diff_i}"
        elif kv_state.virtual_pos_offset > len(stable_history_full):
            miss_reason = f"v_off>stable({kv_state.virtual_pos_offset}>{len(stable_history_full)})"

        prefix_matched = miss_reason == "ok"

        total_delta_decoded = 0
        if not prefix_matched:
            total_delta_decoded = self._full_reset_and_prefill(
                ctx_ptr,
                kv_state,
                full_toks,
                sys_end,
                stable_history_full,
                ephemeral_tail,
                max_keep,
                use_shelf_bank,
                need_emb,
                clear_seq=bool(kv_state.active_tokens),
                include_global=include_global,
                recall_on_short=recall_on_short,
            )
        else:
            hist_in_kv = kv_state.active_tokens[sys_end : sys_end + kv_state.history_len]
            hist_in_full = stable_history_full[kv_state.virtual_pos_offset :]
            lcp_hist = 0
            limit_hist = min(len(hist_in_kv), len(hist_in_full))
            while lcp_hist < limit_hist and hist_in_kv[lcp_hist] == hist_in_full[lcp_hist]:
                lcp_hist += 1

            need_full_reset = False
            delta_history = hist_in_full[lcp_hist:]
            if lcp_hist < kv_state.history_len or delta_history:
                keep_hist_end = sys_end + lcp_hist
                if keep_hist_end < len(kv_state.active_tokens):
                    if not self.kv_lib.seq_rm(ctx_ptr, 0, keep_hist_end, -1):
                        need_full_reset = True
                    else:
                        kv_state.active_tokens = kv_state.active_tokens[:keep_hist_end]
                if not need_full_reset:
                    kv_state.history_len = lcp_hist
                    kv_state.recall_len = 0
                    kv_state.recall_shelf_ids = []

                    if delta_history:
                        self._decode_prefill_with_embedding_toggle(
                            ctx_ptr,
                            kv_state,
                            delta_history,
                            max_keep,
                            use_shelf_bank,
                            need_final_embeddings=need_emb and not ephemeral_tail,
                            is_history=True,
                        )
                        total_delta_decoded += len(delta_history)

            if not need_full_reset:
                # Page recall shelves at the tail (after stable_history_prefix, before ephemeral_tail)
                should_recall = (
                    (len(full_toks) > max_keep)
                    or (kv_state.virtual_pos_offset > 0)
                    or (kv_state.evictions_count > 0)
                    or recall_on_short
                )
                if (
                    not (use_shelf_bank and self.shelf_bank.num_shelves > 0)
                    or (kv_state.recall_len == 0 and not should_recall)
                ):
                    recall_changed = False
                else:
                    recall_changed = self._page_recall_shelves(
                        ctx_ptr,
                        kv_state,
                        full_toks,
                        max_keep,
                        use_shelf_bank,
                        ephemeral_len=len(ephemeral_tail),
                        include_global=include_global,
                    )

                eph_start = sys_end + kv_state.history_len + kv_state.recall_len
                eph_in_kv = kv_state.active_tokens[eph_start:]
                lcp_eph = 0
                if not recall_changed:
                    limit_eph = min(len(eph_in_kv), len(ephemeral_tail))
                    while lcp_eph < limit_eph and eph_in_kv[lcp_eph] == ephemeral_tail[lcp_eph]:
                        lcp_eph += 1

                keep_eph_end = eph_start + lcp_eph
                if keep_eph_end < len(kv_state.active_tokens):
                    if not self.kv_lib.seq_rm(ctx_ptr, 0, keep_eph_end, -1):
                        need_full_reset = True
                    else:
                        kv_state.active_tokens = kv_state.active_tokens[:keep_eph_end]

            if not need_full_reset:
                delta_eph = ephemeral_tail[lcp_eph:]
                if delta_eph:
                    self._decode_prefill_with_embedding_toggle(
                        ctx_ptr,
                        kv_state,
                        delta_eph,
                        max_keep,
                        use_shelf_bank,
                        need_final_embeddings=need_emb,
                        is_history=False,
                    )
                    total_delta_decoded += len(delta_eph)
                elif recall_changed and len(kv_state.active_tokens) > sys_end:
                    # Re-decode final token so live logits/embeddings are fresh after recall change
                    last_pos = len(kv_state.active_tokens) - 1
                    if not self.kv_lib.seq_rm(ctx_ptr, 0, last_pos, -1):
                        need_full_reset = True
                    else:
                        last_tok = [kv_state.active_tokens.pop()]
                        if not ephemeral_tail and kv_state.recall_len == 0 and kv_state.history_len > 0:
                            kv_state.history_len -= 1
                            is_hist_last = True
                        else:
                            is_hist_last = False
                        self._decode_prefill_with_embedding_toggle(
                            ctx_ptr,
                            kv_state,
                            last_tok,
                            max_keep,
                            use_shelf_bank,
                            need_final_embeddings=need_emb,
                            is_history=is_hist_last,
                        )
                        total_delta_decoded += 1

            if need_full_reset:
                print(
                    "[KV-PREP] partial seq_rm rejected (hybrid/recurrent state); resetting seq=0 for full prefill",
                    flush=True,
                )
                total_delta_decoded = self._full_reset_and_prefill(
                    ctx_ptr,
                    kv_state,
                    full_toks,
                    sys_end,
                    stable_history_full,
                    ephemeral_tail,
                    max_keep,
                    use_shelf_bank,
                    need_emb,
                    clear_seq=True,
                    include_global=include_global,
                    recall_on_short=recall_on_short,
                )

        kv_state.last_delta_decoded = total_delta_decoded
        print(
            f"[KV-PREP] sess={kv_state.session_id} full={len(full_toks)} sys={sys_end} "
            f"stable={len(stable_history_full)} eph={len(ephemeral_tail)} "
            f"match={prefix_matched}({miss_reason}) delta={total_delta_decoded} "
            f"active={len(kv_state.active_tokens)} v_off={kv_state.virtual_pos_offset} "
            f"ms={(time.perf_counter() - t_prep0)*1000:.0f}",
            flush=True,
        )
        return total_delta_decoded, kv_state.virtual_pos_offset

    def _get_live_logits(self, ctx_ptr: Any) -> np.ndarray:
        ptr = llama_cpp.llama_get_logits_ith(ctx_ptr, -1)
        if not ptr:
            raise RuntimeError("llama_get_logits_ith returned NULL")
        arr = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)),
            shape=(self.n_vocab,),
        )
        return arr.copy()

    @staticmethod
    def _apply_repeat_penalty(
        scores: np.ndarray,
        recent_tokens: List[int],
        repeat_penalty: float,
    ) -> np.ndarray:
        if repeat_penalty == 1.0 or not recent_tokens:
            return scores
        for tok in set(recent_tokens[-64:]):
            if 0 <= tok < len(scores):
                if scores[tok] > 0:
                    scores[tok] /= repeat_penalty
                else:
                    scores[tok] *= repeat_penalty
        return scores

    @staticmethod
    def _sample_next_token(
        scores: np.ndarray,
        temperature: float,
        top_p: float,
    ) -> int:
        if temperature <= 0.0:
            return int(np.argmax(scores))
        scaled = scores.astype(np.float64) / float(temperature)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        prob_sum = float(np.sum(probs))
        if not np.isfinite(prob_sum) or prob_sum <= 0.0:
            return int(np.argmax(scores))
        probs /= prob_sum
        if 0.0 < top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cum = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cum, top_p, side="right")) + 1
            keep_idx = sorted_idx[: max(1, cutoff)]
            mask = np.zeros_like(probs)
            mask[keep_idx] = probs[keep_idx]
            mask_sum = float(np.sum(mask))
            if mask_sum > 0.0:
                probs = mask / mask_sum
        return int(np.random.choice(len(probs), p=probs))

    def _iter_incremental_tokens(
        self,
        ctx_ptr: Any,
        kv_state: ActiveKVState,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stops: List[str],
        last_lp: Any,
        max_keep: int,
        use_shelf_bank: bool,
        cancel_event: Optional[threading.Event] = None,
    ):
        assert self.kv_lib is not None
        eos_id = int(self.llm.token_eos())
        input_ids_buf = list(kv_state.active_tokens)
        gen_ids: List[int] = []
        finish_reason = "length" if max_tokens > 0 else "stop"
        prompt_tail_3 = list(input_ids_buf[-3:])
        lp_state = getattr(last_lp, "_state", None)
        if lp_state is not None:
            lp_state["prompt_len"] = len(prompt_tail_3)
        chunk_sz = max(1, int(self.shelf_bank.chunk_size))
        self_weights_active = (
            getattr(self, "self_weights", None) is not None
            and self.self_weights.enabled
            and self.self_weights.step_count > 0
        )

        for step in range(max_tokens):
            if cancel_event is not None and cancel_event.is_set():
                finish_reason = "stop"
                break

            scores = self._get_live_logits(ctx_ptr)
            scores = self._apply_repeat_penalty(
                scores, input_ids_buf, float(self.args.repeat_penalty)
            )
            lp_window = np.asarray(prompt_tail_3 + gen_ids, dtype=np.int32)
            scores = last_lp(lp_window, scores)
            next_tok = self._sample_next_token(scores, temperature, top_p)

            if next_tok == eos_id:
                finish_reason = "stop"
                break

            input_ids_buf.append(next_tok)
            gen_ids.append(next_tok)
            piece = self.llm.detokenize([next_tok], special=True).decode("utf-8", errors="ignore")

            hit_stop = False
            if stops:
                tail_check = self.llm.detokenize(gen_ids[-min(16, len(gen_ids)):], special=True).decode(
                    "utf-8", errors="ignore"
                )
                for st in stops:
                    if st and st in tail_check:
                        if st in piece:
                            piece = piece.split(st, 1)[0]
                        hit_stop = True
                        break

            yield piece, next_tok, None

            if hit_stop:
                finish_reason = "stop"
                break

            if step + 1 < max_tokens:
                if len(kv_state.active_tokens) >= max_keep:
                    self._evict_middle_kv_chunk(ctx_ptr, kv_state, max_keep, use_shelf_bank)
                need_emb = self_weights_active or ((step + 1) % chunk_sz == 0)
                if need_emb:
                    self._set_embeddings(ctx_ptr, True)
                rc = self.kv_lib.decode_tokens(
                    ctx_ptr,
                    [next_tok],
                    start_pos=len(kv_state.active_tokens),
                    seq_id=0,
                    n_batch=1,
                    logits_last_only=True,
                )
                if need_emb:
                    self._set_embeddings(ctx_ptr, False)
                if rc != 0:
                    raise RuntimeError(f"Incremental decode of generated token failed with rc={rc}")
                kv_state.active_tokens.append(next_tok)
                kv_state.total_decoded_tokens += 1

        yield "", None, finish_reason

    def generate_text(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: Any = None,
        use_shelf_bank: bool = True,
        use_reasoning_bank: bool = True,
        consolidate: bool = False,
        session_id: Optional[str] = None,
        max_think_tokens_override: Optional[int] = None,
        include_global: bool = True,
        recall_on_short: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            sess = self.sessions.setdefault(session_id, {"sym": SymbolicWorkingMemory()}) if session_id else None
            if sess is not None:
                sym = sess.setdefault("sym", SymbolicWorkingMemory())
                sym.extract_and_pin(prompt)
                prompt = self._inject_working_memory(prompt, sym.format_block())
            full_toks = self.llm.tokenize(prompt.encode("utf-8", errors="ignore"), add_bos=True, special=True)
            total_prompt_toks = len(full_toks)

            stops = [stop] if isinstance(stop, str) else ([str(s) for s in stop if s] if stop else [])
            default_stops = (
                ("<|im_end|>", "<|endoftext|>", "</s>")
                if getattr(self, "chat_format", "minicpm5") == "qwen4"
                else ("<|im_end|>", "</s>")
            )
            for st in default_stops:
                if st not in stops:
                    stops.append(st)

            last_lp = None
            if self._use_kv_paging():
                ctx_ptr = self.llm._ctx.ctx
                headroom = min(8192, max(2048, self.max_active_tokens // 4))
                max_keep = max(512, self.max_active_tokens - headroom)
                kv_state = self._get_or_reset_kv_state(ctx_ptr, session_id)
                _, spilled_toks = self._prepare_kv_for_prompt(
                    ctx_ptr,
                    kv_state,
                    full_toks,
                    max_keep,
                    use_shelf_bank,
                    include_global=include_global,
                    recall_on_short=recall_on_short,
                )
                last_lp = self._build_logits_processor(
                    kv_state.active_tokens,
                    use_shelf_bank,
                    use_reasoning_bank,
                    max_think_tokens_override=max_think_tokens_override,
                )
                gen_ids: List[int] = []
                finish_reason = "stop"
                for _, tok_id, fin in self._iter_incremental_tokens(
                    ctx_ptr=ctx_ptr,
                    kv_state=kv_state,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stops=stops,
                    last_lp=last_lp,
                    max_keep=max_keep,
                    use_shelf_bank=use_shelf_bank,
                ):
                    if tok_id is not None:
                        gen_ids.append(tok_id)
                    if fin is not None:
                        finish_reason = fin
                raw_text = self.llm.detokenize(gen_ids, special=True).decode("utf-8", errors="ignore")
                for st in stops:
                    if st and st in raw_text:
                        raw_text = raw_text.split(st, 1)[0]
                comp_toks = len(gen_ids)
                active_toks_len = len(kv_state.active_tokens)
            else:
                active_toks, spill_ctx, total_prompt_toks, spilled_toks = self._split_virtual_context(
                    full_toks, use_shelf_bank
                )

                def _call():
                    nonlocal last_lp
                    last_lp = self._build_logits_processor(
                        active_toks,
                        use_shelf_bank,
                        use_reasoning_bank,
                        max_think_tokens_override=max_think_tokens_override,
                    )
                    return self.llm.create_completion(
                        prompt=active_toks,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        repeat_penalty=self.args.repeat_penalty,
                        stop=stops,
                        logits_processor=llama_cpp.LogitsProcessorList([last_lp]),
                    )

                if spill_ctx is not None:
                    try:
                        out = _call()
                    finally:
                        spill_ctx.__exit__(None, None, None)
                else:
                    out = _call()

                if last_lp is not None and last_lp._state["gen_ids"]:
                    raw_text = self.llm.detokenize(last_lp._state["gen_ids"], special=True).decode("utf-8", errors="ignore")
                    for st in stops:
                        if st and st in raw_text:
                            raw_text = raw_text.split(st, 1)[0]
                else:
                    raw_text = out["choices"][0]["text"]
                finish_reason = out["choices"][0].get("finish_reason", "stop") or "stop"
                comp_toks = int(out["usage"]["completion_tokens"])
                active_toks_len = len(active_toks)

            reasoning_content, reply = self._split_reasoning_and_content(
                raw_text, prompt_in_think=prompt.endswith("<think>\n")
            )

            if sess is not None:
                sess["last_text"] = f"{prompt}\n{reply}"
                sess["last_reply"] = reply
                sess["last_state_key"] = self.sidecar.last_state_key
                if last_lp is not None:
                    sess["last_hidden_state"] = last_lp._state.get("last_hidden_state")
                    sess["last_scores"] = last_lp._state.get("last_scores")

            added_shelves = 0
            if consolidate and use_shelf_bank and reply:
                added_shelves = self._consolidate_text(reply)

            kv_shelves_paged = 0
            recall_len = 0
            recall_shelves = 0
            last_kv_hits = 0
            last_text_fallbacks = 0
            if self._use_kv_paging():
                kv_state_cur = self._kv_states.get(session_id or "__default__")
                if kv_state_cur is not None:
                    kv_shelves_paged = int(kv_state_cur.kv_shelves_paged)
                    recall_len = int(kv_state_cur.recall_len)
                    recall_shelves = len(kv_state_cur.recall_shelf_ids)
                    last_kv_hits = int(kv_state_cur.last_kv_hits)
                    last_text_fallbacks = int(kv_state_cur.last_text_fallbacks)

            return {
                "text": reply,
                "reasoning_content": reasoning_content,
                "finish_reason": finish_reason,
                "prompt_tokens": total_prompt_toks,
                "active_tokens": active_toks_len,
                "spilled_tokens": spilled_toks,
                "completion_tokens": comp_toks,
                "shelves_added": added_shelves,
                "active_shelves": self.shelf_bank.num_shelves,
                "kv_shelves_paged": kv_shelves_paged,
                "recall_len": recall_len,
                "recall_shelves": recall_shelves,
                "last_kv_hits": last_kv_hits,
                "last_text_fallbacks": last_text_fallbacks,
            }

    def stream_generate_text(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: Any = None,
        use_shelf_bank: bool = True,
        use_reasoning_bank: bool = True,
        consolidate: bool = False,
        session_id: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        cancel_event: Optional[threading.Event] = None,
        max_think_tokens_override: Optional[int] = None,
        include_global: bool = True,
        recall_on_short: bool = False,
    ):
        with self.lock:
            sess = self.sessions.setdefault(session_id, {"sym": SymbolicWorkingMemory()}) if session_id else None
            if sess is not None:
                sym = sess.setdefault("sym", SymbolicWorkingMemory())
                sym.extract_and_pin(prompt)
                prompt = self._inject_working_memory(prompt, sym.format_block())
            full_toks = self.llm.tokenize(prompt.encode("utf-8", errors="ignore"), add_bos=True, special=True)
            total_prompt_toks = len(full_toks)

            stops = [stop] if isinstance(stop, str) else ([str(s) for s in stop if s] if stop else [])
            default_stops = (
                ("<|im_end|>", "<|endoftext|>", "</s>")
                if getattr(self, "chat_format", "minicpm5") == "qwen4"
                else ("<|im_end|>", "</s>")
            )
            for st in default_stops:
                if st not in stops:
                    stops.append(st)

            last_lp = None
            use_kv_paging = self._use_kv_paging()
            if not use_kv_paging:
                active_toks, spill_ctx, total_prompt_toks, _ = self._split_virtual_context(full_toks, use_shelf_bank)
            else:
                active_toks = []
                spill_ctx = None

            def _iter():
                nonlocal last_lp
                last_lp = self._build_logits_processor(
                    active_toks,
                    use_shelf_bank,
                    use_reasoning_bank,
                    allow_copy_bias=not bool(tools),
                    max_think_tokens_override=max_think_tokens_override,
                )
                kwargs: Dict[str, Any] = {
                    "prompt": active_toks,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "repeat_penalty": self.args.repeat_penalty,
                    "stop": stops,
                    "logits_processor": llama_cpp.LogitsProcessorList([last_lp]),
                    "stream": True,
                }
                if cancel_event is not None and hasattr(llama_cpp, "StoppingCriteriaList"):
                    kwargs["stopping_criteria"] = llama_cpp.StoppingCriteriaList(
                        [lambda _input_ids, _scores: cancel_event.is_set()]
                    )
                return self.llm.create_completion(**kwargs)

            acc = ""
            comp_toks = 0
            detok_pos = 0
            finish_reason = "stop"
            in_think = prompt.endswith("<think>\n")
            in_tool_call = False
            tool_end_tag = "</function>"
            pending = ""
            tool_buf = ""

            def _consume_piece(piece: str):
                nonlocal in_think, in_tool_call, tool_end_tag, pending, tool_buf
                out_chunks: List[Any] = []
                if in_think:
                    pending += piece
                    if "</think>" in pending:
                        think_part, after_think = pending.split("</think>", 1)
                        if think_part:
                            out_chunks.append({"_reasoning": think_part})
                        in_think = False
                        pending = ""
                        after_think = after_think.lstrip("\n")
                        if after_think:
                            out_chunks.extend(_consume_piece(after_think))
                    else:
                        fn_idx = pending.find("<function ")
                        tc_idx = pending.find("<tool_call>")
                        xml_idx = fn_idx if fn_idx != -1 and (tc_idx == -1 or fn_idx < tc_idx) else tc_idx
                        if xml_idx != -1:
                            before_xml = pending[:xml_idx]
                            after_xml = pending[xml_idx:]
                            if before_xml:
                                out_chunks.append({"_reasoning": before_xml})
                            in_think = False
                            pending = ""
                            out_chunks.extend(_consume_piece(after_xml))
                        elif "<" not in pending[-14:]:
                            if pending:
                                out_chunks.append({"_reasoning": pending})
                            pending = ""
                    return out_chunks

                if in_tool_call:
                    tool_buf += piece
                    if tool_end_tag in tool_buf:
                        _, after_tc = tool_buf.split(tool_end_tag, 1)
                        in_tool_call = False
                        tool_buf = ""
                        if after_tc:
                            out_chunks.extend(_consume_piece(after_tc))
                    return out_chunks

                pending += piece
                think_idx = pending.find("<think>")
                fn_idx = pending.find("<function ")
                tc_idx = pending.find("<tool_call>")
                candidates: List[Tuple[int, str, Optional[str]]] = []
                if think_idx != -1:
                    candidates.append((think_idx, "<think>", None))
                if fn_idx != -1:
                    candidates.append((fn_idx, "<function ", "</function>"))
                if tc_idx != -1:
                    candidates.append((tc_idx, "<tool_call>", "</tool_call>"))

                if candidates:
                    open_idx, open_tag, end_tag = min(candidates, key=lambda x: x[0])
                    before = pending[:open_idx]
                    after_open = pending[open_idx:]
                    if before:
                        out_chunks.append(before)
                    pending = ""
                    if open_tag == "<think>":
                        in_think = True
                        after_think_open = after_open[len("<think>"):]
                        if after_think_open.startswith("\n"):
                            after_think_open = after_think_open[1:]
                        if after_think_open:
                            out_chunks.extend(_consume_piece(after_think_open))
                    else:
                        in_tool_call = True
                        tool_end_tag = end_tag or "</function>"
                        tool_buf = after_open
                        if tool_end_tag in tool_buf:
                            _, after_tc = tool_buf.split(tool_end_tag, 1)
                            in_tool_call = False
                            tool_buf = ""
                            if after_tc:
                                out_chunks.extend(_consume_piece(after_tc))
                elif "<" not in pending[-14:]:
                    out_chunks.append(pending)
                    pending = ""
                return out_chunks

            if use_kv_paging:
                ctx_ptr = self.llm._ctx.ctx
                headroom = min(8192, max(2048, self.max_active_tokens // 4))
                max_keep = max(512, self.max_active_tokens - headroom)
                kv_state = self._get_or_reset_kv_state(ctx_ptr, session_id)
                self._active_cancel_event = cancel_event
                try:
                    self._prepare_kv_for_prompt(
                        ctx_ptr,
                        kv_state,
                        full_toks,
                        max_keep,
                        use_shelf_bank,
                        include_global=include_global,
                        recall_on_short=recall_on_short,
                    )
                except _RequestCancelledError:
                    return
                finally:
                    self._active_cancel_event = None
                last_lp = self._build_logits_processor(
                    kv_state.active_tokens,
                    use_shelf_bank,
                    use_reasoning_bank,
                    allow_copy_bias=not bool(tools),
                    prior_think_tokens=sess.get("last_think_ids") if sess is not None else None,
                    max_think_tokens_override=max_think_tokens_override,
                )
                for piece, tok_id, fin in self._iter_incremental_tokens(
                    ctx_ptr=ctx_ptr,
                    kv_state=kv_state,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stops=stops,
                    last_lp=last_lp,
                    max_keep=max_keep,
                    use_shelf_bank=use_shelf_bank,
                    cancel_event=cancel_event,
                ):
                    if tok_id is not None:
                        comp_toks += 1
                    if piece:
                        acc += piece
                        for c_out in _consume_piece(piece):
                            yield c_out
                    if fin is not None:
                        finish_reason = fin
            else:
                try:
                    for chunk in _iter():
                        piece = ""
                        if last_lp is not None:
                            if len(last_lp._state["gen_ids"]) > detok_pos:
                                new_ids = last_lp._state["gen_ids"][detok_pos:]
                                detok_pos = len(last_lp._state["gen_ids"])
                                piece = self.llm.detokenize(new_ids, special=True).decode("utf-8", errors="ignore")
                        elif chunk["choices"][0]["text"]:
                            piece = chunk["choices"][0]["text"]
                        for st in stops:
                            if st and st in piece:
                                piece = piece.split(st, 1)[0]
                        if piece:
                            acc += piece
                            comp_toks += 1
                            for c_out in _consume_piece(piece):
                                yield c_out
                        if chunk["choices"][0].get("finish_reason"):
                            finish_reason = chunk["choices"][0]["finish_reason"]
                finally:
                    if spill_ctx is not None:
                        spill_ctx.__exit__(None, None, None)

                if last_lp is not None and len(last_lp._state["gen_ids"]) > detok_pos:
                    tail_ids = last_lp._state["gen_ids"][detok_pos:]
                    tail_piece = self.llm.detokenize(tail_ids, special=True).decode("utf-8", errors="ignore")
                    for st in stops:
                        if st and st in tail_piece:
                            tail_piece = tail_piece.split(st, 1)[0]
                    if tail_piece:
                        acc += tail_piece
                        comp_toks += 1
                        for c_out in _consume_piece(tail_piece):
                            yield c_out

            if pending:
                if in_think:
                    yield {"_reasoning": pending}
                else:
                    yield pending

            _, tool_calls = self._parse_tool_calls(
                acc, tools=tools, chat_format=getattr(self, "chat_format", "minicpm5")
            )
            if tool_calls:
                finish_reason = "tool_calls"
                print(f"[TOOL_CALL stream] {tool_calls}", flush=True)
            elif in_tool_call and tool_buf:
                yield tool_buf

            if sess is not None:
                sess["last_text"] = f"{prompt}\n{acc}"
                sess["last_reply"] = self._clean_reply(acc)
                sess["last_state_key"] = self.sidecar.last_state_key
                if "</think>" in acc:
                    think_part = acc.split("</think>", 1)[0]
                    if think_part:
                        sess["last_think_ids"] = self.llm.tokenize(
                            think_part.encode("utf-8", errors="ignore"),
                            add_bos=False,
                            special=False,
                        )[-2048:]
                if last_lp is not None:
                    sess["last_hidden_state"] = last_lp._state.get("last_hidden_state")
                    sess["last_scores"] = last_lp._state.get("last_scores")

            if consolidate and use_shelf_bank and not tool_calls:
                clean_reply = self._clean_reply(acc)
                if clean_reply:
                    self._consolidate_text(clean_reply)

            kv_shelves_paged = 0
            if use_kv_paging:
                kv_state_cur = self._kv_states.get(session_id or "__default__")
                if kv_state_cur is not None:
                    kv_shelves_paged = int(kv_state_cur.kv_shelves_paged)

            yield {
                "_done": True,
                "finish_reason": finish_reason,
                "tool_calls": tool_calls,
                "prompt_tokens": total_prompt_toks,
                "completion_tokens": comp_toks,
                "kv_shelves_paged": kv_shelves_paged,
            }

    def ingest_text(self, text: str) -> int:
        with self.lock:
            toks = self.llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False)
            return self.shelf_bank.ingest_tokens(toks, overwrite_oldest=True)

    def verify_last_turn(self, session_id: str, polarity: int, correction: str = "") -> Dict[str, Any]:
        if self.reasoning_bank is None:
            raise RuntimeError("ReasoningBank not configured (pass --reasoning_bank).")
        with self.lock:
            sess = self.sessions.get(session_id)
            if not sess or sess.get("last_state_key") is None:
                raise ValueError(f"No prior turn found for session_id='{session_id}'.")
            base_reply = (sess.get("last_reply") or sess.get("last_text") or "").strip()
            if polarity < 0:
                text = f"{base_reply}\nFIX: {correction}".strip() if correction else base_reply
            else:
                text = base_reply or sess.get("last_text", "")
            toks = self.llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False)
            idx = self.reasoning_bank.add_entry(sess["last_state_key"], toks, polarity=polarity, score=1.0)
            return {
                "entry_idx": idx,
                "total_entries": self.reasoning_bank.num_entries,
                "positive": self.reasoning_bank.num_positive,
                "negative": self.reasoning_bank.num_negative,
            }

    def save_banks(self) -> Dict[str, Any]:
        with self.lock:
            saved = {}
            if self.args.shelf_bank:
                self.shelf_bank.save(self.args.shelf_bank)
                saved["shelf_bank"] = self.args.shelf_bank
                saved["active_shelves"] = self.shelf_bank.num_shelves
            if self.reasoning_bank is not None and self.args.reasoning_bank:
                self.reasoning_bank.save(self.args.reasoning_bank)
                saved["reasoning_bank"] = self.args.reasoning_bank
                saved["reasoning_entries"] = self.reasoning_bank.num_entries
            return saved

    def weights_status(self) -> Dict[str, Any]:
        if self.self_weights is None:
            return {
                "enabled": False,
                "configured": False,
                "error": "SelfModifyingWeightLayer not configured (pass --self_weights).",
            }
        with self.lock:
            st = self.self_weights.status()
            st["configured"] = True
            return st

    def train_weights_step(
        self,
        session_id: Optional[str] = None,
        prompt: Optional[str] = None,
        target_text: Optional[str] = None,
        correction: Optional[str] = None,
        learning_rate: Optional[float] = None,
        steps: int = 1,
        kl_weight: Optional[float] = None,
        l2_weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self.self_weights is None:
            raise RuntimeError("SelfModifyingWeightLayer not configured (pass --self_weights).")
        target = correction if correction is not None and str(correction).strip() else target_text
        if target is None or not str(target).strip():
            raise ValueError("Either 'target_text' or 'correction' is required.")

        with self.lock:
            target_toks = self.llm.tokenize(str(target).encode("utf-8", errors="ignore"), add_bos=False, special=True)
            if not target_toks:
                raise ValueError("Target text tokenized to 0 tokens.")
            target_token_id = int(target_toks[0])

            h_np = None
            scores_base = None
            if prompt is not None and str(prompt).strip():
                p_toks = self.llm.tokenize(str(prompt).encode("utf-8", errors="ignore"), add_bos=True, special=True)
                if len(p_toks) >= self.max_active_tokens:
                    p_toks = p_toks[-(self.max_active_tokens - 1) :]
                if not p_toks:
                    raise ValueError("Prompt tokenized to 0 tokens.")
                self.llm.reset()
                self._kv_states.clear()
                self._active_kv_session_id = None
                ctx_ptr = self.llm._ctx.ctx if hasattr(self.llm, "_ctx") and hasattr(self.llm._ctx, "ctx") else None
                if ctx_ptr is not None and len(p_toks) > 1:
                    self._set_embeddings(ctx_ptr, False)
                    self.llm.eval(p_toks[:-1])
                    self._set_embeddings(ctx_ptr, True)
                    self.llm.eval(p_toks[-1:])
                    self._set_embeddings(ctx_ptr, False)
                else:
                    if ctx_ptr is not None:
                        self._set_embeddings(ctx_ptr, True)
                    self.llm.eval(p_toks)
                    if ctx_ptr is not None:
                        self._set_embeddings(ctx_ptr, False)
                h_np = self._get_live_hidden_state()
            elif session_id and session_id in self.sessions:
                sess = self.sessions[session_id]
                h_np = sess.get("last_hidden_state")
                scores_base = sess.get("last_scores")
                if h_np is None and sess.get("last_text"):
                    p_toks = self.llm.tokenize(
                        str(sess["last_text"]).encode("utf-8", errors="ignore"),
                        add_bos=True,
                        special=True,
                    )
                    if len(p_toks) >= self.max_active_tokens:
                        p_toks = p_toks[-(self.max_active_tokens - 1) :]
                    if p_toks:
                        self.llm.reset()
                        self._kv_states.clear()
                        self._active_kv_session_id = None
                        ctx_ptr = self.llm._ctx.ctx if hasattr(self.llm, "_ctx") and hasattr(self.llm._ctx, "ctx") else None
                        if ctx_ptr is not None and len(p_toks) > 1:
                            self._set_embeddings(ctx_ptr, False)
                            self.llm.eval(p_toks[:-1])
                            self._set_embeddings(ctx_ptr, True)
                            self.llm.eval(p_toks[-1:])
                            self._set_embeddings(ctx_ptr, False)
                        else:
                            if ctx_ptr is not None:
                                self._set_embeddings(ctx_ptr, True)
                            self.llm.eval(p_toks)
                            if ctx_ptr is not None:
                                self._set_embeddings(ctx_ptr, False)
                        h_np = self._get_live_hidden_state()

            if h_np is None:
                raise ValueError("No hidden state available: provide 'prompt' or a valid 'session_id' with prior turn.")

            orig_kl = self.self_weights.kl_weight
            orig_l2 = self.self_weights.l2_weight
            try:
                if kl_weight is not None:
                    self.self_weights.kl_weight = float(kl_weight)
                if l2_weight is not None:
                    self.self_weights.l2_weight = float(l2_weight)
                metrics = self.self_weights.train_step(
                    hidden_state=h_np,
                    target_token_id=target_token_id,
                    scores_base=scores_base,
                    steps=max(int(steps or 1), 1),
                    lr=float(learning_rate) if learning_rate is not None else None,
                )
            finally:
                self.self_weights.kl_weight = orig_kl
                self.self_weights.l2_weight = orig_l2

            saved_path = self.self_weights.save(self.args.self_weights)
            return {
                "ok": True,
                "step_count": self.self_weights.step_count,
                "loss": metrics.get("loss"),
                "ce_loss": metrics.get("ce_loss"),
                "kl_loss": metrics.get("kl_loss"),
                "l2_loss": metrics.get("l2_loss"),
                "weights_path": saved_path,
            }

    def snapshot_weights(self, label: Optional[str] = None) -> Dict[str, Any]:
        if self.self_weights is None:
            raise RuntimeError("SelfModifyingWeightLayer not configured (pass --self_weights).")
        with self.lock:
            snapshot_id = self.self_weights.create_snapshot(label=label)
            snap_dir = self.self_weights.snapshots_dir or ""
            snap_path = os.path.join(snap_dir, f"{snapshot_id}.pt") if snap_dir else ""
            return {
                "ok": True,
                "snapshot_id": snapshot_id,
                "step_count": self.self_weights.step_count,
                "path": snap_path,
            }

    def rollback_weights(self, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        if self.self_weights is None:
            raise RuntimeError("SelfModifyingWeightLayer not configured (pass --self_weights).")
        with self.lock:
            res = self.self_weights.rollback(snapshot_id=snapshot_id)
            return {
                "ok": True,
                "restored_snapshot_id": res.get("snapshot_id"),
                "step_count": res.get("step_count"),
                "weights_path": res.get("weights_path"),
            }

    def health(self) -> Dict[str, Any]:
        fp = self.shelf_bank.memory_footprint_bytes()
        active_kv = (
            self._kv_states.get(self._active_kv_session_id)
            if self._active_kv_session_id is not None
            else None
        )
        return {
            "status": "ok",
            "backend": "llama.cpp-cuda-minicpm5-hidden-state-graft",
            "chat_format": getattr(self, "chat_format", "minicpm5"),
            "gguf_path": self.args.gguf_path,
            "n_embd": self.n_embd,
            "n_vocab": self.n_vocab,
            "active_window_tokens": self.max_active_tokens,
            "virtual_context_tokens": self.virtual_context_tokens,
            "active_shelves": self.shelf_bank.num_shelves,
            "max_shelves": self.shelf_bank.max_shelves,
            "shelf_key_quant": self.shelf_bank.key_quant,
            "shelf_token_dtype": self.shelf_bank.token_dtype,
            "shelf_host_mb": round(fp["host_total_bytes"] / (1024 * 1024), 2),
            "kv_paging_mode": self.kv_paging_mode,
            "kv_shelf_api": bool(self.kv_lib is not None and self.kv_lib.has_kv_shelf_api()),
            "kv_store_ram_mb": round(self.kv_store.current_ram_bytes / (1024 * 1024), 2),
            "kv_store_disk_mb": round(self.kv_store.current_disk_bytes / (1024 * 1024), 2),
            "kv_evictions": active_kv.evictions_count if active_kv is not None else 0,
            "kv_shelves_paged": active_kv.kv_shelves_paged if active_kv is not None else 0,
            "kv_recall_len": active_kv.recall_len if active_kv is not None else 0,
            "total_decoded_tokens": active_kv.total_decoded_tokens if active_kv is not None else 0,
            "last_delta_decoded": active_kv.last_delta_decoded if active_kv is not None else 0,
            "reasoning_entries": self.reasoning_bank.num_entries if self.reasoning_bank else 0,
            "self_weights_enabled": bool(self.self_weights is not None and self.self_weights.enabled),
            "self_weights_step": int(self.self_weights.step_count) if self.self_weights is not None else 0,
            "thinking_level": getattr(self.args, "thinking_level", None)
            or (
                "off"
                if getattr(self.args, "skip_thinking", False)
                else f"custom:{getattr(self.args, 'max_think_tokens', 1536)}"
            ),
        }


THINKING_LEVEL_BUDGETS: Dict[str, Tuple[bool, int]] = {
    "off": (True, 0),
    "none": (True, 0),
    "minimal": (True, 0),
    "low": (False, 256),
    "medium": (False, 768),
    "high": (False, 2048),
    "unlimited": (False, 0),
}


def resolve_thinking_level(level: Optional[str]) -> Optional[Tuple[bool, int]]:
    """Map a thinking_level / reasoning_effort string to (skip_thinking, max_think_tokens)."""
    if level is None:
        return None
    norm = str(level).strip().lower()
    if not norm:
        return None
    return THINKING_LEVEL_BUDGETS.get(norm)


def apply_thinking_level_args(args: argparse.Namespace) -> argparse.Namespace:
    """Apply --thinking_level preset onto parsed CLI args, overriding --skip_thinking and --max_think_tokens."""
    if getattr(args, "thinking_level", None) is not None:
        lvl = args.thinking_level.lower()
        if lvl in ("off", "none"):
            args.skip_thinking = True
            args.max_think_tokens = 0
        elif lvl == "low":
            args.skip_thinking = False
            args.max_think_tokens = 256
        elif lvl == "medium":
            args.skip_thinking = False
            args.max_think_tokens = 768
        elif lvl == "high":
            args.skip_thinking = False
            args.max_think_tokens = 2048
        elif lvl == "unlimited":
            args.skip_thinking = False
            args.max_think_tokens = 0
    return args


def make_handler(engine: MiniCPM5ShelfGraftEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_cors_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")

        def _send_json(self, code: int, payload: Dict[str, Any]):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_sse_stream(
            self,
            req_id: str,
            model_name: str,
            is_chat: bool,
            gen_iter,
            cancel_event: Optional[threading.Event] = None,
        ):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()

            def _emit(payload_bytes: bytes) -> bool:
                try:
                    self.wfile.write(payload_bytes)
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                    if cancel_event is not None:
                        cancel_event.set()
                    return False

            created = int(time.time())
            if is_chat:
                first_ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                if not _emit(f"data: {json.dumps(first_ev)}\n\n".encode("utf-8")):
                    return

            stream_done = threading.Event()
            if cancel_event is not None:
                def _watch_disconnect():
                    conn = getattr(self, "connection", None)
                    if conn is None:
                        return
                    while not stream_done.is_set() and not cancel_event.is_set():
                        try:
                            readable, _, _ = select.select([conn], [], [], 0.15)
                            if readable:
                                data = conn.recv(1, socket.MSG_PEEK)
                                if data == b"":
                                    cancel_event.set()
                                    break
                        except (BlockingIOError, socket.timeout):
                            continue
                        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                            cancel_event.set()
                            break

                threading.Thread(target=_watch_disconnect, daemon=True).start()

            try:
                for item in gen_iter:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if isinstance(item, dict) and item.get("_done"):
                        if is_chat and item.get("tool_calls"):
                            for t_idx, tc in enumerate(item["tool_calls"]):
                                tc_ev = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [
                                                    {
                                                        "index": t_idx,
                                                        "id": tc["id"],
                                                        "type": "function",
                                                        "function": tc["function"],
                                                    }
                                                ]
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                if not _emit(f"data: {json.dumps(tc_ev)}\n\n".encode("utf-8")):
                                    return
                        ev = (
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": item["finish_reason"]}],
                                "usage": {
                                    "prompt_tokens": item["prompt_tokens"],
                                    "completion_tokens": item["completion_tokens"],
                                    "total_tokens": item["prompt_tokens"] + item["completion_tokens"],
                                },
                            }
                            if is_chat
                            else {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": item["finish_reason"]}],
                            }
                        )
                        if not _emit(f"data: {json.dumps(ev)}\n\n".encode("utf-8")):
                            return
                    elif isinstance(item, dict) and "_reasoning" in item:
                        reasoning_chunk = item["_reasoning"]
                        if not reasoning_chunk:
                            continue
                        ev = (
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_chunk}, "finish_reason": None}],
                            }
                            if is_chat
                            else {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": reasoning_chunk, "logprobs": None, "finish_reason": None}],
                            }
                        )
                        if not _emit(f"data: {json.dumps(ev)}\n\n".encode("utf-8")):
                            return
                    else:
                        ev = (
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": item}, "finish_reason": None}],
                            }
                            if is_chat
                            else {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": item, "logprobs": None, "finish_reason": None}],
                            }
                        )
                        if not _emit(f"data: {json.dumps(ev)}\n\n".encode("utf-8")):
                            return

                _emit(b"data: [DONE]\n\n")
            finally:
                stream_done.set()
                if cancel_event is not None:
                    cancel_event.set()
                if hasattr(gen_iter, "close"):
                    gen_iter.close()

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format, *args):
            print(f"[{time.strftime('%H:%M:%S')}] {format % args}", flush=True)

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _model_card(self) -> Dict[str, Any]:
            return {
                "id": engine.model_id,
                "object": "model",
                "created": engine.created_ts,
                "owned_by": "shelf-graft-minicpm5",
                "root": engine.args.gguf_path,
                "active_window_tokens": engine.max_active_tokens,
                "max_model_len": engine.virtual_context_tokens,
            }

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/", "/v1", "/health"):
                self._send_json(200, engine.health())
            elif path in ("/v1/models", "/models"):
                self._send_json(200, {"object": "list", "data": [self._model_card()]})
            elif path.startswith("/v1/models/") or path.startswith("/models/"):
                self._send_json(200, self._model_card())
            elif path == "/v1/weights/status":
                if engine.self_weights is None:
                    self._send_json(503, engine.weights_status())
                else:
                    self._send_json(200, engine.weights_status())
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {self.path}", "type": "invalid_request_error"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                data = self._read_json()
                req_model = str(data.get("model") or engine.model_id)
                max_toks = int(data.get("max_completion_tokens") or data.get("max_tokens") or engine.args.default_max_tokens)
                stream = bool(data.get("stream", False))
                consolidate = bool(data.get("consolidate", engine.args.auto_consolidate))
                req_thinking_raw = data.get("thinking_level")
                if req_thinking_raw is None or str(req_thinking_raw).strip() == "":
                    req_thinking_raw = data.get("reasoning_effort")
                req_thinking_resolved = resolve_thinking_level(
                    str(req_thinking_raw) if req_thinking_raw is not None else None
                )
                max_think_tokens_override: Optional[int] = None
                if req_thinking_resolved is not None:
                    req_skip_thinking, max_think_tokens_override = req_thinking_resolved
                    skip_thinking = bool(
                        data.get("enable_thinking") is False
                        or (req_skip_thinking and data.get("enable_thinking") is not True)
                    )
                else:
                    skip_thinking = bool(
                        data.get("enable_thinking") is False
                        or (engine.args.skip_thinking and data.get("enable_thinking") is not True)
                    )

                if path in ("/v1/chat/completions", "/chat/completions"):
                    tools = data.get("tools")
                    include_global = bool(data.get("include_global", True))
                    recall_on_short = bool(data.get("recall_on_short", getattr(engine.args, "kv_recall_on_short", False)))
                    prompt = engine._format_chat_prompt(
                        data.get("messages", []),
                        tools=tools,
                        skip_thinking=skip_thinking,
                    )
                    req_id = f"chatcmpl-{int(time.time() * 1000)}"
                    if stream:
                        cancel_ev = threading.Event()
                        gen_iter = engine.stream_generate_text(
                            prompt=prompt,
                            max_tokens=max_toks,
                            temperature=float(data.get("temperature", 0.7)),
                            top_p=float(data.get("top_p", 0.9)),
                            stop=data.get("stop"),
                            use_shelf_bank=bool(data.get("use_shelf_bank", True)),
                            use_reasoning_bank=bool(data.get("use_reasoning_bank", True)),
                            consolidate=consolidate,
                            session_id=data.get("session_id"),
                            tools=tools,
                            cancel_event=cancel_ev,
                            max_think_tokens_override=max_think_tokens_override,
                            include_global=include_global,
                            recall_on_short=recall_on_short,
                        )
                        self._send_sse_stream(req_id, req_model, True, gen_iter, cancel_event=cancel_ev)
                    else:
                        res = engine.generate_text(
                            prompt=prompt,
                            max_tokens=max_toks,
                            temperature=float(data.get("temperature", 0.7)),
                            top_p=float(data.get("top_p", 0.9)),
                            stop=data.get("stop"),
                            use_shelf_bank=bool(data.get("use_shelf_bank", True)),
                            use_reasoning_bank=bool(data.get("use_reasoning_bank", True)),
                            consolidate=consolidate,
                            session_id=data.get("session_id"),
                            max_think_tokens_override=max_think_tokens_override,
                            include_global=include_global,
                            recall_on_short=recall_on_short,
                        )
                        clean_txt, tool_calls = engine._parse_tool_calls(
                            res["text"],
                            tools=tools,
                            chat_format=getattr(engine, "chat_format", "minicpm5"),
                        )
                        if tool_calls:
                            print(f"[TOOL_CALL] {tool_calls}", flush=True)
                        msg_obj: Dict[str, Any] = {
                            "role": "assistant",
                            "content": clean_txt if clean_txt else (None if tool_calls else ""),
                        }
                        if res.get("reasoning_content"):
                            msg_obj["reasoning_content"] = res["reasoning_content"]
                        if tool_calls:
                            msg_obj["tool_calls"] = tool_calls
                        fin_reason = "tool_calls" if tool_calls else res["finish_reason"]
                        self._send_json(
                            200,
                            {
                                "id": req_id,
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": req_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": msg_obj,
                                        "logprobs": None,
                                        "finish_reason": fin_reason,
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": res["prompt_tokens"],
                                    "completion_tokens": res["completion_tokens"],
                                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                                },
                                "memory": {
                                    "shelves_added": res["shelves_added"],
                                    "active_shelves": res["active_shelves"],
                                    "recall_len": res.get("recall_len", 0),
                                    "recall_shelves": res.get("recall_shelves", 0),
                                    "last_kv_hits": res.get("last_kv_hits", 0),
                                    "last_text_fallbacks": res.get("last_text_fallbacks", 0),
                                },
                            },
                        )
                elif path in ("/v1/completions", "/completions"):
                    raw_prompt = data.get("prompt", "")
                    prompt = raw_prompt[0] if isinstance(raw_prompt, list) else str(raw_prompt)
                    include_global = bool(data.get("include_global", True))
                    recall_on_short = bool(data.get("recall_on_short", getattr(engine.args, "kv_recall_on_short", False)))
                    req_id = f"cmpl-{int(time.time() * 1000)}"
                    if stream:
                        gen_iter = engine.stream_generate_text(
                            prompt=prompt,
                            max_tokens=max_toks,
                            temperature=float(data.get("temperature", 0.7)),
                            top_p=float(data.get("top_p", 0.9)),
                            stop=data.get("stop"),
                            use_shelf_bank=bool(data.get("use_shelf_bank", True)),
                            use_reasoning_bank=bool(data.get("use_reasoning_bank", True)),
                            consolidate=consolidate,
                            session_id=data.get("session_id"),
                            include_global=include_global,
                            recall_on_short=recall_on_short,
                        )
                        self._send_sse_stream(req_id, req_model, False, gen_iter)
                    else:
                        res = engine.generate_text(
                            prompt=prompt,
                            max_tokens=max_toks,
                            temperature=float(data.get("temperature", 0.7)),
                            top_p=float(data.get("top_p", 0.9)),
                            stop=data.get("stop"),
                            use_shelf_bank=bool(data.get("use_shelf_bank", True)),
                            use_reasoning_bank=bool(data.get("use_reasoning_bank", True)),
                            consolidate=consolidate,
                            session_id=data.get("session_id"),
                            include_global=include_global,
                            recall_on_short=recall_on_short,
                        )
                        self._send_json(
                            200,
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": int(time.time()),
                                "model": req_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "text": res["text"],
                                        "logprobs": None,
                                        "finish_reason": res["finish_reason"],
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": res["prompt_tokens"],
                                    "completion_tokens": res["completion_tokens"],
                                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                                },
                                "memory": {
                                    "shelves_added": res["shelves_added"],
                                    "active_shelves": res["active_shelves"],
                                    "recall_len": res.get("recall_len", 0),
                                    "recall_shelves": res.get("recall_shelves", 0),
                                    "last_kv_hits": res.get("last_kv_hits", 0),
                                    "last_text_fallbacks": res.get("last_text_fallbacks", 0),
                                },
                            },
                        )
                elif path == "/v1/memory/ingest":
                    text = str(data.get("text", ""))
                    added = engine.ingest_text(text)
                    self._send_json(200, {"shelves_added": added, "active_shelves": engine.shelf_bank.num_shelves})
                elif path == "/v1/memory/verify":
                    sess_id = str(data.get("session_id", ""))
                    polarity = int(data.get("polarity", 1))
                    correction = str(data.get("correction", ""))
                    self._send_json(200, engine.verify_last_turn(sess_id, polarity, correction))
                elif path == "/v1/memory/save":
                    self._send_json(200, engine.save_banks())
                elif path == "/v1/memory/query":
                    q_val = data.get("query")
                    if not isinstance(q_val, str):
                        self._send_json(400, {"ok": False, "error": "Missing or non-string 'query' field."})
                    else:
                        sess_raw = data.get("session_id")
                        sess_id = str(sess_raw) if sess_raw is not None else None
                        try:
                            top_k_val = int(data.get("top_k", 8))
                        except (TypeError, ValueError):
                            top_k_val = 8
                        include_global = bool(data.get("include_global", False))
                        res = engine.query_memory_shelves(
                            session_id=sess_id,
                            query=q_val,
                            top_k=top_k_val,
                            include_global=include_global,
                        )
                        self._send_json(200, res)
                elif path == "/v1/weights/train_step":
                    if engine.self_weights is None:
                        self._send_json(
                            503,
                            {"ok": False, "error": "SelfModifyingWeightLayer not configured (pass --self_weights)."},
                        )
                    else:
                        try:
                            res = engine.train_weights_step(
                                session_id=data.get("session_id"),
                                prompt=data.get("prompt"),
                                target_text=data.get("target_text"),
                                correction=data.get("correction"),
                                learning_rate=data.get("learning_rate"),
                                steps=int(data.get("steps", 1)),
                                kl_weight=data.get("kl_weight"),
                                l2_weight=data.get("l2_weight"),
                            )
                            self._send_json(200, res)
                        except ValueError as ve:
                            self._send_json(400, {"ok": False, "error": str(ve)})
                elif path == "/v1/weights/snapshot":
                    if engine.self_weights is None:
                        self._send_json(
                            503,
                            {"ok": False, "error": "SelfModifyingWeightLayer not configured (pass --self_weights)."},
                        )
                    else:
                        self._send_json(200, engine.snapshot_weights(label=data.get("label")))
                elif path == "/v1/weights/rollback":
                    if engine.self_weights is None:
                        self._send_json(
                            503,
                            {"ok": False, "error": "SelfModifyingWeightLayer not configured (pass --self_weights)."},
                        )
                    else:
                        try:
                            self._send_json(200, engine.rollback_weights(snapshot_id=data.get("snapshot_id")))
                        except (FileNotFoundError, ValueError) as re_err:
                            self._send_json(400, {"ok": False, "error": str(re_err)})
                else:
                    self._send_json(404, {"error": {"message": f"Unknown endpoint: {self.path}", "type": "invalid_request_error"}})
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve MiniCPM5-15B-A2.5B GGUF via llama.cpp C++/CUDA with Hidden-State Shelf Graft.")
    parser.add_argument("--gguf_path", type=str, required=True, help="Path to MiniCPM5 .gguf model file")
    parser.add_argument("--shelf_bank", type=str, required=True, help="Path to ExternalShelfBank checkpoint (.pt)")
    parser.add_argument("--reasoning_bank", type=str, default=None, help="Optional path to ReasoningBank checkpoint (.pt)")
    parser.add_argument("--adapters", type=str, default=None, help="Optional sidecar adapter checkpoint (.pt)")
    parser.add_argument("--self_weights", type=str, default=None, help="Optional path to SelfModifyingWeightLayer checkpoint (.pt)")
    parser.add_argument(
        "--self_weights_snapshots_dir",
        type=str,
        default=None,
        help="Optional directory for SelfModifyingWeightLayer snapshots (defaults to <dirname(--self_weights)>/snapshots)",
    )
    parser.add_argument("--self_weights_lr", type=float, default=1e-4, help="Learning rate for SelfModifyingWeightLayer")
    parser.add_argument("--self_weights_kl", type=float, default=0.1, help="KL anchor weight for SelfModifyingWeightLayer")
    parser.add_argument("--self_weights_l2", type=float, default=0.01, help="L2 anchor weight for SelfModifyingWeightLayer")
    parser.add_argument("--self_weights_d_fast", type=int, default=256, help="Fast-weight memory dimension for SelfModifyingWeightLayer")
    parser.add_argument("--served_model_name", type=str, default="openbmb/MiniCPM5-15B-A2.5B", help="Model ID reported by /v1/models")
    parser.add_argument(
        "--chat_format",
        type=str,
        default="auto",
        choices=["auto", "minicpm5", "qwen4"],
        help="Chat template & tool-call format ('auto', 'minicpm5', or 'qwen4')",
    )
    parser.add_argument("--max_active_tokens", type=int, default=32768, help="Active C++ KV-cache window (default: 32768)")
    parser.add_argument("--max_shelves", type=int, default=131072, help="Max shelves capacity (131072 * 64 = 8.38M virtual tokens)")
    parser.add_argument("--max_kv_ram_mb", type=float, default=4096.0, help="Bounded host RAM budget (MB) for KVShelfStore")
    parser.add_argument("--kv_backing_dir", type=str, default=None, help="Optional disk-mmap backing directory for evicted KV shelves")
    parser.add_argument("--kv_paging_mode", type=str, default="kv", choices=["kv", "text_fallback"], help="KV paging mode ('kv' or 'text_fallback')")
    parser.add_argument("--kv_recall_band", type=int, default=1536, help="Reserved KV-cache recall slot band size in tokens (default: 1536)")
    parser.add_argument("--kv_recall_on_short", action=argparse.BooleanOptionalAction, default=False, help="Allow shelf recall on short/non-overflow prompts (default: False)")
    parser.add_argument("--kv_evict_block", type=int, default=2048, help="Coarse block size (tokens, aligned to chunk_size) for middle KV eviction (default: 2048)")
    parser.add_argument("--kv_block_routing", action=argparse.BooleanOptionalAction, default=True, help="Enable per-layer Quest/InfLLM block-key routing when supported by llama.dll")
    parser.add_argument("--kv_block_top_k", type=int, default=64, help="Top-K off-window shelves selected per decode step by block-key router (default: 64)")
    parser.add_argument("--shelf_key_quant", type=str, default="int8", choices=["none", "float16", "int8"], help="Quantization for ExternalShelfBank landmark keys")
    parser.add_argument("--shelf_token_dtype", type=str, default="int32", choices=["int32", "int64"], help="Storage dtype for ExternalShelfBank token IDs")
    parser.add_argument("--n_gpu_layers", type=int, default=-1, help="Layers to offload to GPU (-1 = all)")
    parser.add_argument("--tensor_split", type=str, default=None, help="Comma-separated GPU VRAM split ratios (e.g. 1.0,0.0)")
    parser.add_argument("--kv_type", type=str, default="f16", choices=["f16", "q8_0", "q4_0"], help="KV cache quantization type (f16, q8_0, q4_0)")
    parser.add_argument("--n_threads", type=int, default=8)
    parser.add_argument(
        "--n_seq_max",
        type=int,
        default=1,
        help="Max sequence slots in llama_context (default 1; prevents 256-slot OOM on hybrid/recurrent models when embedding=True)",
    )
    parser.add_argument("--flash_attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--d_key", type=int, default=64)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--min_sim", type=float, default=0.85)
    parser.add_argument("--copy_gain", type=float, default=4.0)
    parser.add_argument("--use_copy_bias", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auto_consolidate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--skip_thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max_think_tokens", type=int, default=1536)
    parser.add_argument(
        "--thinking_level",
        type=str,
        choices=["off", "none", "low", "medium", "high", "unlimited"],
        default=None,
        help="Preset thinking budget level: off/none (skip thinking), low (256), medium (768), high (2048), unlimited (0/no cap). Overrides --skip_thinking and --max_think_tokens when set.",
    )
    parser.add_argument("--loop_breaker", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loop_ngram_size", type=int, default=16)
    parser.add_argument("--loop_max_period", type=int, default=24)
    parser.add_argument("--repeat_penalty", type=float, default=1.05)
    parser.add_argument("--default_max_tokens", type=int, default=2_000_000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--log_file",
        type=str,
        default=os.path.join(_PARENT_DIR, "logs", "lmserver.log"),
        help="Path to tee stdout/stderr server logs (pass '' to disable)",
    )
    return parser


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = build_arg_parser()
    args = parser.parse_args()
    apply_thinking_level_args(args)

    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
        log_fp = open(args.log_file, "a", encoding="utf-8", buffering=1)

        class _TeeStream:
            def __init__(self, primary, mirror):
                self._primary = primary
                self._mirror = mirror

            def write(self, data):
                try:
                    self._primary.write(data)
                except Exception:
                    pass
                try:
                    self._mirror.write(data)
                    self._mirror.flush()
                except Exception:
                    pass
                return len(data)

            def flush(self):
                try:
                    self._primary.flush()
                except Exception:
                    pass
                try:
                    self._mirror.flush()
                except Exception:
                    pass

            def isatty(self):
                return getattr(self._primary, "isatty", lambda: False)()

            def __getattr__(self, name):
                return getattr(self._primary, name)

        sys.stdout = _TeeStream(sys.stdout, log_fp)
        sys.stderr = _TeeStream(sys.stderr, log_fp)
        print(f"[*] Logging LMServer output to '{os.path.abspath(args.log_file)}'", flush=True)

    engine = MiniCPM5ShelfGraftEngine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[*] MiniCPM5 C++ Graft Server live on http://{args.host}:{args.port} | model={engine.model_id} | "
        f"active_win={engine.max_active_tokens:,} | virtual_ctx={engine.virtual_context_tokens:,} | "
        f"shelves={engine.shelf_bank.num_shelves:,}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
