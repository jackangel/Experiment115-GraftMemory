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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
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
    os.environ.setdefault("LLAMA_CPP_LIB", os.path.join(_LOCAL_BIN, "llama.dll"))

import llama_cpp
from llama_cpp import Llama
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from external_shelf_store import ExternalShelfBank, compute_chunk_landmarks
from loop_breaker import LoopBreaker
from reasoning_bank import ReasoningBank
from symbolic_memory import SymbolicWorkingMemory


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
        self.device = torch.device(args.device)

        if not os.path.exists(args.gguf_path):
            raise FileNotFoundError(f"GGUF model not found: '{args.gguf_path}'")

        print(
            f"[*] Loading MiniCPM5 GGUF '{args.gguf_path}' "
            f"(n_gpu_layers={args.n_gpu_layers}, n_ctx={args.max_active_tokens})...",
            flush=True,
        )
        self.llm = Llama(
            model_path=args.gguf_path,
            n_gpu_layers=args.n_gpu_layers,
            n_ctx=args.max_active_tokens,
            n_threads=args.n_threads,
            embedding=True,
            flash_attn=args.flash_attn,
            verbose=False,
        )
        self.n_embd = int(self.llm.n_embd())
        self.n_vocab = int(self.llm.n_vocab())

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

        self.shelf_bank = ExternalShelfBank(
            d_key=args.d_key,
            chunk_size=args.chunk_size,
            max_shelves=args.max_shelves,
            pin_memory=self.device.type == "cuda",
            device="cpu",
            vocab_size=self.n_vocab,
            key_quant=args.shelf_key_quant,
            token_dtype=args.shelf_token_dtype,
        )
        if args.shelf_bank and os.path.exists(args.shelf_bank):
            self.shelf_bank.load(args.shelf_bank)

        self.reasoning_bank: Optional[ReasoningBank] = None
        if args.reasoning_bank:
            self.reasoning_bank = ReasoningBank(d_key=args.d_key, chunk_size=args.chunk_size)
            if os.path.exists(args.reasoning_bank):
                self.reasoning_bank.load(args.reasoning_bank)

        self.max_active_tokens = int(args.max_active_tokens)
        self.virtual_context_tokens = int(args.max_shelves) * int(args.chunk_size)
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def _get_live_hidden_state(self) -> Optional[np.ndarray]:
        ptr = llama_cpp.llama_get_embeddings_ith(self.llm._ctx.ctx, -1)
        if not ptr:
            return None
        arr = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)),
            shape=(self.n_embd,),
        )
        return arr.copy()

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
        active_ids = pinned_sys + tail_ids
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
                # If RAE appended an [Ephemeral Turn Context ...] message at the tail,
                # extract the query tokens from before that block so 4M/8M recall sees the user's question.
                eph_tail = self.llm.detokenize(q_src[-min(384, len(q_src)):]).decode("utf-8", errors="ignore")
                if "[Ephemeral Turn Context" in eph_tail:
                    before_eph = eph_tail.split("[Ephemeral Turn Context", 1)[0]
                    q_tail_list = self.llm.tokenize(
                        before_eph.encode("utf-8", errors="ignore"),
                        add_bos=False,
                        special=False,
                    )[-48:]
                else:
                    q_tail_list = q_src[-min(48, len(q_src)):]
            else:
                q_tail_list = q_src[-min(48, len(q_src)):]
            q_tail = torch.tensor(q_tail_list, dtype=torch.long, device=self.device).unsqueeze(0)
            q_lex = compute_chunk_landmarks(
                q_tail, vocab_size=self.n_vocab, d_key=self.shelf_bank.d_key, device=self.device
            )
            coarse_k = min(64, self.shelf_bank.num_shelves)
            scores, indices, _ = self.shelf_bank.search(
                q_lex.unsqueeze(1), top_k=coarse_k, gpu_chunk_transfer=False
            )

            q_rare = sorted({int(t) for t in q_tail_list if int(t) > 256}, reverse=True)[:64]
            best_shelves = []
            if q_rare:
                n_active = self.shelf_bank.num_shelves
                # Prefer shelves spilled from the current conversation over stale background shelves
                search_start = base_shelves if n_active > base_shelves else 0
                tok_mat = self.shelf_bank.tokens[search_start:n_active]
                if not isinstance(tok_mat, torch.Tensor):
                    tok_mat = torch.from_numpy(tok_mat)
                if tok_mat.shape[0] > 0:
                    q_r_t = torch.tensor(q_rare, dtype=tok_mat.dtype)
                    hits = torch.zeros((tok_mat.shape[0],), dtype=torch.int16)
                    for qt in q_r_t:
                        hits += (tok_mat == qt).any(dim=1).to(torch.int16)
                    top_ov_vals, top_ov_idx = torch.topk(hits, k=min(8, tok_mat.shape[0]))
                    for ov_v, ov_i in zip(top_ov_vals.tolist(), top_ov_idx.tolist()):
                        if ov_v > 0:
                            best_shelves.append((int(ov_v), 1.0, int(search_start + ov_i)))

            if not best_shelves and indices is not None:
                for r_idx, r_sim in zip(indices[0, 0].cpu().tolist(), scores[0, 0].cpu().tolist()):
                    best_shelves.append((0, float(r_sim), int(r_idx)))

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
                for _, _, s_i in best_shelves[:3]:
                    for cand_i in (s_i, s_i + 1):
                        if 0 <= cand_i < self.shelf_bank.num_shelves and cand_i not in seen_idx:
                            seen_idx.add(cand_i)
                            row = self.shelf_bank.tokens[cand_i]
                            recalled_toks.extend(row.tolist() if hasattr(row, "tolist") else list(row))
                recalled_text = self.llm.detokenize(recalled_toks).decode("utf-8", errors="ignore")
                recalled_text = re.sub(r"<function\b[^>]*>.*?</function>", " ", recalled_text, flags=re.DOTALL)
                recalled_text = re.sub(r"<tool_call>.*?</tool_call>", " ", recalled_text, flags=re.DOTALL)
                recalled_text = re.sub(r"<think>.*?</think>", " ", recalled_text, flags=re.DOTALL)
                for tag in (
                    "<|im_start|>assistant",
                    "<|im_start|>user",
                    "<|im_start|>system",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<think>",
                    "</think>",
                ):
                    recalled_text = recalled_text.replace(tag, " ")
                recalled_text = re.sub(r"\s+", " ", recalled_text).strip()
                print(f"[4M RECALL TEXT] {recalled_text[:220]!r}", flush=True)
                recall_hdr = self.llm.tokenize(
                    f"<|im_start|>system\n[Archival Reference from 4M+ Memory — already completed earlier, do NOT repeat these steps]\n{recalled_text}\n[/Archival Reference]<|im_end|>\n".encode("utf-8", errors="ignore"),
                    add_bos=False,
                    special=True,
                )
                room = max(256, tail_keep - len(recall_hdr))
                trimmed = tail_ids[-room:]
                im_start_toks = self.llm.tokenize(b"<|im_start|>", add_bos=False, special=True)
                if im_start_toks:
                    im_start_id = int(im_start_toks[0])
                    for k in range(min(len(trimmed) - 1, max(2048, len(trimmed) // 2))):
                        if int(trimmed[k]) == im_start_id:
                            trimmed = trimmed[k:]
                            break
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
    ):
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
            if state["step"] % self.shelf_bank.chunk_size == 0:
                h_np = self._get_live_hidden_state()
                if h_np is not None:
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

            if loop_breaker is not None:
                prev_breaks = loop_breaker.breaks_triggered
                scores = loop_breaker.process_numpy(input_ids, scores)
                if (
                    state["in_think"]
                    and think_close_id is not None
                    and loop_breaker.breaks_triggered > prev_breaks
                    and 0 < think_close_id < len(scores)
                ):
                    scores[think_close_id] = float(np.max(scores)) + 50.0

            if state["step"] > 0 and len(input_ids) > 0:
                last_tok = int(input_ids[-1])
                if think_open_id is not None and last_tok == think_open_id:
                    state["in_think"] = True
                    state["think_steps"] = 0
                elif think_close_id is not None and last_tok == think_close_id:
                    state["in_think"] = False
                if (tc_open_id is not None and last_tok == tc_open_id) or (
                    fn_open_id is not None and last_tok == fn_open_id
                ):
                    state["in_tool_call"] = True
                elif (tc_close_id is not None and last_tok == tc_close_id) or (
                    fn_close_id is not None and last_tok == fn_close_id
                ):
                    state["in_tool_call"] = False

            if state["in_think"]:
                state["think_steps"] += 1
                if (
                    self.args.max_think_tokens > 0
                    and state["think_steps"] >= self.args.max_think_tokens
                    and think_close_id is not None
                    and 0 < think_close_id < len(scores)
                ):
                    scores[think_close_id] = float(np.max(scores)) + 50.0

            state["step"] += 1
            return scores

        _processor._state = state
        return _processor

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

    def _format_chat_prompt(self, messages: list, tools: Optional[list] = None, skip_thinking: bool = False) -> str:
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
    def _parse_tool_calls(
        cls, text: str, tools: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Parses MiniCPM5 XML (<function name="..."><param name="...">...</param></function>,
        self-closing <function name="..." />, or unclosed EOF <function>), optional
        <tool_call> wrappers, or JSON <tool_call> blocks, coercing values against `tools` schema.
        """
        tool_calls: List[Dict[str, Any]] = []
        schema_map = cls._build_tool_schema_map(tools)

        # 1. Primary MiniCPM5 format: <function name="...">...</function> or <function name="..." />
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

        # 2. Fallback: <tool_call><function=...> or JSON inside <tool_call>
        tc_pat = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
        for match in tc_pat.finditer(text):
            inner = match.group(1).strip()
            fn_match = re.search(r"<function=([^>\n]+)>", inner)
            if fn_match:
                fn_name = fn_match.group(1).strip()
                args = {}
                for pm in re.finditer(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", inner, re.DOTALL):
                    p_name = pm.group(1).strip()
                    p_val_raw = pm.group(2).strip()
                    try:
                        args[p_name] = json.loads(p_val_raw)
                    except Exception:
                        args[p_name] = p_val_raw
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)},
                    }
                )
            else:
                try:
                    obj = json.loads(inner)
                    fn_name = obj.get("name") or obj.get("function", {}).get("name", "")
                    raw_args = obj.get("arguments") or obj.get("function", {}).get("arguments", {})
                    if not isinstance(raw_args, str):
                        raw_args = json.dumps(raw_args, ensure_ascii=False)
                    if fn_name:
                        tool_calls.append(
                            {
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": fn_name, "arguments": raw_args},
                            }
                        )
                except Exception:
                    pass

        clean_text = tc_pat.sub("", text).strip() if tool_calls else text
        return clean_text, tool_calls

    @staticmethod
    def _clean_reply(text: str) -> str:
        if "</think>" in text:
            return text.split("</think>", 1)[1].strip()
        return text

    def _consolidate_text(self, text: str) -> int:
        cleaned = text
        for tag in (
            "<|im_start|>",
            "<|im_end|>",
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
        marker = "<|im_start|>assistant"
        idx = prompt.rfind(marker)
        if idx != -1:
            return f"{prompt[:idx]}{sym_hdr}{prompt[idx:]}"
        return f"{sym_hdr}{prompt}"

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
    ) -> Dict[str, Any]:
        with self.lock:
            sess = self.sessions.setdefault(session_id, {"sym": SymbolicWorkingMemory()}) if session_id else None
            if sess is not None:
                sym = sess.setdefault("sym", SymbolicWorkingMemory())
                sym.extract_and_pin(prompt)
                prompt = self._inject_working_memory(prompt, sym.format_block())
            full_toks = self.llm.tokenize(prompt.encode("utf-8", errors="ignore"), add_bos=True, special=True)
            active_toks, spill_ctx, total_prompt_toks, spilled_toks = self._split_virtual_context(full_toks, use_shelf_bank)

            stops = [stop] if isinstance(stop, str) else ([str(s) for s in stop if s] if stop else [])
            for st in ("<|im_end|>", "</s>"):
                if st not in stops:
                    stops.append(st)

            last_lp = None

            def _call():
                nonlocal last_lp
                last_lp = self._build_logits_processor(active_toks, use_shelf_bank, use_reasoning_bank)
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
            reply = self._clean_reply(raw_text)
            finish_reason = out["choices"][0].get("finish_reason", "stop") or "stop"
            comp_toks = int(out["usage"]["completion_tokens"])

            if sess is not None:
                sess["last_text"] = f"{prompt}\n{reply}"
                sess["last_state_key"] = self.sidecar.last_state_key

            added_shelves = 0
            if consolidate and use_shelf_bank and reply:
                added_shelves = self._consolidate_text(reply)

            return {
                "text": reply,
                "finish_reason": finish_reason,
                "prompt_tokens": total_prompt_toks,
                "active_tokens": len(active_toks),
                "spilled_tokens": spilled_toks,
                "completion_tokens": comp_toks,
                "shelves_added": added_shelves,
                "active_shelves": self.shelf_bank.num_shelves,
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
    ):
        with self.lock:
            sess = self.sessions.setdefault(session_id, {"sym": SymbolicWorkingMemory()}) if session_id else None
            if sess is not None:
                sym = sess.setdefault("sym", SymbolicWorkingMemory())
                sym.extract_and_pin(prompt)
                prompt = self._inject_working_memory(prompt, sym.format_block())
            full_toks = self.llm.tokenize(prompt.encode("utf-8", errors="ignore"), add_bos=True, special=True)
            active_toks, spill_ctx, total_prompt_toks, _ = self._split_virtual_context(full_toks, use_shelf_bank)

            stops = [stop] if isinstance(stop, str) else ([str(s) for s in stop if s] if stop else [])
            for st in ("<|im_end|>", "</s>"):
                if st not in stops:
                    stops.append(st)

            last_lp = None

            def _iter():
                nonlocal last_lp
                last_lp = self._build_logits_processor(
                    active_toks,
                    use_shelf_bank,
                    use_reasoning_bank,
                    allow_copy_bias=not bool(tools),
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
            if in_think:
                yield "<think>\n"
            in_tool_call = False
            tool_end_tag = "</function>"
            pending = ""
            tool_buf = ""

            def _consume_piece(piece: str):
                nonlocal in_think, in_tool_call, tool_end_tag, pending, tool_buf
                out_chunks: List[str] = []
                if in_think:
                    pending += piece
                    if "</think>" in pending:
                        think_part, after_think = pending.split("</think>", 1)
                        out_chunks.append(think_part + "</think>")
                        in_think = False
                        pending = ""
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
                                out_chunks.append(before_xml)
                            out_chunks.append("</think>\n")
                            in_think = False
                            pending = ""
                            out_chunks.extend(_consume_piece(after_xml))
                        elif "<" not in pending[-14:]:
                            out_chunks.append(pending)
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
                fn_idx = pending.find("<function ")
                tc_idx = pending.find("<tool_call>")
                open_tag = None
                open_idx = -1
                if fn_idx != -1 and (tc_idx == -1 or fn_idx < tc_idx):
                    open_tag = "<function "
                    open_idx = fn_idx
                    tool_end_tag = "</function>"
                elif tc_idx != -1:
                    open_tag = "<tool_call>"
                    open_idx = tc_idx
                    tool_end_tag = "</tool_call>"

                if open_tag is not None:
                    before = pending[:open_idx]
                    after_open = pending[open_idx:]
                    if before:
                        out_chunks.append(before)
                    pending = ""
                    in_tool_call = True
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
                yield pending

            _, tool_calls = self._parse_tool_calls(acc, tools=tools)
            if tool_calls:
                finish_reason = "tool_calls"
                print(f"[TOOL_CALL stream] {tool_calls}", flush=True)
            elif in_tool_call and tool_buf:
                yield tool_buf

            if sess is not None:
                sess["last_text"] = f"{prompt}\n{acc}"
                sess["last_state_key"] = self.sidecar.last_state_key

            if consolidate and use_shelf_bank and not tool_calls:
                clean_reply = self._clean_reply(acc)
                if clean_reply:
                    self._consolidate_text(clean_reply)

            yield {
                "_done": True,
                "finish_reason": finish_reason,
                "tool_calls": tool_calls,
                "prompt_tokens": total_prompt_toks,
                "completion_tokens": comp_toks,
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
            text = sess["last_text"]
            if polarity < 0:
                text = f"PITFALL: {text}" + (f" | FIX: {correction}" if correction else "")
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

    def health(self) -> Dict[str, Any]:
        fp = self.shelf_bank.memory_footprint_bytes()
        return {
            "status": "ok",
            "backend": "llama.cpp-cuda-minicpm5-hidden-state-graft",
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
            "reasoning_entries": self.reasoning_bank.num_entries if self.reasoning_bank else 0,
        }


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
                reasoning_effort = str(data.get("reasoning_effort", "")).lower()
                skip_thinking = bool(
                    data.get("enable_thinking") is False
                    or reasoning_effort in ("none", "minimal", "off")
                    or (engine.args.skip_thinking and data.get("enable_thinking") is not True)
                )

                if path in ("/v1/chat/completions", "/chat/completions"):
                    tools = data.get("tools")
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
                        )
                        clean_txt, tool_calls = engine._parse_tool_calls(res["text"], tools=tools)
                        if tool_calls:
                            print(f"[TOOL_CALL] {tool_calls}", flush=True)
                        msg_obj: Dict[str, Any] = {
                            "role": "assistant",
                            "content": clean_txt if clean_txt else (None if tool_calls else ""),
                        }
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
                                },
                            },
                        )
                elif path in ("/v1/completions", "/completions"):
                    raw_prompt = data.get("prompt", "")
                    prompt = raw_prompt[0] if isinstance(raw_prompt, list) else str(raw_prompt)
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
                else:
                    self._send_json(404, {"error": {"message": f"Unknown endpoint: {self.path}", "type": "invalid_request_error"}})
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})

    return Handler


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Serve MiniCPM5-15B-A2.5B GGUF via llama.cpp C++/CUDA with Hidden-State Shelf Graft.")
    parser.add_argument("--gguf_path", type=str, required=True, help="Path to MiniCPM5 .gguf model file")
    parser.add_argument("--shelf_bank", type=str, required=True, help="Path to ExternalShelfBank checkpoint (.pt)")
    parser.add_argument("--reasoning_bank", type=str, default=None, help="Optional path to ReasoningBank checkpoint (.pt)")
    parser.add_argument("--adapters", type=str, default=None, help="Optional sidecar adapter checkpoint (.pt)")
    parser.add_argument("--served_model_name", type=str, default="openbmb/MiniCPM5-15B-A2.5B", help="Model ID reported by /v1/models")
    parser.add_argument("--max_active_tokens", type=int, default=32768, help="Active C++ KV-cache window (default: 32768)")
    parser.add_argument("--max_shelves", type=int, default=131072, help="Max shelves capacity (131072 * 64 = 8.38M virtual tokens)")
    parser.add_argument("--shelf_key_quant", type=str, default="int8", choices=["none", "float16", "int8"], help="Quantization for ExternalShelfBank landmark keys")
    parser.add_argument("--shelf_token_dtype", type=str, default="int32", choices=["int32", "int64"], help="Storage dtype for ExternalShelfBank token IDs")
    parser.add_argument("--n_gpu_layers", type=int, default=-1, help="Layers to offload to GPU (-1 = all)")
    parser.add_argument("--n_threads", type=int, default=8)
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
    args = parser.parse_args()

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
