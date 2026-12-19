"""
serve.py - HTTP API Server for Shelf-Grafted Frozen LM with External Memory
==========================================================================
Serves a shelf-grafted HuggingFace Causal LM (e.g. Nanbeige4.3-3B) with
ExternalShelfBank, ReasoningBank, and persistent cross-turn Working Memory.
All required checkpoint paths are passed explicitly via CLI arguments.

Endpoints:
  GET  /health               Health & memory bank telemetry
  POST /v1/chat/completions  OpenAI-compatible chat completions (with session thought_state)
  POST /v1/completions       Raw prompt completions
  POST /v1/memory/ingest     Ingest text into ExternalShelfBank
  POST /v1/memory/verify     Record +1 strategy or -1 pitfall into ReasoningBank
  POST /v1/memory/save       Persist ExternalShelfBank & ReasoningBank to disk
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank, consolidate_surprisal_chunks
from graft_model import ShelfGraftConfig, ShelfGraftedCausalLM, load_base_backbone
from reasoning_bank import ReasoningBank


class ShelfGraftEngine:
    """Thread-safe inference and continuous-learning engine."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        self.lock = threading.Lock()
        self.created_ts = int(time.time())
        self.model_id = args.served_model_name or args.base_model

        if args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"

        print(f"[*] Loading base model '{args.base_model}' (4bit={args.load_in_4bit}, device={args.device})...")
        backbone, self.tokenizer = load_base_backbone(
            args.base_model,
            load_in_4bit=args.load_in_4bit,
            device=args.device,
        )

        print(f"[*] Loading grafted adapters from '{args.adapters}'...")
        ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
        self.cfg = ShelfGraftConfig(**ckpt["config"])
        self.cfg.use_copy_head = bool(args.use_copy_head)
        self.cfg.use_thought_blackboard = bool(args.use_thought_blackboard)
        self.model = ShelfGraftedCausalLM(backbone, self.cfg)
        self.model.load_adapters(args.adapters, strict=False)
        self.model.eval()

        self.shelf_bank = ExternalShelfBank(
            d_key=self.cfg.d_key,
            chunk_size=self.cfg.chunk_size,
            max_shelves=args.max_shelves,
            pin_memory=self.device.type == "cuda",
            device="cpu",
            vocab_size=self.cfg.vocab_size,
        )
        self.max_active_tokens = int(args.max_active_tokens)
        self.virtual_context_tokens = int(args.max_shelves) * int(self.cfg.chunk_size)
        if not os.path.exists(args.shelf_bank):
            raise FileNotFoundError(f"Shelf bank checkpoint not found: '{args.shelf_bank}'")
        self.shelf_bank.load(args.shelf_bank)

        self.reasoning_bank: Optional[ReasoningBank] = None
        if args.reasoning_bank:
            self.reasoning_bank = ReasoningBank(d_key=self.cfg.d_key, chunk_size=self.cfg.chunk_size)
            if os.path.exists(args.reasoning_bank):
                self.reasoning_bank.load(args.reasoning_bank)
            else:
                print(f"[!] ReasoningBank path '{args.reasoning_bank}' does not exist yet; starting empty.")

        # Per-session working memory (thought_state) and last-turn state key for /verify
        self.sessions: Dict[str, Dict[str, Any]] = {}

    @torch.no_grad()
    def _consolidate_surprisal(self, text: str, threshold: float) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        C = self.shelf_bank.chunk_size
        if len(ids) < C + 1:
            return 0
        toks = torch.tensor([ids[:1024]], dtype=torch.long, device=self.device)
        out = self.model(input_ids=toks, shelf_bank=self.shelf_bank)
        shift_logits = out.logits[:, :-1, :]
        shift_labels = toks[:, 1:]
        T_s = shift_logits.shape[1]
        n_chunks = T_s // C
        if n_chunks == 0:
            return 0
        usable = n_chunks * C
        losses = torch.empty((1, usable), device=self.device, dtype=torch.float32)
        for start in range(0, usable, 256):
            end = min(start + 256, usable)
            sl = shift_logits[:, start:end, :].reshape(-1, self.cfg.vocab_size).float()
            lb = shift_labels[:, start:end].reshape(-1)
            losses[:, start:end] = F.cross_entropy(sl, lb, reduction="none").view(1, end - start)
        c_losses = losses.view(1, n_chunks, C).mean(dim=-1)
        return consolidate_surprisal_chunks(
            tokens=toks,
            chunk_losses=c_losses,
            shelf_bank=self.shelf_bank,
            surprisal_threshold=threshold,
            max_chunks_per_step=8,
            chunk_size=C,
        )

    def _format_chat_prompt(self, messages: list) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        parts = []
        for m in messages:
            role = m.get("role", "user").capitalize()
            content = m.get("content", "")
            parts.append(f"{role}: {content}")
        parts.append("Assistant:")
        return "\n".join(parts)

    @staticmethod
    def _clean_reply(text: str) -> str:
        if "</think>" in text:
            return text.split("</think>", 1)[1].strip()
        return text

    @staticmethod
    def _apply_stop(text: str, stop: Any) -> Tuple[str, str]:
        if not stop:
            return text, "stop"
        stops = [stop] if isinstance(stop, str) else [str(s) for s in stop if s]
        best_idx = None
        for s in stops:
            idx = text.find(s)
            if idx != -1 and (best_idx is None or idx < best_idx):
                best_idx = idx
        if best_idx is not None:
            return text[:best_idx], "stop"
        return text, "stop"

    def _split_virtual_context(self, prompt_ids: torch.Tensor, use_shelf_bank: bool):
        """
        Caps the backbone's live KV-cache window to `self.max_active_tokens` (e.g. 64k)
        and spills any earlier overflow tokens into `ExternalShelfBank` for virtual 4M+ context.
        """
        total_len = int(prompt_ids.shape[1])
        if total_len <= self.max_active_tokens:
            return prompt_ids, None, total_len, 0
        overflow_len = total_len - self.max_active_tokens
        overflow_ids = prompt_ids[0, :overflow_len]
        active_ids = prompt_ids[:, -self.max_active_tokens:]
        if use_shelf_bank:
            ctx = self.shelf_bank.temporary_shelves(overflow_ids)
        else:
            ctx = None
        return active_ids, ctx, total_len, overflow_len

    @torch.no_grad()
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
            sess = self.sessions.setdefault(session_id, {"thought_state": None}) if session_id else None
            thought_state = sess["thought_state"] if sess is not None else None

            full_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            prompt_ids, spill_ctx, total_prompt_toks, spilled_toks = self._split_virtual_context(full_ids, use_shelf_bank)
            do_sample = temperature > 0.0
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "logits_to_keep": 1,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p

            def _run_gen():
                return self.model.generate(
                    input_ids=prompt_ids,
                    shelf_bank=self.shelf_bank if use_shelf_bank else None,
                    reasoning_bank=self.reasoning_bank if (use_reasoning_bank and self.reasoning_bank is not None) else None,
                    thought_state=thought_state,
                    return_thought_state=True,
                    **gen_kwargs,
                )

            if spill_ctx is not None:
                with spill_ctx:
                    out_ids, next_thought = _run_gen()
            else:
                out_ids, next_thought = _run_gen()

            completion_ids = out_ids[0, prompt_ids.shape[1]:]
            raw_reply = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
            reply = self._clean_reply(raw_reply)
            reply, finish_reason = self._apply_stop(reply, stop)
            if int(completion_ids.shape[0]) >= max_tokens and reply == self._clean_reply(raw_reply):
                finish_reason = "length"

            if sess is not None:
                sess["thought_state"] = next_thought
                sess["last_text"] = f"{prompt}\n{reply}"
                sess["last_state_key"] = self.model.extract_state_key()

            added_shelves = 0
            if consolidate and use_shelf_bank:
                added_shelves = self._consolidate_surprisal(
                    f"{prompt}\n{reply}", self.args.surprisal_threshold
                )

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            return {
                "text": reply,
                "finish_reason": finish_reason,
                "prompt_tokens": total_prompt_toks,
                "active_tokens": int(prompt_ids.shape[1]),
                "spilled_tokens": spilled_toks,
                "completion_tokens": int(completion_ids.shape[0]),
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
    ):
        """True token-by-token generator for SSE streaming."""
        from transformers import TextIteratorStreamer

        with self.lock:
            sess = self.sessions.setdefault(session_id, {"thought_state": None}) if session_id else None
            thought_state = sess["thought_state"] if sess is not None else None

            full_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            prompt_ids, spill_ctx, total_prompt_toks, spilled_toks = self._split_virtual_context(full_ids, use_shelf_bank)
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            do_sample = temperature > 0.0
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "logits_to_keep": 1,
                "streamer": streamer,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p

            holder: Dict[str, Any] = {}

            def _run():
                try:
                    def _gen():
                        return self.model.generate(
                            input_ids=prompt_ids,
                            shelf_bank=self.shelf_bank if use_shelf_bank else None,
                            reasoning_bank=self.reasoning_bank if (use_reasoning_bank and self.reasoning_bank is not None) else None,
                            thought_state=thought_state,
                            return_thought_state=True,
                            **gen_kwargs,
                        )
                    if spill_ctx is not None:
                        with spill_ctx:
                            out_ids, next_th = _gen()
                    else:
                        out_ids, next_th = _gen()
                    holder["out_ids"] = out_ids
                    holder["next_thought"] = next_th
                except Exception as exc:
                    holder["error"] = exc

            th = threading.Thread(target=_run, daemon=True)
            th.start()

            acc_text = ""
            stops = [stop] if isinstance(stop, str) else ([str(s) for s in stop if s] if stop else [])
            for piece in streamer:
                if not piece:
                    continue
                acc_text += piece
                if stops and any(s in acc_text for s in stops):
                    break
                yield piece

            th.join()
            if "error" in holder:
                raise holder["error"]

            out_ids = holder.get("out_ids")
            comp_len = int(out_ids.shape[1] - prompt_ids.shape[1]) if out_ids is not None else 0
            reply, finish_reason = self._apply_stop(acc_text, stop)
            if comp_len >= max_tokens and reply == acc_text:
                finish_reason = "length"

            if sess is not None and "next_thought" in holder:
                sess["thought_state"] = holder["next_thought"]
                sess["last_text"] = f"{prompt}\n{reply}"
                sess["last_state_key"] = self.model.extract_state_key()

            if consolidate and use_shelf_bank:
                self._consolidate_surprisal(f"{prompt}\n{reply}", self.args.surprisal_threshold)

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            yield {
                "_done": True,
                "finish_reason": finish_reason,
                "prompt_tokens": total_prompt_toks,
                "completion_tokens": comp_len,
            }

    def ingest_text(self, text: str) -> int:
        with self.lock:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            return self.shelf_bank.ingest_tokens(ids, overwrite_oldest=True)

    def verify_last_turn(self, session_id: str, polarity: int, correction: str = "") -> Dict[str, Any]:
        if self.reasoning_bank is None:
            raise RuntimeError("ReasoningBank not configured (pass --reasoning_bank).")
        with self.lock:
            sess = self.sessions.get(session_id)
            if not sess or "last_state_key" not in sess or sess["last_state_key"] is None:
                raise ValueError(f"No prior turn found for session_id='{session_id}'.")
            text = sess["last_text"]
            if polarity < 0:
                text = f"PITFALL: {text}" + (f" | FIX: {correction}" if correction else "")
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            idx = self.reasoning_bank.add_entry(sess["last_state_key"], ids, polarity=polarity, score=1.0)
            return {
                "entry_idx": idx,
                "total_entries": self.reasoning_bank.num_entries,
                "positive": self.reasoning_bank.num_positive,
                "negative": self.reasoning_bank.num_negative,
            }

    def save_banks(self) -> Dict[str, Any]:
        with self.lock:
            self.shelf_bank.save(self.args.shelf_bank)
            saved = {"shelf_bank": self.args.shelf_bank, "active_shelves": self.shelf_bank.num_shelves}
            if self.reasoning_bank is not None and self.args.reasoning_bank:
                self.reasoning_bank.save(self.args.reasoning_bank)
                saved["reasoning_bank"] = self.args.reasoning_bank
                saved["reasoning_entries"] = self.reasoning_bank.num_entries
            return saved

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "base_model": self.args.base_model,
            "adapters": self.args.adapters,
            "graft_layers": list(self.cfg.graft_layers),
            "device": str(self.device),
            "active_window_tokens": self.max_active_tokens,
            "virtual_context_tokens": self.virtual_context_tokens,
            "active_shelves": self.shelf_bank.num_shelves,
            "max_shelves": self.shelf_bank.max_shelves,
            "reasoning_entries": self.reasoning_bank.num_entries if self.reasoning_bank else 0,
            "reasoning_positive": self.reasoning_bank.num_positive if self.reasoning_bank else 0,
            "reasoning_negative": self.reasoning_bank.num_negative if self.reasoning_bank else 0,
        }


def make_handler(engine: ShelfGraftEngine):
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

        def _send_sse_stream(self, req_id: str, model_name: str, is_chat: bool, gen_iter):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()

            created = int(time.time())
            if is_chat:
                first_ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(first_ev)}\n\n".encode("utf-8"))
                self.wfile.flush()

            for item in gen_iter:
                if isinstance(item, dict) and item.get("_done"):
                    if is_chat:
                        end_ev = {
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
                    else:
                        end_ev = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": item["finish_reason"]}],
                        }
                    self.wfile.write(f"data: {json.dumps(end_ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    if is_chat:
                        ev = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": item}, "finish_reason": None}],
                        }
                    else:
                        ev = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": item, "logprobs": None, "finish_reason": None}],
                        }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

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
                "owned_by": "shelf-graft",
                "root": engine.args.base_model,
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

                if path in ("/v1/chat/completions", "/chat/completions"):
                    messages = data.get("messages", [])
                    prompt = engine._format_chat_prompt(messages)
                    req_id = f"chatcmpl-{int(time.time() * 1000)}"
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
                        self._send_sse_stream(req_id, req_model, True, gen_iter)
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
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": req_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": res["text"]},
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
                elif self.path == "/v1/memory/ingest":
                    text = str(data.get("text", ""))
                    added = engine.ingest_text(text)
                    self._send_json(200, {"shelves_added": added, "active_shelves": engine.shelf_bank.num_shelves})
                elif self.path == "/v1/memory/verify":
                    sess_id = str(data.get("session_id", ""))
                    polarity = int(data.get("polarity", 1))
                    correction = str(data.get("correction", ""))
                    self._send_json(200, engine.verify_last_turn(sess_id, polarity, correction))
                elif self.path == "/v1/memory/save":
                    self._send_json(200, engine.save_banks())
                else:
                    self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve Shelf-Grafted Frozen LM with External Memory.")
    parser.add_argument("--base_model", type=str, required=True, help="HF model ID or local model directory (e.g. Nanbeige/Nanbeige4.3-3B)")
    parser.add_argument("--adapters", type=str, required=True, help="Path to tuned adapter checkpoint (.pt)")
    parser.add_argument("--shelf_bank", type=str, required=True, help="Path to ExternalShelfBank checkpoint (.pt)")
    parser.add_argument("--reasoning_bank", type=str, default=None, help="Optional path to ReasoningBank checkpoint (.pt)")
    parser.add_argument("--max_active_tokens", type=int, default=65536, help="Active full-attention KV-cache window before spilling overflow to ExternalShelfBank (default: 65536 = 64k)")
    parser.add_argument("--max_shelves", type=int, default=65536, help="Max shelves capacity in Host RAM (65536 * 64 = 4,194,304 virtual tokens)")
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True, help="Load backbone in 4-bit NF4")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=False, help="Force HF_HUB_OFFLINE=1")
    parser.add_argument("--surprisal_threshold", type=float, default=3.0, help="Surprisal threshold for continuous consolidation")
    parser.add_argument("--auto_consolidate", action=argparse.BooleanOptionalAction, default=False, help="Automatically consolidate surprising turns even when 'consolidate' is omitted")
    parser.add_argument("--use_copy_head", action=argparse.BooleanOptionalAction, default=False, help="Enable experimental CopyPointerHead logit scatter (off by default for clean general chat)")
    parser.add_argument("--use_thought_blackboard", action=argparse.BooleanOptionalAction, default=False, help="Enable LatentThoughtWorkspace during KV-cached serving (off by default to preserve backbone coherence)")
    parser.add_argument("--served_model_name", type=str, default=None, help="Model ID reported by /v1/models (defaults to --base_model)")
    parser.add_argument("--default_max_tokens", type=int, default=2_000_000, help="Default max_tokens when omitted by client (default: 2000000)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    engine = ShelfGraftEngine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[*] Serving '{args.base_model}' on http://{args.host}:{args.port} (shelves={engine.shelf_bank.num_shelves:,})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
