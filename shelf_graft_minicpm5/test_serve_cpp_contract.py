"""
Fast contract & regression tests for serve_cpp.py (no GPU/GGUF required).
Run: python -m unittest shelf_graft_minicpm5.test_serve_cpp_contract
"""

import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import MagicMock

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LMSERVER_DIR = os.path.dirname(_THIS_DIR)
if _LMSERVER_DIR not in sys.path:
    sys.path.insert(0, _LMSERVER_DIR)

# Provide lightweight stubs if optional runtime deps (llama_cpp, external_shelf_store) aren't on PYTHONPATH
if "llama_cpp" not in sys.modules:
    llama_stub = types.ModuleType("llama_cpp")
    llama_stub.Llama = MagicMock()
    llama_stub.LogitsProcessorList = lambda lst: lst
    llama_stub.StoppingCriteriaList = lambda lst: lst
    sys.modules["llama_cpp"] = llama_stub

if "external_shelf_store" not in sys.modules:
    try:
        import external_shelf_store  # noqa: F401
    except ImportError:
        ess_stub = types.ModuleType("external_shelf_store")
        ess_stub.ExternalShelfBank = MagicMock()
        ess_stub.KVShelfStore = MagicMock()
        ess_stub.compute_chunk_landmarks = MagicMock()
        sys.modules["external_shelf_store"] = ess_stub

if "hierarchical_memory" not in sys.modules:
    hm_stub = types.ModuleType("hierarchical_memory")
    hm_stub.SurprisalMemoryGate = MagicMock()
    sys.modules["hierarchical_memory"] = hm_stub

from shelf_graft_minicpm5.self_modifying_weights import SelfModifyingWeightLayer
from shelf_graft_minicpm5.serve_cpp import (
    ActiveKVState,
    MiniCPM5ShelfGraftEngine,
    apply_thinking_level_args,
    build_arg_parser,
    make_handler,
    resolve_thinking_level,
)


class _FakeWeightsEngine:
    def __init__(self, self_weights):
        self.model_id = "fake-minicpm5"
        self.self_weights = self_weights
        self.args = types.SimpleNamespace(
            default_max_tokens=128,
            auto_consolidate=False,
            skip_thinking=True,
        )
        self._hidden = np.linspace(-0.5, 0.5, 16, dtype=np.float32)

    def weights_status(self):
        if self.self_weights is None:
            return {
                "enabled": False,
                "configured": False,
                "error": "SelfModifyingWeightLayer not configured (pass --self_weights).",
            }
        st = self.self_weights.status()
        st["configured"] = True
        return st

    def train_weights_step(
        self,
        session_id=None,
        prompt=None,
        target_text=None,
        correction=None,
        learning_rate=None,
        steps=1,
        kl_weight=None,
        l2_weight=None,
    ):
        target = correction if correction is not None and str(correction).strip() else target_text
        if target is None or not str(target).strip():
            raise ValueError("Either 'target_text' or 'correction' is required.")
        target_token_id = sum(ord(c) for c in str(target)) % self.self_weights.n_vocab
        orig_kl = self.self_weights.kl_weight
        orig_l2 = self.self_weights.l2_weight
        try:
            if kl_weight is not None:
                self.self_weights.kl_weight = float(kl_weight)
            if l2_weight is not None:
                self.self_weights.l2_weight = float(l2_weight)
            metrics = self.self_weights.train_step(
                hidden_state=self._hidden,
                target_token_id=target_token_id,
                steps=max(int(steps or 1), 1),
                lr=float(learning_rate) if learning_rate is not None else None,
            )
        finally:
            self.self_weights.kl_weight = orig_kl
            self.self_weights.l2_weight = orig_l2
        saved_path = self.self_weights.save()
        return {
            "ok": True,
            "step_count": self.self_weights.step_count,
            "loss": metrics.get("loss"),
            "ce_loss": metrics.get("ce_loss"),
            "kl_loss": metrics.get("kl_loss"),
            "l2_loss": metrics.get("l2_loss"),
            "weights_path": saved_path,
        }

    def snapshot_weights(self, label=None):
        snapshot_id = self.self_weights.create_snapshot(label=label)
        snap_dir = self.self_weights.snapshots_dir or ""
        return {
            "ok": True,
            "snapshot_id": snapshot_id,
            "step_count": self.self_weights.step_count,
            "path": os.path.join(snap_dir, f"{snapshot_id}.pt") if snap_dir else "",
        }

    def rollback_weights(self, snapshot_id=None):
        res = self.self_weights.rollback(snapshot_id=snapshot_id)
        return {
            "ok": True,
            "restored_snapshot_id": res.get("snapshot_id"),
            "step_count": res.get("step_count"),
            "weights_path": res.get("weights_path"),
        }


class ServeCppContractTests(unittest.TestCase):
    def test_parse_tool_calls_schema_aware_coercion(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "case_insensitive": {"type": "boolean"},
                        },
                    },
                },
            },
        ]

        # 1. Numeric-looking string stays string when schema says string; integer coerced
        raw = (
            '<function name="read_file">'
            '<param name="path">12345</param>'
            '<param name="start_line">42</param>'
            "</function>"
        )
        clean, calls = MiniCPM5ShelfGraftEngine._parse_tool_calls(raw, tools=tools)
        self.assertEqual(clean, "")
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertIsInstance(args["path"], str)
        self.assertEqual(args["path"], "12345")
        self.assertEqual(args["start_line"], 42)

        # 2. Python-style "True" coerced to boolean; malformed CDATA stripped
        raw2 = (
            '<function name="grep_search">'
            '<param name="query"><![![CDATA[foo & bar]]></param>'
            '<param name="case_insensitive">True</param>'
            "</function>"
        )
        _, calls2 = MiniCPM5ShelfGraftEngine._parse_tool_calls(raw2, tools=tools)
        args2 = json.loads(calls2[0]["function"]["arguments"])
        self.assertEqual(args2["query"], "foo & bar")
        self.assertIs(args2["case_insensitive"], True)

    def test_parse_tool_calls_self_closing_and_unclosed_eof(self):
        raw = '<function name="git_status" />'
        _, calls = MiniCPM5ShelfGraftEngine._parse_tool_calls(raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "git_status")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

        raw_eof = '<function name="list_dir"><param name="path">Code/SPFX</param>'
        _, calls_eof = MiniCPM5ShelfGraftEngine._parse_tool_calls(raw_eof)
        self.assertEqual(len(calls_eof), 1)
        self.assertEqual(json.loads(calls_eof[0]["function"]["arguments"]), {"path": "Code/SPFX"})

    def test_inject_working_memory_preserves_static_system_prefix(self):
        prompt = (
            "<|im_start|>system\nBIG SYSTEM PROMPT + TOOLS<|im_end|>\n"
            "<|im_start|>user\nTask<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        injected = MiniCPM5ShelfGraftEngine._inject_working_memory(
            prompt, "[Working Memory: alpha = 42]\n"
        )
        self.assertTrue(
            injected.startswith("<|im_start|>system\nBIG SYSTEM PROMPT + TOOLS<|im_end|>")
        )
        self.assertIn(
            "<|im_start|>system\n<working_memory>\n[Working Memory: alpha = 42]\n</working_memory><|im_end|>\n<|im_start|>assistant",
            injected,
        )


class WeightsHttpContractTests(unittest.TestCase):
    def _request_json(self, base_url, method, path, payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(f"{base_url}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_weights_http_lifecycle_status_snapshot_train_rollback(self):
        torch.manual_seed(2026)
        with tempfile.TemporaryDirectory() as tmpdir:
            weights_path = os.path.join(tmpdir, "self_modified_weights.pt")
            snap_dir = os.path.join(tmpdir, "snapshots")
            layer = SelfModifyingWeightLayer(
                n_embd=16,
                n_vocab=32,
                d_fast=8,
                kl_weight=0.1,
                l2_weight=1e-3,
                lr=5e-2,
                device="cpu",
                weights_path=weights_path,
                snapshots_dir=snap_dir,
            )
            engine = _FakeWeightsEngine(layer)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                status_code, status_body = self._request_json(base_url, "GET", "/v1/weights/status")
                self.assertEqual(status_code, 200)
                self.assertTrue(status_body["configured"])
                self.assertTrue(status_body["enabled"])
                self.assertEqual(status_body["step_count"], 0)
                self.assertGreater(status_body["param_count"], 0)

                snap_code, snap_body = self._request_json(
                    base_url, "POST", "/v1/weights/snapshot", {"label": "baseline"}
                )
                self.assertEqual(snap_code, 200)
                self.assertTrue(snap_body["ok"])
                snap_id = snap_body["snapshot_id"]
                self.assertTrue(os.path.exists(snap_body["path"]))

                pre_step_weights = {
                    name: param.detach().clone()
                    for name, param in layer.named_parameters()
                }

                bad_code, bad_body = self._request_json(
                    base_url, "POST", "/v1/weights/train_step", {"prompt": "hello"}
                )
                self.assertEqual(bad_code, 400)
                self.assertFalse(bad_body["ok"])

                t1_code, t1_body = self._request_json(
                    base_url,
                    "POST",
                    "/v1/weights/train_step",
                    {"prompt": "hello", "correction": "world", "steps": 3, "learning_rate": 0.05},
                )
                self.assertEqual(t1_code, 200)
                self.assertTrue(t1_body["ok"])
                self.assertEqual(t1_body["step_count"], 3)
                self.assertTrue(os.path.exists(t1_body["weights_path"]))

                t2_code, t2_body = self._request_json(
                    base_url,
                    "POST",
                    "/v1/weights/train_step",
                    {"prompt": "hello", "correction": "world", "steps": 6, "learning_rate": 0.05},
                )
                self.assertEqual(t2_code, 200)
                self.assertEqual(t2_body["step_count"], 9)
                self.assertLess(t2_body["ce_loss"], t1_body["ce_loss"])
                self.assertTrue(math.isfinite(t2_body["kl_loss"]))
                self.assertTrue(math.isfinite(t2_body["l2_loss"]))
                self.assertGreaterEqual(t2_body["kl_loss"], 0.0)
                self.assertGreaterEqual(t2_body["l2_loss"], 0.0)

                rb_code, rb_body = self._request_json(
                    base_url,
                    "POST",
                    "/v1/weights/rollback",
                    {"snapshot_id": snap_id},
                )
                self.assertEqual(rb_code, 200)
                self.assertTrue(rb_body["ok"])
                self.assertEqual(rb_body["restored_snapshot_id"], snap_id)
                self.assertEqual(rb_body["step_count"], 0)
                self.assertEqual(layer.step_count, 0)

                for name, param in layer.named_parameters():
                    self.assertTrue(
                        torch.allclose(param, pre_step_weights[name]),
                        f"Weight mismatch after HTTP rollback: {name}",
                    )
            finally:
                server.shutdown()
                server.server_close()

    def test_weights_endpoints_return_503_when_unconfigured(self):
        engine = _FakeWeightsEngine(None)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            code, body = self._request_json(base_url, "GET", "/v1/weights/status")
            self.assertEqual(code, 503)
            self.assertFalse(body["configured"])
        finally:
            server.shutdown()
            server.server_close()


class KvPagingContractTests(unittest.TestCase):
    def _request_json(self, base_url, method, path, payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(f"{base_url}{path}", data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_health_reports_kv_paging_telemetry_and_http_usage(self):
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.model_id = "fake-minicpm5"
        engine.n_embd = 2048
        engine.n_vocab = 32000
        engine.max_active_tokens = 32768
        engine.virtual_context_tokens = 8388608
        engine.kv_paging_mode = "kv"
        engine.kv_lib = types.SimpleNamespace(has_kv_shelf_api=lambda: True)
        engine.kv_store = types.SimpleNamespace(
            current_ram_bytes=2 * 1024 * 1024,
            current_disk_bytes=1 * 1024 * 1024,
            clear_session=lambda session_id: 0,
        )
        engine.shelf_bank = types.SimpleNamespace(
            num_shelves=12,
            max_shelves=131072,
            key_quant="int8",
            token_dtype="int32",
            memory_footprint_bytes=lambda: {"host_total_bytes": 4 * 1024 * 1024},
        )
        engine.reasoning_bank = None
        engine.self_weights = None
        engine.args = types.SimpleNamespace(
            gguf_path="fake.gguf",
            default_max_tokens=128,
            auto_consolidate=False,
            skip_thinking=True,
            max_kv_ram_mb=4096.0,
            kv_paging_mode="kv",
            kv_evict_block=2048,
        )
        engine._active_kv_session_id = "sess-1"
        engine._kv_states = {
            "sess-1": ActiveKVState(
                kv_shelves_paged=5,
                evictions_count=2,
                recall_len=128,
                total_decoded_tokens=4096,
                last_delta_decoded=64,
            )
        }
        engine.format_chat_prompt = lambda messages, tools=None, skip_thinking=False: "prompt"
        engine.generate_text = lambda **kwargs: {
            "text": "ok",
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "finish_reason": "stop",
            "virtual_context_tokens": 100,
            "active_shelves": 12,
            "shelves_added": 0,
            "kv_shelves_paged": 5,
            "tool_calls": [],
        }

        health = engine.health()
        self.assertEqual(health["kv_paging_mode"], "kv")
        self.assertTrue(health["kv_shelf_api"])
        self.assertEqual(health["kv_store_ram_mb"], 2.0)
        self.assertEqual(health["kv_store_disk_mb"], 1.0)
        self.assertEqual(health["kv_evictions"], 2)
        self.assertEqual(health["kv_shelves_paged"], 5)
        self.assertEqual(health["kv_recall_len"], 128)
        self.assertEqual(health["total_decoded_tokens"], 4096)
        self.assertEqual(health["last_delta_decoded"], 64)

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            code, h_body = self._request_json(base_url, "GET", "/health")
            self.assertEqual(code, 200)
            self.assertEqual(h_body["kv_shelves_paged"], 5)
            self.assertEqual(h_body["kv_paging_mode"], "kv")

            c_code, c_body = self._request_json(
                base_url,
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            self.assertEqual(c_code, 200)
            self.assertEqual(c_body["memory"]["active_shelves"], 12)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_parser_defines_kv_paging_flags(self):
        serve_path = os.path.join(_THIS_DIR, "serve_cpp.py")
        with open(serve_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"--max_kv_ram_mb"', src)
        self.assertIn("default=4096.0", src)
        self.assertIn('"--kv_paging_mode"', src)
        self.assertIn('choices=["kv", "text_fallback"]', src)
        self.assertIn('"--kv_evict_block"', src)
        self.assertIn("default=2048", src)
        self.assertIn('"--kv_recall_band"', src)

    def test_memory_query_http_contract(self):
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.model_id = "fake-minicpm5"
        engine.args = types.SimpleNamespace(
            default_max_tokens=128,
            auto_consolidate=False,
            skip_thinking=True,
        )
        engine.self_weights = None
        captured = {}

        def _fake_query(session_id=None, query="", top_k=8, include_global=False):
            captured["args"] = (session_id, query, top_k, include_global)
            return {
                "ok": True,
                "matches": [
                    {
                        "shelf_idx": 3,
                        "score": 2.9,
                        "session_id": session_id or "",
                        "text": "recalled shelf snippet",
                    }
                ],
                "summary_text": "recalled shelf snippet",
            }

        engine.query_memory_shelves = _fake_query

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            code, body = self._request_json(
                base_url,
                "POST",
                "/v1/memory/query",
                {
                    "session_id": "sess-42",
                    "query": "what did we decide",
                    "top_k": 4,
                    "include_global": False,
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(body["ok"])
            self.assertIsInstance(body["matches"], list)
            self.assertEqual(len(body["matches"]), 1)
            self.assertEqual(body["matches"][0]["shelf_idx"], 3)
            self.assertEqual(body["matches"][0]["session_id"], "sess-42")
            self.assertIsInstance(body["summary_text"], str)
            self.assertEqual(body["summary_text"], "recalled shelf snippet")
            self.assertEqual(captured["args"], ("sess-42", "what did we decide", 4, False))
        finally:
            server.shutdown()
            server.server_close()


class BlockRoutingContractTests(unittest.TestCase):
    def test_cli_parser_defines_block_routing_flags(self):
        serve_path = os.path.join(_THIS_DIR, "serve_cpp.py")
        with open(serve_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"--kv_block_routing"', src)
        self.assertIn('"--kv_block_top_k"', src)

    def test_evict_middle_and_pull_cb_block_routing_contract(self):
        import ctypes

        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.n_vocab = 32000
        engine.max_active_tokens = 1024
        engine.kv_block_routing = True
        engine.args = types.SimpleNamespace(kv_evict_block=64)
        engine.llm = types.SimpleNamespace(_ctx=types.SimpleNamespace(ctx=ctypes.c_void_p(0x1234)))

        written_bk = []
        stored_kv = {}
        export_bk_calls = []
        import_calls = []

        engine.kv_lib = types.SimpleNamespace(
            has_block_routing=True,
            export_range=lambda ctx, seq, p0, p1: b"KV_BYTES" * 8,
            export_block_keys=lambda ctx, seq, p0, p1: (
                export_bk_calls.append((seq, p0, p1)),
                (
                    np.zeros((2, 2, 4), dtype=np.float16),
                    np.ones((2, 2, 4), dtype=np.float16),
                    np.full((2, 2, 4), 0.5, dtype=np.float16),
                    2,
                    2,
                    4,
                ),
            )[1],
            window_slide=lambda ctx, seq, p0, p1: 0,
            import_range=lambda ctx, seq, dst_p0, data, rope_shift: (
                import_calls.append((seq, dst_p0, data, rope_shift)),
                len(data),
            )[1],
        )
        engine.shelf_bank = types.SimpleNamespace(
            chunk_size=64,
            d_key=32,
            has_block_keys=True,
            num_shelves=0,
            tokens=torch.arange(1000, 1000 + 64, dtype=torch.long).unsqueeze(0),
            add_shelves=lambda key, tok, overwrite_oldest=True, session_id="", chunk_group_id=-1: 0,
            write_block_keys=lambda **kw: written_bk.append(kw),
        )
        engine.kv_store = types.SimpleNamespace(
            put=lambda **kw: stored_kv.__setitem__(
                kw["shelf_id"], (kw["kv_bytes"], kw["orig_p0"], kw["orig_p1"], kw["n_tokens"])
            ),
            get=lambda sid: stored_kv.get(sid),
        )

        kv_state = ActiveKVState(
            active_tokens=[100] * 128 + list(range(1000, 1256)),
            sys_end=128,
            session_id="sess-contract",
        )
        engine._kv_states = {"sess-contract": kv_state}
        engine._active_kv_session_id = "sess-contract"

        ok = engine._evict_middle_kv_chunk(
            engine.llm._ctx.ctx, kv_state, max_keep=512, use_shelf_bank=True
        )
        self.assertTrue(ok)
        self.assertEqual(export_bk_calls, [(0, 128, 192)])
        self.assertEqual(len(written_bk), 1)
        self.assertEqual(written_bk[0]["shelf_id"], 0)
        self.assertEqual(written_bk[0]["orig_p0"], 128)

        # Invoke pull_cb for shelf 0; second call with same shelf 0 should be a no-op
        arr = (ctypes.c_int32 * 1)(0)
        self.assertTrue(engine._on_block_router_pull(None, 0, arr, 1, 256))
        self.assertFalse(engine._on_block_router_pull(None, 0, arr, 1, 320))
        self.assertEqual(kv_state.recall_shelf_ids, [0])
        self.assertEqual(kv_state.recall_len, 64)
        self.assertEqual(kv_state.kv_shelves_paged, 1)
        self.assertEqual(len(import_calls), 1)
        self.assertEqual(import_calls[0][1], 256)
        self.assertEqual(import_calls[0][3], 256 - 128)


class ThinkingLevelContractTests(unittest.TestCase):
    def test_resolve_thinking_level_presets(self):
        self.assertEqual(resolve_thinking_level("off"), (True, 0))
        self.assertEqual(resolve_thinking_level("none"), (True, 0))
        self.assertEqual(resolve_thinking_level("minimal"), (True, 0))
        self.assertEqual(resolve_thinking_level("LOW"), (False, 256))
        self.assertEqual(resolve_thinking_level("medium"), (False, 768))
        self.assertEqual(resolve_thinking_level("high"), (False, 2048))
        self.assertEqual(resolve_thinking_level("unlimited"), (False, 0))
        self.assertIsNone(resolve_thinking_level(None))
        self.assertIsNone(resolve_thinking_level(""))
        self.assertIsNone(resolve_thinking_level("unknown"))

    def test_cli_thinking_level_parsing_and_overrides(self):
        parser = build_arg_parser()
        base = ["--gguf_path", "m.gguf", "--shelf_bank", "s.pt"]

        cases = [
            ("off", True, 0),
            ("low", False, 256),
            ("medium", False, 768),
            ("high", False, 2048),
            ("unlimited", False, 0),
        ]
        for level, exp_skip, exp_budget in cases:
            # Verify --thinking_level overrides --skip_thinking / --max_think_tokens
            args = parser.parse_args(
                base + ["--skip_thinking", "--max_think_tokens", "999", "--thinking_level", level]
            )
            apply_thinking_level_args(args)
            self.assertEqual(args.thinking_level, level)
            self.assertIs(args.skip_thinking, exp_skip)
            self.assertEqual(args.max_think_tokens, exp_budget)

        # Without --thinking_level, explicit flags are preserved
        args_default = parser.parse_args(base + ["--no-skip_thinking", "--max_think_tokens", "1024"])
        apply_thinking_level_args(args_default)
        self.assertIsNone(args_default.thinking_level)
        self.assertIs(args_default.skip_thinking, False)
        self.assertEqual(args_default.max_think_tokens, 1024)

    def test_per_request_thinking_level_and_reasoning_effort_override(self):
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.model_id = "fake-minicpm5"
        engine.chat_format = "qwen4"
        engine.self_weights = None
        engine.args = types.SimpleNamespace(
            default_max_tokens=128,
            auto_consolidate=False,
            skip_thinking=True,
            max_think_tokens=0,
            thinking_level="off",
        )
        captured = []
        engine._format_chat_prompt = lambda messages, tools=None, skip_thinking=False: (
            captured.append(("prompt", skip_thinking)),
            "prompt",
        )[1]
        engine.generate_text = lambda **kwargs: (
            captured.append(("gen", kwargs.get("max_think_tokens_override"))),
            {
                "text": "ok",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "virtual_context_tokens": 10,
                "active_shelves": 0,
                "shelves_added": 0,
            },
        )[1]

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            for payload, exp_skip, exp_override in [
                ({"messages": [{"role": "user", "content": "hi"}], "thinking_level": "medium"}, False, 768),
                ({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"}, False, 2048),
                ({"messages": [{"role": "user", "content": "hi"}], "thinking_level": "unlimited"}, False, 0),
                ({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "minimal"}, True, 0),
            ]:
                captured.clear()
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertEqual(captured, [("prompt", exp_skip), ("gen", exp_override)])
        finally:
            server.shutdown()
            server.server_close()


class Qwen4ContractTests(unittest.TestCase):
    def test_cli_parser_defines_chat_format_and_n_seq_max_flags(self):
        serve_path = os.path.join(_THIS_DIR, "serve_cpp.py")
        with open(serve_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"--chat_format"', src)
        self.assertIn('choices=["auto", "minicpm5", "qwen4"]', src)
        self.assertIn('"--n_seq_max"', src)
        self.assertIn("default=1", src)

    def test_resolve_chat_format_auto_detection(self):
        self.assertEqual(
            MiniCPM5ShelfGraftEngine._resolve_chat_format(
                "auto",
                {"general.architecture": "qwen4exp", "tokenizer.chat_template": "{{ messages }}"},
            ),
            "qwen4",
        )
        self.assertEqual(
            MiniCPM5ShelfGraftEngine._resolve_chat_format(
                "auto",
                {"general.architecture": "qwen4"},
            ),
            "qwen4",
        )
        self.assertEqual(
            MiniCPM5ShelfGraftEngine._resolve_chat_format(
                "auto",
                {"general.architecture": "minicpm5_moe"},
            ),
            "minicpm5",
        )
        self.assertEqual(
            MiniCPM5ShelfGraftEngine._resolve_chat_format(
                "auto",
                {"general.architecture": "nanbeige"},
            ),
            "minicpm5",
        )
        self.assertEqual(
            MiniCPM5ShelfGraftEngine._resolve_chat_format(
                "minicpm5",
                {"general.architecture": "qwen4exp"},
            ),
            "minicpm5",
        )
        self.assertEqual(
            MiniCPM5ShelfGraftEngine._resolve_chat_format(
                "qwen4",
                {"general.architecture": "minicpm5_moe"},
            ),
            "qwen4",
        )

    def test_qwen4_prompt_formatting_jinja_and_fallback_preserve_minicpm5(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Read foo.py"},
            {
                "role": "assistant",
                "content": "<think>\nChecking file\n</think>\n",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "foo.py"}'},
                    }
                ],
            },
            {"role": "tool", "name": "read_file", "tool_call_id": "call_1", "content": "print(1)"},
        ]

        # Fallback path (no Jinja template)
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.chat_format = "qwen4"
        engine._chat_template_str = None
        engine._jinja_warned = False

        rendered_think = engine._format_chat_prompt(messages, tools=tools, skip_thinking=False)
        self.assertIn("<|im_start|>system\nYou are helpful.", rendered_think)
        self.assertIn("<|im_end|>", rendered_think)
        self.assertIn("<tool_call>\n<function=read_file>\n<parameter=path>\nfoo.py\n</parameter>\n</function>\n</tool_call>", rendered_think)
        self.assertIn("<|im_start|>user\n<tool_response>\nprint(1)\n</tool_response><|im_end|>", rendered_think)
        self.assertTrue(rendered_think.endswith("<|im_start|>assistant\n<think>\n"))

        rendered_no_think = engine._format_chat_prompt(messages, tools=tools, skip_thinking=True)
        self.assertTrue(rendered_no_think.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        # Mock Jinja template path
        engine._chat_template_str = (
            "{%- for m in messages -%}"
            "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}"
            "<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}"
            "{%- endif -%}"
        )
        jinja_rendered = engine._format_chat_prompt(messages, tools=tools, skip_thinking=False)
        self.assertIn("<|im_start|>system\nYou are helpful.<|im_end|>", jinja_rendered)
        self.assertIn("<|im_start|>tool\nprint(1)<|im_end|>", jinja_rendered)
        self.assertTrue(jinja_rendered.endswith("<|im_start|>assistant\n<think>\n"))

        # MiniCPM5 formatting remains intact
        engine.chat_format = "minicpm5"
        mc_rendered = engine._format_chat_prompt(messages, tools=tools, skip_thinking=False)
        self.assertIn('<function name="read_file"><param name="path">foo.py</param></function>', mc_rendered)
        self.assertIn("<|im_start|>user\n<tool_response>\nprint(1)\n</tool_response><|im_end|>", mc_rendered)

    def test_qwen4_parse_tool_calls_xml_and_json_with_schema_coercion(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                        },
                    },
                },
            }
        ]

        raw_xml = (
            "Let me check that.\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\n12345\n</parameter>\n"
            "<parameter=start_line>\n42\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        clean_xml, calls_xml = MiniCPM5ShelfGraftEngine._parse_tool_calls(
            raw_xml, tools=tools, chat_format="qwen4"
        )
        self.assertEqual(clean_xml, "Let me check that.")
        self.assertEqual(len(calls_xml), 1)
        self.assertEqual(calls_xml[0]["function"]["name"], "read_file")
        args_xml = json.loads(calls_xml[0]["function"]["arguments"])
        self.assertIsInstance(args_xml["path"], str)
        self.assertEqual(args_xml["path"], "12345")
        self.assertEqual(args_xml["start_line"], 42)

        raw_json = (
            '<tool_call>{"name": "read_file", "arguments": {"path": "987", "start_line": "17"}}</tool_call>'
        )
        clean_json, calls_json = MiniCPM5ShelfGraftEngine._parse_tool_calls(
            raw_json, tools=tools, chat_format="qwen4"
        )
        self.assertEqual(clean_json, "")
        self.assertEqual(len(calls_json), 1)
        args_json = json.loads(calls_json[0]["function"]["arguments"])
        self.assertEqual(args_json["path"], "987")
        self.assertEqual(args_json["start_line"], 17)

    def test_qwen4_inject_working_memory_and_find_sys_end(self):
        prompt = (
            "<|im_start|>system\nSTATIC SYSTEM + TOOLS<|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nresult\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        injected = MiniCPM5ShelfGraftEngine._inject_working_memory(
            prompt, "[Working Memory: qwen4 = ok]\n"
        )
        self.assertTrue(
            injected.startswith("<|im_start|>system\nSTATIC SYSTEM + TOOLS<|im_end|>\n")
        )
        self.assertIn(
            "<|im_start|>system\n<working_memory>\n[Working Memory: qwen4 = ok]\n</working_memory><|im_end|>\n<|im_start|>user\n<tool_response>",
            injected,
        )

        # _find_sys_end should pin up to the 2nd <|im_end|> token when available
        im_end_id = 248046
        tokens = [1, 2, 3, im_end_id, 4, 5, im_end_id, 6, 7, 8]
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.llm = types.SimpleNamespace(tokenize=lambda b, add_bos=False, special=True: [im_end_id])
        self.assertEqual(engine._find_sys_end(tokens, max_keep=512), 7)

    def test_hybrid_recurrent_partial_seq_rm_falls_back_to_full_reset(self):
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.sidecar = None
        engine.self_weights = None
        engine.kv_block_routing = False
        engine._configure_block_routing = lambda ctx_ptr, sys_end=0: None
        engine._set_embeddings = lambda ctx_ptr, enabled: None
        engine._find_sys_end = lambda toks, max_keep: 4
        engine._split_stable_and_ephemeral = lambda full_toks, sys_end: (full_toks[sys_end:-2], full_toks[-2:])

        seq_rm_calls = []
        decoded_batches = []

        def fake_seq_rm(ctx_ptr, seq_id, p0, p1):
            seq_rm_calls.append((seq_id, p0, p1))
            return p0 == -1

        def fake_decode_tokens(ctx_ptr, tokens, start_pos, seq_id=0, n_batch=512, logits_last_only=False):
            decoded_batches.append((start_pos, list(tokens)))
            return 0

        engine.kv_lib = types.SimpleNamespace(
            seq_rm=fake_seq_rm,
            decode_tokens=fake_decode_tokens,
        )

        # Existing KV state has sys=[1,2,3,4], history=[10,11,12], ephemeral=[20,21]
        kv_state = ActiveKVState(
            session_id="sess-hybrid",
            active_tokens=[1, 2, 3, 4, 10, 11, 12, 20, 21],
            sys_end=4,
            history_len=3,
            recall_len=0,
        )
        # New prompt diverges in history at pos 6 (12 -> 99) and has new ephemeral [30, 31]
        full_toks = [1, 2, 3, 4, 10, 11, 99, 30, 31]

        delta, v_off = engine._prepare_kv_for_prompt(
            ctx_ptr=object(),
            kv_state=kv_state,
            full_toks=full_toks,
            max_keep=512,
            use_shelf_bank=False,
        )

        self.assertEqual(delta, len(full_toks))
        self.assertEqual(v_off, 0)
        self.assertEqual(kv_state.active_tokens, full_toks)
        self.assertEqual(kv_state.history_len, 3)
        self.assertEqual(seq_rm_calls, [(0, 6, -1), (0, -1, -1)])
        self.assertEqual(decoded_batches, [(0, [1, 2, 3, 4, 10, 11, 99]), (7, [30, 31])])

    def test_evict_middle_kv_chunk_window_slide_unsupported_archives_and_reprefills(self):
        import ctypes

        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.n_vocab = 32000
        engine.max_active_tokens = 1024
        engine.kv_block_routing = False
        engine.args = types.SimpleNamespace(kv_evict_block=64)
        engine.llm = types.SimpleNamespace(_ctx=types.SimpleNamespace(ctx=ctypes.c_void_p(0x1234)))

        set_emb_calls = []
        engine._set_embeddings = lambda ctx_ptr, enabled: set_emb_calls.append(enabled)

        seq_rm_calls = []
        decoded_batches = []
        stored_kv = {}

        engine.kv_lib = types.SimpleNamespace(
            has_block_routing=False,
            export_range=lambda ctx, seq, p0, p1: b"KV_BYTES" * 8,
            window_slide=lambda ctx, seq, p0, p1: -3,
            seq_rm=lambda ctx, seq, p0, p1: (seq_rm_calls.append((seq, p0, p1)), True)[1],
            decode_tokens=lambda ctx, tokens, start_pos, seq_id=0, n_batch=512, logits_last_only=False: (
                decoded_batches.append((start_pos, list(tokens), seq_id, n_batch, logits_last_only)),
                0,
            )[1],
        )
        engine.shelf_bank = types.SimpleNamespace(
            chunk_size=64,
            d_key=32,
            has_block_keys=False,
            add_shelves=lambda key, tok, overwrite_oldest=True, session_id="", chunk_group_id=-1: 7,
        )
        engine.kv_store = types.SimpleNamespace(
            put=lambda **kw: stored_kv.__setitem__(
                kw["shelf_id"], (kw["kv_bytes"], kw["orig_p0"], kw["orig_p1"], kw["n_tokens"])
            ),
        )

        sys_tokens = [100] * 128
        evict_tokens = list(range(1000, 1064))
        tail_tokens = list(range(2000, 2192))
        kv_state = ActiveKVState(
            active_tokens=sys_tokens + evict_tokens + tail_tokens,
            sys_end=128,
            session_id="sess-evict-fallback",
        )

        ok = engine._evict_middle_kv_chunk(
            engine.llm._ctx.ctx, kv_state, max_keep=512, use_shelf_bank=True
        )
        self.assertTrue(ok)
        self.assertIn(7, stored_kv)
        self.assertEqual(stored_kv[7][1:], (128, 192, 64))
        self.assertEqual(kv_state.evicted_ranges, [(7, 128, 192)])
        self.assertEqual(seq_rm_calls, [(0, -1, -1)])
        self.assertEqual(set_emb_calls, [False])
        expected_kept = sys_tokens + tail_tokens
        self.assertEqual(decoded_batches, [(0, expected_kept, 0, len(expected_kept), True)])
        self.assertEqual(kv_state.active_tokens, expected_kept)


class ReasoningContentContractTests(unittest.TestCase):
    def _make_reasoning_engine(self, non_stream_raw="step 1\n</think>\n\nHello!", stream_pieces=None):
        engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
        engine.lock = threading.RLock()
        engine.sessions = {}
        engine.model_id = "fake-qwen4"
        engine.chat_format = "qwen4"
        engine._chat_template_str = None
        engine._jinja_warned = False
        engine.self_weights = None
        engine.reasoning_bank = None
        engine.shelf_bank = types.SimpleNamespace(num_shelves=0)
        engine.args = types.SimpleNamespace(
            default_max_tokens=128,
            auto_consolidate=False,
            skip_thinking=False,
            max_think_tokens=0,
            thinking_level="high",
            repeat_penalty=1.0,
        )
        engine._use_kv_paging = lambda: False
        engine._split_virtual_context = lambda full_toks, use_shelf_bank: (
            full_toks,
            None,
            len(full_toks),
            0,
        )
        engine._build_logits_processor = lambda *args, **kwargs: None

        state = {"non_stream_raw": non_stream_raw, "stream_pieces": list(stream_pieces or [])}

        def _create_completion(**kwargs):
            if kwargs.get("stream"):
                def _gen():
                    for piece in state["stream_pieces"]:
                        yield {"choices": [{"text": piece, "finish_reason": None}]}
                    yield {"choices": [{"text": "", "finish_reason": "stop"}]}

                return _gen()
            return {
                "choices": [{"text": state["non_stream_raw"], "finish_reason": "stop"}],
                "usage": {"completion_tokens": 5},
            }

        engine.llm = types.SimpleNamespace(
            tokenize=lambda b, add_bos=True, special=True: [1, 2, 3],
            create_completion=_create_completion,
        )
        return engine, state

    def _start_server(self, engine):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        server.daemon_threads = True
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        thread.start()
        return server, thread, f"http://127.0.0.1:{port}"

    def _stop_server(self, server, thread):
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    def _post_json(self, base_url, path, payload):
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Connection": "close"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_sse(self, base_url, path, payload):
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Connection": "close"},
            method="POST",
        )
        events = []
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: "):]
                if data_str == "[DONE]":
                    break
                events.append(json.loads(data_str))
        return events

    def test_non_streaming_reasoning_content_enabled_and_disabled(self):
        engine, state = self._make_reasoning_engine(non_stream_raw="step 1\n</think>\n\nHello!")
        server, thread, base_url = self._start_server(engine)
        try:
            code, body = self._post_json(
                base_url,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            self.assertEqual(code, 200)
            msg = body["choices"][0]["message"]
            self.assertEqual(msg["reasoning_content"], "step 1")
            self.assertEqual(msg["content"], "Hello!")
            self.assertNotIn("<think>", msg["content"])
            self.assertNotIn("</think>", msg["content"])

            state["non_stream_raw"] = "Hello!"
            code2, body2 = self._post_json(
                base_url,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                    "enable_thinking": False,
                },
            )
            self.assertEqual(code2, 200)
            msg2 = body2["choices"][0]["message"]
            self.assertEqual(msg2["content"], "Hello!")
            self.assertFalse(msg2.get("reasoning_content"))
        finally:
            self._stop_server(server, thread)

    def test_streaming_sse_delta_reasoning_content_and_mid_thought_eof(self):
        engine, state = self._make_reasoning_engine(
            stream_pieces=["step ", "1\n</think>\n\nHello", "!"]
        )
        server, thread, base_url = self._start_server(engine)
        try:
            events = self._post_sse(
                base_url,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            reasoning_parts = []
            content_parts = []
            for ev in events:
                delta = ev["choices"][0].get("delta", {})
                if "reasoning_content" in delta:
                    reasoning_parts.append(delta["reasoning_content"])
                if "content" in delta and delta["content"] is not None:
                    self.assertNotIn("<think>", delta["content"])
                    self.assertNotIn("</think>", delta["content"])
                    content_parts.append(delta["content"])

            self.assertEqual("".join(reasoning_parts), "step 1\n")
            self.assertEqual("".join(content_parts), "Hello!")

            state["stream_pieces"] = ["partial ", "thought without close"]
            events_eof = self._post_sse(
                base_url,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            eof_reasoning = []
            eof_content = []
            for ev in events_eof:
                delta = ev["choices"][0].get("delta", {})
                if "reasoning_content" in delta:
                    eof_reasoning.append(delta["reasoning_content"])
                if "content" in delta and delta["content"] is not None:
                    eof_content.append(delta["content"])

            self.assertEqual("".join(eof_reasoning), "partial thought without close")
            self.assertEqual("".join(eof_content), "")
        finally:
            self._stop_server(server, thread)


if __name__ == "__main__":
    unittest.main()
