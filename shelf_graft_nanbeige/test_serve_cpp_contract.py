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

from shelf_graft_nanbeige.self_modifying_weights import SelfModifyingWeightLayer
from shelf_graft_nanbeige.serve_cpp import ActiveKVState, MiniCPM5ShelfGraftEngine, make_handler


class _FakeWeightsEngine:
    def __init__(self, self_weights):
        self.model_id = "fake-nanbeige"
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
        engine.model_id = "fake-nanbeige"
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
        engine.model_id = "fake-nanbeige"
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


if __name__ == "__main__":
    unittest.main()
