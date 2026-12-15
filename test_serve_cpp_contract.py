"""
Fast contract & regression tests for serve_cpp.py (no GPU/GGUF required).
Run: python -m unittest shelf_graft_minicpm5.test_serve_cpp_contract
"""

import json
import sys
import types
import unittest
from unittest.mock import MagicMock

# Provide lightweight stubs if optional runtime deps (llama_cpp, external_shelf_store) aren't on PYTHONPATH
if "llama_cpp" not in sys.modules:
    llama_stub = types.ModuleType("llama_cpp")
    llama_stub.Llama = MagicMock()
    llama_stub.LogitsProcessorList = lambda lst: lst
    llama_stub.StoppingCriteriaList = lambda lst: lst
    sys.modules["llama_cpp"] = llama_stub

if "external_shelf_store" not in sys.modules:
    ess_stub = types.ModuleType("external_shelf_store")
    ess_stub.ExternalShelfBank = MagicMock()
    ess_stub.compute_chunk_landmarks = MagicMock()
    sys.modules["external_shelf_store"] = ess_stub

if "hierarchical_memory" not in sys.modules:
    hm_stub = types.ModuleType("hierarchical_memory")
    hm_stub.SurprisalMemoryGate = MagicMock()
    sys.modules["hierarchical_memory"] = hm_stub

from shelf_graft_minicpm5.serve_cpp import MiniCPM5ShelfGraftEngine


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
        self.assertIn("[Working Memory: alpha = 42]\n<|im_start|>assistant", injected)


if __name__ == "__main__":
    unittest.main()
