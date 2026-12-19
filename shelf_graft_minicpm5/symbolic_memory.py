"""
symbolic_memory.py - Explicit Symbolic Key-Value Working Memory Slots
=====================================================================
Complements continuous LatentThoughtWorkspace slots with exact, lossless
key-value / constraint bindings (e.g. `alpha = 42`, `beta = 58`) per session.
"""

import re
from typing import Dict, List, Optional


class SymbolicWorkingMemory:
    """Bounded per-session dictionary of exact symbolic key-value bindings."""

    _BIND_PATTERNS = (
        # Matches `alpha = 42`, `X := 100`, `port: 9090`
        re.compile(r"\b([A-Za-z_][A-Za-z0-9_-]{0,31})\s*(?:=|:)\s*([A-Za-z0-9_.\-]{1,48})(?=[,\s.;)\]]|$)"),
    )

    def __init__(self, max_slots: int = 32):
        self.max_slots = max_slots
        self.slots: Dict[str, str] = {}

    _IGNORED_KEYS = {
        "http", "https", "role", "content", "model", "type", "index",
        "name", "path", "file_path", "start_line", "end_line", "command",
        "description", "properties", "required", "parameters", "arguments",
        "tool_call_id", "route", "status", "error", "true", "false",
    }

    def extract_and_pin(self, text: str) -> int:
        # Strip <tools> schema, <|im_start|>system blocks, and [Ephemeral Turn Context] metadata
        # so we don't pin JSON schema fields or agent-prompt examples (e.g. ThemeContext.tsx).
        cleaned = re.sub(r"<\|im_start\|>system\b.*?<\|im_end\|>", " ", text, flags=re.DOTALL)
        cleaned = re.sub(r"<tools>.*?</tools>", " ", cleaned, flags=re.DOTALL)
        cleaned = cleaned.split("[Ephemeral Turn Context", 1)[0]
        # Only inspect the most recent user/assistant tail (avoid re-scanning giant system prompts)
        tail = cleaned[-4096:]
        added = 0
        for pat in self._BIND_PATTERNS:
            for m in pat.finditer(tail):
                k, v = m.group(1), m.group(2)
                if k.lower() in self._IGNORED_KEYS or k.isdigit():
                    continue
                if v.lower() in ("string", "integer", "boolean", "object", "array", "number"):
                    continue
                self.pin(k, v)
                added += 1
        return added

    def pin(self, key: str, value: str):
        if key in self.slots:
            del self.slots[key]
        elif len(self.slots) >= self.max_slots:
            oldest = next(iter(self.slots))
            del self.slots[oldest]
        self.slots[key] = value

    def clear(self):
        self.slots.clear()

    def format_block(self) -> str:
        if not self.slots:
            return ""
        items = ", ".join(f"{k} = {v}" for k, v in self.slots.items())
        return f"[Working Memory: {items}]\n"
