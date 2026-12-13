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

    def extract_and_pin(self, text: str) -> int:
        added = 0
        for pat in self._BIND_PATTERNS:
            for m in pat.finditer(text):
                k, v = m.group(1), m.group(2)
                if k.lower() in ("http", "https", "role", "content", "model", "type", "index"):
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
