"""
loop_breaker.py - Online Repetition & Cycle Breaker for Local Small LLMs
=======================================================================
Detects and breaks token/phrase repetition loops at decode time via logit
intervention without hurting normal prose, code, or structured output:

  1. Exact Periodic Cycle Detection (p = 1..24):
     Catches loops like `2026-12-13 2026-12-13 2026-12-13 ...` as soon as
     a period-p cycle repeats (3x for p<=3, 2x for p>=4) and hard-bans
     the next token in the cycle (`scores[next_tok] = -1e9`).
  2. Sliding N-gram Repeat Guard (n = 8 over recent generated tokens):
     Prevents any 8-token sequence from repeating verbatim within the
     current generation window.
  3. Escalating Escape Hatch:
     If a generation triggers multiple loop breaks, boosts newline / EOS /
     `</think>` tokens so the model exits a stuck reasoning monologue cleanly.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np


class LoopBreaker:
    """Stateful per-generation logit processor that detects and breaks loops."""

    def __init__(
        self,
        prompt_len: int,
        ngram_size: int = 16,
        max_period: int = 24,
        window_size: int = 512,
        escape_token_ids: Optional[Sequence[int]] = None,
        eos_token_id: Optional[int] = None,
        penalty: float = 1e6,
        prior_think_tokens: Optional[Sequence[int]] = None,
        echo_ngram_size: int = 20,
    ):
        self.prompt_len = int(prompt_len)
        self.ngram_size = max(4, int(ngram_size))
        self.max_period = max(2, int(max_period))
        self.window_size = max(64, int(window_size))
        self.escape_token_ids = [int(t) for t in (escape_token_ids or []) if int(t) >= 0]
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None and eos_token_id >= 0 else None
        self.penalty = float(penalty)
        self.breaks_triggered = 0
        self.echo_ngram_size = max(8, int(echo_ngram_size))
        self._prior_ngrams: Dict[Tuple[int, ...], Set[int]] = {}
        if prior_think_tokens:
            ptoks = [int(t) for t in prior_think_tokens]
            k = self.echo_ngram_size - 1
            if len(ptoks) > k:
                for i in range(len(ptoks) - k):
                    key = tuple(ptoks[i : i + k])
                    self._prior_ngrams.setdefault(key, set()).add(ptoks[i + k])

    def _apply_to_gen(self, gen: Sequence[int], scores: np.ndarray) -> np.ndarray:
        n_gen = len(gen)
        if n_gen < 4:
            return scores

        vocab_len = len(scores)
        banned = set()

        # 1. Exact periodic cycle detection (p = 1 .. max_period)
        max_p = min(self.max_period, n_gen // 3)
        for p in range(1, max_p + 1):
            reps_needed = 4 if p <= 3 else 3
            if n_gen >= p * reps_needed:
                tail = gen[-p:]
                matched = True
                for r in range(2, reps_needed + 1):
                    seg = gen[-r * p : -(r - 1) * p]
                    if list(seg) != list(tail):
                        matched = False
                        break
                if matched:
                    # Next token in the cycle would be gen[-p]
                    banned.add(int(gen[-p]))

        # 2. Sliding N-gram repeat guard over recent generated tokens
        n = self.ngram_size
        if n_gen >= n:
            recent = list(gen[-self.window_size :])
            prefix = recent[-(n - 1) :]
            limit = len(recent) - n
            for i in range(limit + 1):
                if recent[i : i + n - 1] == prefix:
                    banned.add(int(recent[i + n - 1]))

        # 3. Cross-turn <think> echo guard (prevents verbatim multi-turn reasoning loops)
        if self._prior_ngrams and n_gen >= self.echo_ngram_size - 1:
            ekey = tuple(int(t) for t in gen[-(self.echo_ngram_size - 1) :])
            echo_next = self._prior_ngrams.get(ekey)
            if echo_next:
                banned.update(echo_next)

        if banned:
            self.breaks_triggered += 1
            for tid in banned:
                if 0 <= tid < vocab_len:
                    scores[tid] -= self.penalty

            # Gentle escape nudge only after repeated breaks, without forcing EOS
            if self.breaks_triggered >= 3:
                for esc in self.escape_token_ids:
                    if 0 <= esc < vocab_len and esc not in banned:
                        scores[esc] += 2.0
            if self.breaks_triggered >= 20 and self.eos_token_id is not None:
                if 0 <= self.eos_token_id < vocab_len and self.eos_token_id not in banned:
                    scores[self.eos_token_id] += 6.0

        return scores

    def process_numpy(self, input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """For llama.cpp `logits_processor(input_ids, scores)`."""
        if len(input_ids) <= self.prompt_len:
            return scores
        gen = input_ids[self.prompt_len :].tolist()
        return self._apply_to_gen(gen, scores)

    def process_list(self, gen_ids: Iterable[int], scores_np: np.ndarray) -> np.ndarray:
        """Generic helper for PyTorch / custom decode loops."""
        return self._apply_to_gen(list(gen_ids), scores_np)
