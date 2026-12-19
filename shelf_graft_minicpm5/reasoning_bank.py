"""
reasoning_bank.py - Procedural & Mistake-Avoidance Memory Bank (Phase 2)
========================================================================
Complements ExternalShelfBank (episodic/declarative facts) with a dual-polarity
procedural memory bank stored in Host RAM / disk (`reasoning_bank.pt`):
  - Polarity +1: Verified reasoning traces / solution strategies.
  - Polarity -1: Failed reasoning attempts / pitfalls + corrections.

Entries are indexed by abstract reasoning-state keys (projected from hidden
states / LatentThoughtWorkspace) rather than surface lexical tokens, enabling
analogical transfer across disjoint entities and inhibitory pitfall avoidance.
"""

import os
from typing import Dict, Optional, Tuple, Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from hierarchical_memory import SurprisalMemoryGate


class ReasoningBank:
    """
    Host-RAM dual-polarity procedural & mistake-avoidance memory bank.
    """

    def __init__(
        self,
        d_key: int = 64,
        chunk_size: int = 64,
        max_entries: int = 50_000,
    ):
        self.d_key = d_key
        self.chunk_size = chunk_size
        self.max_entries = max_entries
        self.num_entries = 0
        self.write_ptr = 0

        self.keys = torch.zeros((max_entries, d_key), dtype=torch.float32)
        self.tokens = torch.zeros((max_entries, chunk_size), dtype=torch.long)
        self.polarity = torch.zeros((max_entries,), dtype=torch.int8)   # +1 strategy, -1 pitfall
        self.scores = torch.zeros((max_entries,), dtype=torch.float32)

    @property
    def num_positive(self) -> int:
        if self.num_entries == 0:
            return 0
        return int((self.polarity[: self.num_entries] > 0).sum().item())

    @property
    def num_negative(self) -> int:
        if self.num_entries == 0:
            return 0
        return int((self.polarity[: self.num_entries] < 0).sum().item())

    def add_entry(
        self,
        state_key: torch.Tensor,
        trace_tokens: Union[torch.Tensor, List[int]],
        polarity: int,
        score: float = 1.0,
    ) -> int:
        """
        Adds a single reasoning trace (+1) or pitfall (-1) to the bank.
        state_key: [d_key] or [1, d_key]
        trace_tokens: 1D token IDs (truncated/padded to chunk_size)
        """
        if polarity not in (1, -1):
            raise ValueError(f"polarity must be +1 or -1, got {polarity}")

        key = F.normalize(state_key.detach().cpu().to(torch.float32).reshape(-1)[: self.d_key], p=2, dim=-1)
        if key.numel() < self.d_key:
            key = F.pad(key, (0, self.d_key - key.numel()))

        if not isinstance(trace_tokens, torch.Tensor):
            tok = torch.tensor(trace_tokens, dtype=torch.long)
        else:
            tok = trace_tokens.detach().cpu().to(torch.long).reshape(-1)
        if tok.numel() >= self.chunk_size:
            tok = tok[: self.chunk_size]
        else:
            tok = F.pad(tok, (0, self.chunk_size - tok.numel()), value=0)

        idx = self.write_ptr
        self.keys[idx].copy_(key)
        self.tokens[idx].copy_(tok)
        self.polarity[idx] = polarity
        self.scores[idx] = float(score)

        self.write_ptr = (self.write_ptr + 1) % self.max_entries
        self.num_entries = min(self.max_entries, self.num_entries + 1)
        return idx

    def search(
        self,
        query: torch.Tensor,
        top_k_pos: int = 2,
        top_k_neg: int = 2,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            query: [B, d_key] normalized query vectors
        Returns:
            pos_scores: [B, Kp] or None
            pos_tokens: [B, Kp, chunk_size] or None
            neg_scores: [B, Kn] or None
            neg_tokens: [B, Kn, chunk_size] or None
        """
        if self.num_entries == 0:
            return None, None, None, None

        dev = query.device
        q_cpu = F.normalize(query.detach().cpu().to(torch.float32), p=2, dim=-1)  # [B, d_key]
        active_keys = self.keys[: self.num_entries]  # [N, d_key]
        active_pol = self.polarity[: self.num_entries]  # [N]
        sims = torch.matmul(q_cpu, active_keys.t())  # [B, N]

        pos_mask = active_pol > 0
        neg_mask = active_pol < 0

        pos_scores = pos_tokens = None
        if pos_mask.any() and top_k_pos > 0:
            pos_idx_pool = pos_mask.nonzero(as_tuple=False).squeeze(-1)
            k_p = min(top_k_pos, pos_idx_pool.numel())
            p_sims = sims[:, pos_idx_pool]
            top_v, top_i = torch.topk(p_sims, k=k_p, dim=-1)
            chosen = pos_idx_pool[top_i]  # [B, k_p]
            pos_scores = top_v.to(dev)
            pos_tokens = self.tokens[chosen].to(dev)

        neg_scores = neg_tokens = None
        if neg_mask.any() and top_k_neg > 0:
            neg_idx_pool = neg_mask.nonzero(as_tuple=False).squeeze(-1)
            k_n = min(top_k_neg, neg_idx_pool.numel())
            n_sims = sims[:, neg_idx_pool]
            top_v, top_i = torch.topk(n_sims, k=k_n, dim=-1)
            chosen = neg_idx_pool[top_i]  # [B, k_n]
            neg_scores = top_v.to(dev)
            neg_tokens = self.tokens[chosen].to(dev)

        return pos_scores, pos_tokens, neg_scores, neg_tokens

    def save(self, file_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        n = self.num_entries
        torch.save(
            {
                "num_entries": n,
                "write_ptr": self.write_ptr,
                "d_key": self.d_key,
                "chunk_size": self.chunk_size,
                "max_entries": self.max_entries,
                "keys": self.keys[:n].clone(),
                "tokens": self.tokens[:n].clone(),
                "polarity": self.polarity[:n].clone(),
                "scores": self.scores[:n].clone(),
            },
            file_path,
        )

    def load(self, file_path: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"ReasoningBank file '{file_path}' not found.")
        data = torch.load(file_path, map_location="cpu", weights_only=False)
        n = min(int(data["num_entries"]), self.max_entries)
        self.num_entries = n
        self.write_ptr = int(data.get("write_ptr", n % self.max_entries))
        if n > 0:
            self.keys[:n].copy_(data["keys"][:n])
            self.tokens[:n].copy_(data["tokens"][:n])
            self.polarity[:n].copy_(data["polarity"][:n])
            self.scores[:n].copy_(data["scores"][:n])
        print(
            f"[*] Loaded ReasoningBank with {self.num_entries:,} entries "
            f"(+1: {self.num_positive:,}, -1: {self.num_negative:,}) from '{file_path}'."
        )


class ReasoningBankRetriever(nn.Module):
    """
    Dual-polarity cross-attention module over ReasoningBank:
      - Positive head (+1): retrieves verified strategies and gates them in.
      - Inhibitory head (-1): retrieves known pitfalls and applies a contrastive
        correction gate to steer away from dead ends.
    """

    def __init__(
        self,
        dim: int,
        d_key: int = 64,
        top_k_pos: int = 2,
        top_k_neg: int = 2,
        min_sim: float = 0.55,
        init_pos_bias: float = -3.0,
        init_neg_bias: float = -4.0,
    ):
        super().__init__()
        self.dim = dim
        self.d_key = d_key
        self.top_k_pos = top_k_pos
        self.top_k_neg = top_k_neg
        self.min_sim = min_sim

        # Abstract reasoning-state key projector
        self.state_q_proj = nn.Linear(dim, d_key, bias=False)
        self.q_fine = nn.Linear(dim, d_key, bias=False)
        self.k_proj = nn.Linear(dim, d_key, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        self.pos_out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.pos_out_proj.weight, mean=0.0, std=0.02)
        self.pos_gate = SurprisalMemoryGate(dim, init_bias=init_pos_bias)

        # Inhibitory / correction projection for negative (-1) pitfall entries
        self.neg_out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.neg_out_proj.weight, mean=0.0, std=0.02)
        self.neg_gate = SurprisalMemoryGate(dim, init_bias=init_neg_bias)

    @torch.no_grad()
    def compute_state_key(self, h: torch.Tensor) -> torch.Tensor:
        """Computes [B, d_key] normalized abstract reasoning-state key from hidden states."""
        h_mean = h.mean(dim=1).to(self.state_q_proj.weight.dtype)
        return F.normalize(self.state_q_proj(h_mean), p=2, dim=-1)

    def _sim_weight(self, scores: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.min_sim <= 0.0:
            return torch.ones((scores.shape[0], 1, 1), device=scores.device, dtype=dtype)
        max_sim = scores.max(dim=-1, keepdim=True).values
        denom = max(1.0 - self.min_sim, 1e-4)
        return ((max_sim - self.min_sim) / denom).clamp(0.0, 1.0).unsqueeze(-1).to(dtype)

    def forward(
        self,
        h: torch.Tensor,
        reasoning_bank: ReasoningBank,
        token_embedding: nn.Embedding,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if reasoning_bank is None or reasoning_bank.num_entries == 0:
            return h, {}

        B, T, D = h.shape
        q_state = F.normalize(self.state_q_proj(h.mean(dim=1)), p=2, dim=-1)  # [B, d_key]
        pos_scores, pos_toks, neg_scores, neg_toks = reasoning_bank.search(
            q_state, top_k_pos=self.top_k_pos, top_k_neg=self.top_k_neg
        )

        q_fine = self.q_fine(h)  # [B, T, d_key]
        stats: Dict[str, float] = {}

        if pos_toks is not None and pos_scores is not None:
            flat_pos = pos_toks.reshape(B, -1)  # [B, Kp*C]
            pos_emb = token_embedding(flat_pos).to(h.dtype)
            k_p = self.k_proj(pos_emb)
            v_p = self.v_proj(pos_emb)
            pos_read = F.scaled_dot_product_attention(q_fine, k_p, v_p)
            pos_scale = self._sim_weight(pos_scores, h.dtype)
            pos_vec = self.pos_out_proj(pos_read * pos_scale)
            h, p_gate = self.pos_gate(h, pos_vec)
            eff_p = (p_gate * pos_scale).detach().mean()
            stats["reason_pos_gate"] = float(eff_p.item()) if not self.training else eff_p
            stats["reason_pos_sim"] = float(pos_scores.mean().item())

        if neg_toks is not None and neg_scores is not None:
            flat_neg = neg_toks.reshape(B, -1)  # [B, Kn*C]
            neg_emb = token_embedding(flat_neg).to(h.dtype)
            k_n = self.k_proj(neg_emb)
            v_n = self.v_proj(neg_emb)
            neg_read = F.scaled_dot_product_attention(q_fine, k_n, v_n)
            neg_scale = self._sim_weight(neg_scores, h.dtype)
            # Contrastive / inhibitory steering away from pitfall representation
            neg_vec = -self.neg_out_proj(neg_read * neg_scale)
            h, n_gate = self.neg_gate(h, neg_vec)
            eff_n = (n_gate * neg_scale).detach().mean()
            stats["reason_neg_gate"] = float(eff_n.item()) if not self.training else eff_n
            stats["reason_neg_sim"] = float(neg_scores.mean().item())

        return h, stats
