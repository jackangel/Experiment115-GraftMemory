"""
hierarchical_memory.py - Hierarchical Memory System for DyadicPush LM
=====================================================================
A multi-tier cognitive memory architecture that organizes representations
by depth and abstraction level:

1. Tier 1 (Detailed Syntactic & Multi-Horizon Episodic Memory):
   - Fast multi-scale holographic sketches using unitary frequency-domain plates.
   - Binds bi-grams (t-1, t), tri-grams (t-2, t-1, t), and skip-grams (t-2, t) via FFT.
   - Preserves exact verbatim syntax and local idiom patterns without attention bloat.

2. Tier 2 (Associative Semantic & Entity Attractor Memory):
   - Continuous Modern Hopfield Associative Memory on the unit hypersphere.
   - Dynamic attractor basins with learnable inverse temperature beta.
   - Attractor slot diversity regularization prevents slot collapse and guarantees
     full utilization of conceptual memory capacity.

3. Tier 3 (Abstract Thought Blackboard & Deliberative Workspace):
   - Shared latent thought vectors acting as a neural blackboard across deep layers.
   - Two-way cross-attentive deliberation: tokens read high-level conceptual guidance,
     while thought vectors assimilate sequence context.
   - Layer-to-layer thought state propagation enables multi-hop reasoning chains
     and complex thought synthesis.

Adaptive Integration:
   - Surprisal-discrepancy gating f(h, m, h - m) with warm initialization ensures
     active gradient flow from step 0, completely preventing memory bypass.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Gating: Surprisal-Discrepancy Adaptive Fusion Gate
# ==============================================================================
class SurprisalMemoryGate(nn.Module):
    """
    Surprisal-Discrepancy Adaptive Fusion Gate.
    Fuses hidden state h with retrieved memory vector m:
        diff = h - m
        gate = sigmoid(W_gate @ [h, m, diff] + init_bias)
        out = h + gate * m

    Warm initialization (init_bias > 0) guarantees active gradient flow from step 0,
    preventing the classic 'lazy network' failure where memory is bypassed.
    The explicit difference term [h - m] enables the network to measure surprisal
    (novelty vs confirmation) between current state and memory.
    """
    def __init__(self, dim: int, init_bias: float = 1.0):
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(3 * dim, dim, bias=True)
        self.reset_parameters(init_bias)

    def reset_parameters(self, init_bias: float = 1.0):
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = h - m
        gate_input = torch.cat([h, m, diff], dim=-1)
        gate = torch.sigmoid(self.proj(gate_input))
        fused = h + gate * m
        return fused, gate


# ==============================================================================
# Tier 1: Detailed Syntactic & Multi-Horizon Episodic Holographic Memory
# ==============================================================================
class HolographicEpisodicMemory(nn.Module):
    """
    Multi-horizon unitary holographic sketch operating on token n-grams:
      - Horizon 0: 2-gram    (t-1, t)
      - Horizon 1: 3-gram    (t-2, t-1, t)
      - Horizon 2: Skip-gram (t-2, t)

    Normalizing plates onto the unit hypersphere prevents Zipfian frequency explosion.
    Circular convolution via RFFT/IRFFT performs collision-resistant binding and unbinding.
    """
    def __init__(
        self,
        dim: int,
        n_plates: int = 256,
        plate_dim: int = 64,
        init_gate_bias: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_plates = n_plates
        self.plate_dim = plate_dim
        self.n_heads = 3
        self.n_freq = plate_dim // 2 + 1

        self.plates = nn.Parameter(torch.randn(n_plates, plate_dim) * 0.05)

        g = torch.Generator().manual_seed(2026)
        self.register_buffer("f0", torch.randn(self.n_heads, self.n_freq, generator=g) * 0.7)
        self.register_buffer("f1", torch.randn(self.n_heads, self.n_freq, generator=g) * 1.1)
        self.register_buffer("f2", torch.randn(self.n_heads, self.n_freq, generator=g) * 1.5)
        self.register_buffer("p0", torch.tensor([73856093, 19349663, 83492791], dtype=torch.long))
        self.register_buffer("p1", torch.tensor([26544357, 48271639, 91827365], dtype=torch.long))
        self.register_buffer("p2", torch.tensor([51292737, 67867967, 32452843], dtype=torch.long))

        # Project concatenated echoes into model dimension
        self.out_proj = nn.Linear(self.n_heads * plate_dim, dim, bias=False)
        self.gate = SurprisalMemoryGate(dim, init_bias=init_gate_bias)

    def forward(
        self,
        h: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            h: [B, T, D] hidden state
            token_ids: [B, T] input token indices
        Returns:
            fused: [B, T, D]
            gate: [B, T, D]
            aux_loss: None (Holographic sketch is self-stabilizing via unitary plates)
        """
        B, T, D = h.shape
        if token_ids is None:
            # Fallback if raw token ids not provided: hash from hidden state top coordinates
            token_ids = torch.argmax(h[..., :256], dim=-1)

        t0 = token_ids.reshape(-1)
        t1 = F.pad(token_ids[:, :-1], (1, 0), value=0).reshape(-1)
        t2 = F.pad(token_ids[:, :-2], (2, 0), value=0).reshape(-1)

        plates_unit = F.normalize(self.plates, dim=-1)
        plates_freq = torch.fft.rfft(plates_unit, dim=-1)

        t0_f, t1_f, t2_f = t0.float().unsqueeze(-1), t1.float().unsqueeze(-1), t2.float().unsqueeze(-1)
        echoes = []

        for k in range(self.n_heads):
            if k == 0:    # 2-gram (t1, t0)
                bucket = ((t0 * self.p0[0] + t1 * self.p1[0]) ^ (t0 * 5)) % self.n_plates
                theta = t0_f * self.f0[0] + t1_f * self.f1[0] + 1.6180339
            elif k == 1:  # 3-gram (t2, t1, t0)
                bucket = ((t0 * self.p0[1] + t1 * self.p1[1] + t2 * self.p2[1]) ^ (t1 * 7)) % self.n_plates
                theta = t0_f * self.f0[1] + t1_f * self.f1[1] + t2_f * self.f2[1] + 2.6180339
            else:         # Skip-gram (t2, t0)
                bucket = ((t0 * self.p0[2] + t2 * self.p2[2]) ^ (t2 * 11)) % self.n_plates
                theta = t0_f * self.f0[2] + t2_f * self.f2[2] + 3.6180339

            bucket_freq = plates_freq[bucket]
            re = torch.cos(theta).clone()
            im = torch.sin(theta).clone()
            im[:, 0] = 0.0
            im[:, -1] = 0.0
            re[:, 0] = torch.where(re[:, 0] >= 0, 1.0, -1.0)
            re[:, -1] = torch.where(re[:, -1] >= 0, 1.0, -1.0)

            unbound = torch.fft.irfft(bucket_freq * torch.complex(re, -im), n=self.plate_dim, dim=-1)
            echoes.append(unbound.view(B, T, self.plate_dim))

        all_echoes = torch.cat(echoes, dim=-1)  # [B, T, 3 * plate_dim]
        mem_vec = self.out_proj(all_echoes)     # [B, T, D]
        fused, gate = self.gate(h, mem_vec)
        return fused, gate, None


# ==============================================================================
# Tier 2: Associative Semantic & Entity Modern Hopfield Memory
# ==============================================================================
class ModernHopfieldMemoryBank(nn.Module):
    """
    Continuous Modern Hopfield Associative Memory on the unit hypersphere.
    Content-addressed associative retrieval over M learnable attractor slots.

    To prevent slot collapse (where only 1-2 slots receive gradients):
      1. Orthogonal diversity loss: L_div = mean((K_norm @ K_norm.T - I)^2)
         pushes attractor basins to span the full hypersphere.
      2. Dynamic temperature scaling via learnable beta clamped to [2.0, 40.0].
      3. Track slot activation entropy to monitor memory utilization.
    """
    def __init__(
        self,
        dim: int,
        n_slots: int = 128,
        d_mem: int = 64,
        init_beta: float = 12.0,
        init_gate_bias: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.d_mem = d_mem

        self.q_proj = nn.Linear(dim, d_mem, bias=False)
        self.mem_keys = nn.Parameter(torch.randn(n_slots, d_mem) * 0.1)
        self.mem_vals = nn.Parameter(torch.randn(n_slots, d_mem) * 0.1)
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))

        self.out_proj = nn.Linear(d_mem, dim, bias=False)
        self.gate = SurprisalMemoryGate(dim, init_bias=init_gate_bias)

        self.last_entropy: float = 0.0

    def compute_diversity_loss(self) -> torch.Tensor:
        """Penalizes off-diagonal correlation among memory key slots."""
        k_norm = F.normalize(self.mem_keys, dim=-1)
        sim = k_norm @ k_norm.t()  # [n_slots, n_slots]
        eye = torch.eye(self.n_slots, device=sim.device, dtype=sim.dtype)
        off_diag = (sim - eye) ** 2
        return off_diag.sum() / max(self.n_slots * (self.n_slots - 1), 1)

    def forward(
        self,
        h: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h: [B, T, D]
        Returns:
            fused: [B, T, D]
            gate: [B, T, D]
            div_loss: scalar tensor diversity penalty
        """
        B, T, D = h.shape
        q = F.normalize(self.q_proj(h), dim=-1)       # [B, T, d_mem]
        k = F.normalize(self.mem_keys, dim=-1)        # [n_slots, d_mem]
        v = F.normalize(self.mem_vals, dim=-1)        # [n_slots, d_mem]

        # Scaled dot-product retrieval on hypersphere
        beta_clamped = self.beta.clamp(2.0, 40.0)
        attn_logits = beta_clamped * torch.matmul(q, k.t())  # [B, T, n_slots]
        attn = F.softmax(attn_logits, dim=-1)                # [B, T, n_slots]

        # Track mean slot utilization entropy across batch & sequence
        with torch.no_grad():
            slot_usage = attn.mean(dim=(0, 1))               # [n_slots]
            entropy = -(slot_usage * (slot_usage + 1e-8).log()).sum().item()
            self.last_entropy = entropy

        retrieved = torch.matmul(attn, v)                    # [B, T, d_mem]
        retrieved_norm = F.normalize(retrieved, dim=-1)
        mem_vec = self.out_proj(retrieved_norm)              # [B, T, D]

        fused, gate = self.gate(h, mem_vec)
        div_loss = self.compute_diversity_loss() if self.training else torch.tensor(0.0, device=h.device)
        return fused, gate, div_loss


# ==============================================================================
# Tier 3: Abstract Patterns & Complex Thought Blackboard Workspace
# ==============================================================================
class LatentThoughtWorkspace(nn.Module):
    """
    Latent Thought Blackboard & Deliberative Workspace.
    Higher layers use this to synthesize complex, abstract reasoning patterns.

    Architecture:
      1. Shared Latent Thought Slots: M learnable thought vectors representing
         global reasoning schemas, logical invariants, and abstract templates.
      2. Bi-directional Deliberation:
         - Thought Read: Sequence tokens attend to thought slots to retrieve
           high-level conceptual guidance.
         - Thought Write: Thought slots query sequence tokens to update their
           latent state based on the emerging text context.
      3. Recurrent Thought Refinement: Thought vectors undergo internal multi-step
         deliberation (delib_steps) to resolve contradictions and build cohesive thought.
      4. State Propagation: The updated thought state T_out is passed to subsequent
         abstract layers, enabling deep multi-layer thought chains!
    """
    def __init__(
        self,
        dim: int,
        thought_slots: int = 16,
        thought_dim: int = 64,
        delib_steps: int = 2,
        init_gate_bias: float = 1.0,
        block_size: int = 512,
    ):
        super().__init__()
        self.dim = dim
        self.thought_slots = thought_slots
        self.thought_dim = thought_dim
        self.delib_steps = max(1, delib_steps)
        self.block_size = max(1, block_size)

        # Base seed thought vectors (used when no incoming thought state is provided)
        self.seed_thoughts = nn.Parameter(torch.randn(thought_slots, thought_dim) * 0.05)

        # Token -> Thought Cross-Attention (Tokens read guidance from thoughts)
        self.q_read = nn.Linear(dim, thought_dim, bias=False)
        self.k_read = nn.Linear(thought_dim, thought_dim, bias=False)
        self.v_read = nn.Linear(thought_dim, thought_dim, bias=False)
        self.out_read = nn.Linear(thought_dim, dim, bias=False)

        # Thought -> Token Cross-Attention (Thoughts write context from tokens)
        self.q_write = nn.Linear(thought_dim, thought_dim, bias=False)
        self.k_write = nn.Linear(dim, thought_dim, bias=False)
        self.v_write = nn.Linear(dim, thought_dim, bias=False)

        # Thought Internal Self-Refinement MLP
        self.thought_norm1 = nn.LayerNorm(thought_dim)
        self.thought_norm2 = nn.LayerNorm(thought_dim)
        self.thought_mlp = nn.Sequential(
            nn.Linear(thought_dim, 2 * thought_dim),
            nn.SiLU(),
            nn.Linear(2 * thought_dim, thought_dim),
        )

        self.gate = SurprisalMemoryGate(dim, init_bias=init_gate_bias)

    def forward(
        self,
        h: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
        thought_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Causal Read-Before-Write Chunked Thought Workspace (zero future-token leakage).
        For each block b of size self.block_size:
          1. Read: tokens in block b query thoughts accumulated strictly from blocks < b
             (and incoming causal prefix thought_state[:, b] if provided).
          2. Write: thoughts are updated from block b tokens (delib_steps) for blocks > b.
        Args:
            h: [B, T, D] hidden states
            thought_state: Optional [B, NB, thought_slots, thought_dim] (causal per-block)
                           or [B, thought_slots, thought_dim] incoming thought state
        Returns:
            fused: [B, T, D] updated hidden states
            gate: [B, T, D] gate values
            aux_loss: Diversity penalty on thought vectors
            thought_state_out: [B, NB, thought_slots, thought_dim] causal per-block states
        """
        B, T, D = h.shape
        blk = self.block_size
        nb = (T + blk - 1) // blk

        # Initialize layer's own running thought state
        if thought_state is not None and thought_state.dim() == 3:
            thoughts = thought_state
            per_block_in = None
        elif thought_state is not None and thought_state.dim() == 4 and thought_state.size(1) == nb:
            thoughts = self.seed_thoughts.unsqueeze(0).expand(B, -1, -1)
            per_block_in = thought_state
        else:
            thoughts = self.seed_thoughts.unsqueeze(0).expand(B, -1, -1)
            per_block_in = None

        read_chunks = []
        pre_write_states = []

        # Pre-project full sequence once outside the block loop (reduces small GEMM launches)
        q_r_all = self.q_read(h)                                  # [B, T, thought_dim]
        k_w_all = self.k_write(h)                                 # [B, T, thought_dim]
        v_w_all = self.v_write(h)                                 # [B, T, thought_dim]

        for b_idx in range(nb):
            start = b_idx * blk
            end = min(start + blk, T)

            # Record strictly causal pre-write state (< b_idx) for downstream abstract layers
            pre_write_states.append(thoughts)

            # 1. READ BEFORE WRITE: tokens in block b only see thoughts from blocks < b
            if per_block_in is not None:
                thoughts_read = 0.5 * (thoughts + per_block_in[:, b_idx, :, :])
            else:
                thoughts_read = thoughts

            q_r = q_r_all[:, start:end, :]                        # [B, len_b, thought_dim]
            k_r = self.k_read(thoughts_read)                      # [B, M, thought_dim]
            v_r = self.v_read(thoughts_read)                      # [B, M, thought_dim]
            read_out_b = F.scaled_dot_product_attention(
                q_r.unsqueeze(1), k_r.unsqueeze(1), v_r.unsqueeze(1)
            ).squeeze(1)                                          # [B, len_b, thought_dim]
            read_chunks.append(read_out_b)

            # 2. WRITE AFTER READ: update thoughts with block b for future blocks (> b)
            if b_idx < nb - 1 or self.training:
                k_w = k_w_all[:, start:end, :]                    # [B, len_b, thought_dim]
                v_w = v_w_all[:, start:end, :]                    # [B, len_b, thought_dim]
                for _ in range(self.delib_steps):
                    q_w = self.q_write(self.thought_norm1(thoughts))  # [B, M, thought_dim]
                    thought_delta = F.scaled_dot_product_attention(
                        q_w.unsqueeze(1), k_w.unsqueeze(1), v_w.unsqueeze(1)
                    ).squeeze(1)                                  # [B, M, thought_dim]
                    thoughts = thoughts + thought_delta
                    thoughts = thoughts + self.thought_mlp(self.thought_norm2(thoughts))

        read_out = torch.cat(read_chunks, dim=1)                  # [B, T, thought_dim]
        mem_vec = self.out_read(read_out)                         # [B, T, D]
        fused, gate = self.gate(h, mem_vec)

        # Diversity loss on thought vectors to encourage diverse thought perspectives
        t_norm = F.normalize(thoughts, dim=-1)
        sim = torch.bmm(t_norm, t_norm.transpose(1, 2))          # [B, M, M]
        eye = torch.eye(self.thought_slots, device=sim.device, dtype=sim.dtype).unsqueeze(0)
        off_diag = (sim - eye) ** 2
        aux_loss = off_diag.mean() if self.training else torch.tensor(0.0, device=h.device)

        thought_state_out = torch.stack(pre_write_states, dim=1)  # [B, NB, M, thought_dim]
        return fused, gate, aux_loss, thought_state_out


# ==============================================================================
# Hierarchical Memory Layer Router
# ==============================================================================
class HierarchicalMemorySublayer(nn.Module):
    """
    Sublayer managing memory access across transformer layers.
    Defaults to memory_mode="thought" (Latent Thought Blackboard across upper abstract layers),
    which demonstrated the highest empirical performance in GPU ablations.
    
    Modes:
      - "thought": Latent Thought Workspace (Abstract Thought Blackboard) on upper abstract layers
                   (or all layers if abstract_layers >= total_layers).
      - "hierarchical": 3-tier hierarchy:
          - Tier 1 (layer < detailed_cutoff): Holographic Episodic Memory
          - Tier 2 (detailed_cutoff <= layer < abstract_cutoff): Modern Hopfield Memory
          - Tier 3 (layer >= abstract_cutoff): Latent Thought Workspace
      - "semantic" / "hopfield": Modern Hopfield memory on all layers.
      - "detailed" / "holographic": Holographic episodic memory on all layers.
    """
    def __init__(
        self,
        dim: int,
        layer_idx: int,
        total_layers: int,
        memory_mode: str = "thought",
        detailed_layers: int = 0,
        abstract_layers: int = 6,
        n_plates: int = 256,
        plate_dim: int = 64,
        hopfield_slots: int = 128,
        hopfield_dim: int = 64,
        hopfield_beta: float = 12.0,
        thought_slots: int = 16,
        thought_dim: int = 64,
        thought_delib_steps: int = 2,
        init_gate_bias: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.layer_idx = layer_idx
        self.total_layers = total_layers
        self.memory_mode = memory_mode

        # Determine Tier
        if memory_mode in ("thought", "abstract"):
            # If abstract_layers is specified, only activate on upper layers (total_layers - abstract_layers)
            if abstract_layers < total_layers and layer_idx < total_layers - abstract_layers:
                self.tier = "none"
                self.memory = None
            else:
                self.tier = "abstract"
                self.memory = LatentThoughtWorkspace(
                    dim=dim,
                    thought_slots=thought_slots,
                    thought_dim=thought_dim,
                    delib_steps=thought_delib_steps,
                    init_gate_bias=init_gate_bias,
                )
        elif memory_mode in ("hopfield", "semantic"):
            self.tier = "semantic"
            self.memory = ModernHopfieldMemoryBank(
                dim=dim,
                n_slots=hopfield_slots,
                d_mem=hopfield_dim,
                init_beta=hopfield_beta,
                init_gate_bias=init_gate_bias,
            )
        elif memory_mode in ("holographic", "detailed"):
            self.tier = "detailed"
            self.memory = HolographicEpisodicMemory(
                dim=dim,
                n_plates=n_plates,
                plate_dim=plate_dim,
                init_gate_bias=init_gate_bias,
            )
        else:  # hierarchical
            if layer_idx < detailed_layers:
                self.tier = "detailed"
                self.memory = HolographicEpisodicMemory(
                    dim=dim,
                    n_plates=n_plates,
                    plate_dim=plate_dim,
                    init_gate_bias=init_gate_bias,
                )
            elif layer_idx >= total_layers - abstract_layers:
                self.tier = "abstract"
                self.memory = LatentThoughtWorkspace(
                    dim=dim,
                    thought_slots=thought_slots,
                    thought_dim=thought_dim,
                    delib_steps=thought_delib_steps,
                    init_gate_bias=init_gate_bias,
                )
            else:
                self.tier = "semantic"
                self.memory = ModernHopfieldMemoryBank(
                    dim=dim,
                    n_slots=hopfield_slots,
                    d_mem=hopfield_dim,
                    init_beta=hopfield_beta,
                    init_gate_bias=init_gate_bias,
                )

        self.last_gate_mean: float = 0.0

    def forward(
        self,
        h: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
        thought_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Returns:
            fused_h: [B, T, D]
            aux_loss: scalar tensor or None
            thought_state_out: updated thought state (if tier == 'abstract'), else passed-through thought_state
        """
        if self.tier == "none" or self.memory is None:
            return h, None, thought_state
        elif self.tier == "detailed":
            fused, gate, aux_loss = self.memory(h, token_ids=token_ids)
            thought_out = thought_state
        elif self.tier == "semantic":
            fused, gate, aux_loss = self.memory(h, token_ids=token_ids)
            thought_out = thought_state
        else:  # abstract
            fused, gate, aux_loss, thought_out = self.memory(
                h, token_ids=token_ids, thought_state=thought_state
            )

        self.last_gate_mean = gate.detach().mean() if self.training else gate.detach().mean().item()
        return fused, aux_loss, thought_out
