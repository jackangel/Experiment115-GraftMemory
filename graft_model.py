"""
graft_model.py - Graft ExternalShelfBank + Surprisal Memory onto a Frozen HF Causal LM
=====================================================================================
Wraps a pretrained HuggingFace Causal LM (e.g. Nanbeige4.3-3B in 4-bit NF4 or BF16),
freezes all backbone weights, and grafts trainable ExternalShelfRetriever + optional
ThoughtBlackboard adapters onto selected transformer layers via forward hooks.

Only the grafted adapters (~15-30M params) are trained and saved to disk.
"""

import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow importing ExternalShelfBank / ExternalShelfRetriever / ThoughtBlackboard from parent repo
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from external_shelf_store import ExternalShelfBank, ExternalShelfRetriever
from hierarchical_memory import LatentThoughtWorkspace
from reasoning_bank import ReasoningBank, ReasoningBankRetriever


@dataclass
class ShelfGraftConfig:
    base_model_name_or_path: str = "Nanbeige/Nanbeige4.3-3B"
    graft_layers: Tuple[int, ...] = (10, 20, 28)
    d_key: int = 64
    chunk_size: int = 64
    top_k: int = 4
    min_sim: float = 0.68
    init_gate_bias: float = -3.0  # Starts ~4.7% open so pretrained 3B behavior is preserved at step 0
    use_thought_blackboard: bool = True
    thought_slots: int = 16
    thought_dim: int = 64
    thought_delib_steps: int = 1
    adaptive_delib_max_steps: int = 3
    adaptive_delib_std_threshold: float = 1.25
    use_reasoning_bank: bool = True
    reasoning_top_k_pos: int = 2
    reasoning_top_k_neg: int = 2
    reasoning_min_sim: float = 0.55
    use_copy_head: bool = True
    vocab_size: int = 32000
    hidden_size: int = 2048


class CopyPointerHead(nn.Module):
    """
    Lightweight pointer-generator logit bonus from retrieved ExternalShelfBank tokens.
    Attends from current hidden states (via the last grafted layer's q_fine/k_mem)
    to retrieved chunk tokens and scatters next-token probabilities into output logits,
    enabling exact verbatim reproduction of rare numbers, codes, and entities.
    """

    def __init__(self, hidden_size: int, d_key: int = 64, init_gate_bias: float = -1.0):
        super().__init__()
        self.scale = d_key ** -0.5
        self.gate_proj = nn.Linear(hidden_size, 1, bias=True)
        nn.init.constant_(self.gate_proj.bias, init_gate_bias)
        self.logit_gain = nn.Parameter(torch.tensor(12.0))
        self.lex_scale = nn.Parameter(torch.tensor(12.0))

    def forward(
        self,
        logits: torch.Tensor,
        h_last: torch.Tensor,
        copy_data: tuple,
        q_lex_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        flat_cand, q_fine, k_mem, cand_emb, sim_scale, C_ret = copy_data
        B, T, V = logits.shape
        B_s, S, stride, _ = q_fine.shape
        KC = flat_cand.shape[-1]
        if KC < 2:
            return logits

        # Align key at position j with next-token target at position j+1
        k_src = k_mem[:, :, :-1, :]      # [B, S, KC-1, d_key]
        tgt_toks = flat_cand[:, :, 1:]   # [B, S, KC-1]

        # Mask out chunk-end -> next-chunk-start transitions and padding (0)
        pos_idx = torch.arange(KC - 1, device=logits.device)
        invalid = ((pos_idx % C_ret) == (C_ret - 1)).view(1, 1, 1, KC - 1) | (tgt_toks == 0).unsqueeze(2)

        attn_scores = torch.matmul(q_fine.float(), k_src.float().transpose(-1, -2)) * self.scale * 0.1

        h_len = h_last.shape[1]
        # Add lexical 3-gram token-embedding match (same embedding space on both sides)
        if q_lex_emb is not None and q_lex_emb.shape[1] == h_len:
            pad_len = S * stride - h_len
            q_pad = F.pad(q_lex_emb, (0, 0, 0, pad_len)) if pad_len > 0 else q_lex_emb
            q_win = q_pad.view(B_s, S, stride, -1).float()
            c_prev1 = F.pad(cand_emb[:, :, :-1, :].float(), (0, 0, 1, 0))
            c_prev2 = F.pad(cand_emb[:, :, :-2, :].float(), (0, 0, 2, 0))
            k_3g = F.normalize(cand_emb.float() + 0.5 * c_prev1 + 0.25 * c_prev2, p=2, dim=-1)[:, :, :-1, :]
            lex_scores = torch.matmul(F.normalize(q_win, p=2, dim=-1), k_3g.transpose(-1, -2))
            attn_scores = attn_scores + (F.softplus(self.lex_scale).float() + 12.0) * lex_scores

        attn_scores = attn_scores.masked_fill(invalid, -1e9)
        attn_probs = F.softmax(attn_scores, dim=-1)  # [B, S, stride, KC-1]
        if q_lex_emb is not None and q_lex_emb.shape[1] == h_len:
            max_lex = lex_scores.masked_fill(invalid, 0.0).max(dim=-1, keepdim=True).values
            lex_conf = ((max_lex - 0.72) / 0.20).clamp(0.0, 1.0)
            conf = torch.maximum(sim_scale.float().unsqueeze(-1), lex_conf)
        else:
            conf = sim_scale.float().unsqueeze(-1)
        attn_probs = attn_probs * conf

        # Flatten window dimension and align with logits length T (handles logits_to_keep=1 on prefill)
        start_pos = max(0, h_len - T)
        probs_flat = attn_probs.reshape(B_s, S * stride, KC - 1)[:, start_pos:h_len, :]
        tgt_flat = tgt_toks.unsqueeze(2).expand(B_s, S, stride, KC - 1).reshape(B_s, S * stride, KC - 1)[:, start_pos:h_len, :]

        h_for_gate = h_last[:, -T:, :] if h_len > T else h_last
        p_copy = torch.sigmoid(self.gate_proj(h_for_gate.to(self.gate_proj.weight.dtype))).float()  # [B, T, 1]
        gain = F.softplus(self.logit_gain).float() + 14.0
        bonus = (p_copy * gain * probs_flat).to(logits.dtype)

        return logits.scatter_add(-1, tgt_flat.long().clamp(0, V - 1), bonus)


class ThoughtStateCarryover(nn.Module):
    """
    Lightweight gated state-carryover module for persistent cross-turn & cross-step
    working memory over [B, M, thought_dim] thought slots.
    Encodes a summary of the current hidden states h into thought_dim and blends
    it with the incoming working-memory slots.
    """

    def __init__(self, hidden_size: int, thought_dim: int, init_bias: float = 0.0):
        super().__init__()
        self.h_to_thought = nn.Linear(hidden_size, thought_dim, bias=False)
        self.proj = nn.Linear(thought_dim * 2, thought_dim, bias=True)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(
        self,
        prev_thought: torch.Tensor,
        new_thought: torch.Tensor,
        h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if h is not None:
            h_sum = self.h_to_thought(h.mean(dim=1)).unsqueeze(1).expand_as(new_thought)
            candidate = new_thought + 0.25 * torch.tanh(h_sum)
        else:
            candidate = new_thought
        if prev_thought is None or prev_thought.shape != candidate.shape:
            return candidate
        alpha = torch.sigmoid(self.proj(torch.cat([prev_thought, candidate], dim=-1)))
        return alpha * candidate + (1.0 - alpha) * prev_thought


class GraftedLayerAdapter(nn.Module):
    """
    Trainable memory-graft adapter attached to the output of a frozen transformer layer.
    Combines:
      1. ExternalShelfRetriever (episodic/declarative Host-RAM shelf cross-attention)
      2. ReasoningBankRetriever (dual-polarity +1 strategy / -1 pitfall memory)
      3. LatentThoughtWorkspace + ThoughtStateCarryover (persistent working memory)
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        d_key: int = 64,
        chunk_size: int = 64,
        top_k: int = 4,
        min_sim: float = 0.68,
        init_gate_bias: float = -3.0,
        use_thought_blackboard: bool = True,
        thought_slots: int = 16,
        thought_dim: int = 64,
        thought_delib_steps: int = 1,
        adaptive_delib_max_steps: int = 3,
        adaptive_delib_std_threshold: float = 1.25,
        use_reasoning_bank: bool = True,
        reasoning_top_k_pos: int = 2,
        reasoning_top_k_neg: int = 2,
        reasoning_min_sim: float = 0.55,
    ):
        super().__init__()
        self.retriever = ExternalShelfRetriever(
            dim=hidden_size,
            d_key=d_key,
            chunk_size=chunk_size,
            top_k=top_k,
            init_gate_bias=init_gate_bias,
            vocab_size=vocab_size,
            min_sim=min_sim,
        )
        self.use_reasoning_bank = use_reasoning_bank
        if use_reasoning_bank:
            self.reasoning_retriever = ReasoningBankRetriever(
                dim=hidden_size,
                d_key=d_key,
                top_k_pos=reasoning_top_k_pos,
                top_k_neg=reasoning_top_k_neg,
                min_sim=reasoning_min_sim,
                init_pos_bias=init_gate_bias,
                init_neg_bias=min(init_gate_bias - 1.0, -4.0),
            )
        else:
            self.reasoning_retriever = None

        self.use_thought_blackboard = use_thought_blackboard
        self.base_delib_steps = max(1, thought_delib_steps)
        self.adaptive_delib_max_steps = max(self.base_delib_steps, adaptive_delib_max_steps)
        self.adaptive_delib_std_threshold = adaptive_delib_std_threshold
        if use_thought_blackboard:
            self.thought_bb = LatentThoughtWorkspace(
                dim=hidden_size,
                thought_slots=thought_slots,
                thought_dim=thought_dim,
                delib_steps=thought_delib_steps,
                init_gate_bias=init_gate_bias,
            )
            self.thought_carryover = ThoughtStateCarryover(hidden_size, thought_dim, init_bias=0.0)
        else:
            self.thought_bb = None
            self.thought_carryover = None

        self.last_stats: Dict[str, Any] = {}
        self.last_hidden_mean: Optional[torch.Tensor] = None
        self.last_h: Optional[torch.Tensor] = None

    def forward(
        self,
        h: torch.Tensor,
        shelf_bank: Optional[ExternalShelfBank],
        token_embedding: nn.Embedding,
        token_ids: Optional[torch.Tensor] = None,
        thought_state: Optional[torch.Tensor] = None,
        reasoning_bank: Optional[ReasoningBank] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        aux_loss = h.new_zeros(())
        stats: Dict[str, Any] = {}

        if shelf_bank is not None and shelf_bank.num_shelves > 0:
            h, gate, ret_stats = self.retriever(
                h=h,
                shelf_bank=shelf_bank,
                token_embedding=token_embedding,
                token_ids=token_ids,
            )
            stats.update(ret_stats)

        if self.reasoning_retriever is not None and reasoning_bank is not None and reasoning_bank.num_entries > 0:
            h, r_stats = self.reasoning_retriever(
                h=h,
                reasoning_bank=reasoning_bank,
                token_embedding=token_embedding,
            )
            stats.update(r_stats)

        if self.thought_bb is not None:
            # Adaptive deliberation: increase delib_steps when hidden representation variance is high
            if not self.training and self.adaptive_delib_max_steps > self.base_delib_steps:
                h_std = float(h.detach().float().std().item())
                self.thought_bb.delib_steps = (
                    self.adaptive_delib_max_steps if h_std >= self.adaptive_delib_std_threshold else self.base_delib_steps
                )
            else:
                self.thought_bb.delib_steps = self.base_delib_steps

            h, t_gate, bb_aux, next_thought = self.thought_bb(h, thought_state=thought_state)
            if self.thought_carryover is not None and next_thought is not None and next_thought.dim() == 4:
                prev_for_blend = thought_state if (thought_state is not None and thought_state.dim() == 3) else None
                blended_last = self.thought_carryover(prev_for_blend, next_thought[:, -1, :, :], h=h)
                next_thought = torch.cat([next_thought[:, :-1, :, :], blended_last.unsqueeze(1)], dim=1)

            aux_loss = aux_loss + bb_aux
            thought_state = next_thought
            if self.training:
                stats["thought_gate_mean"] = t_gate.detach().mean()
            else:
                stats["thought_gate_mean"] = float(t_gate.mean().item())
                stats["delib_steps"] = self.thought_bb.delib_steps

        self.last_hidden_mean = h.detach().mean(dim=1)
        self.last_h = h
        self.last_stats = stats
        return h, thought_state, aux_loss


class ShelfGraftedCausalLM(nn.Module):
    """
    Wraps a frozen HuggingFace CausalLM and injects GraftedLayerAdapters at selected
    decoder layers via forward hooks.
    """

    def __init__(
        self,
        backbone: nn.Module,
        config: ShelfGraftConfig,
    ):
        super().__init__()
        self.backbone = backbone
        self.config = config

        # Freeze entire 3B backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        layers = self._locate_decoder_layers(self.backbone)
        num_layers = len(layers)
        valid_indices = tuple(i for i in config.graft_layers if 0 <= i < num_layers)
        if not valid_indices:
            # Sensible fallback: middle and penultimate layers
            valid_indices = (num_layers // 3, (2 * num_layers) // 3, max(0, num_layers - 2))
            valid_indices = tuple(sorted(set(valid_indices)))
        self.config.graft_layers = valid_indices

        # Create trainable adapters in float32/bfloat16 on the backbone's device
        backbone_device = next(self.backbone.parameters()).device
        self.adapters = nn.ModuleDict({
            str(idx): GraftedLayerAdapter(
                hidden_size=config.hidden_size,
                vocab_size=config.vocab_size,
                d_key=config.d_key,
                chunk_size=config.chunk_size,
                top_k=config.top_k,
                min_sim=config.min_sim,
                init_gate_bias=config.init_gate_bias,
                use_thought_blackboard=config.use_thought_blackboard,
                thought_slots=config.thought_slots,
                thought_dim=config.thought_dim,
                thought_delib_steps=config.thought_delib_steps,
                adaptive_delib_max_steps=getattr(config, "adaptive_delib_max_steps", 3),
                adaptive_delib_std_threshold=getattr(config, "adaptive_delib_std_threshold", 1.25),
                use_reasoning_bank=getattr(config, "use_reasoning_bank", True),
                reasoning_top_k_pos=getattr(config, "reasoning_top_k_pos", 2),
                reasoning_top_k_neg=getattr(config, "reasoning_top_k_neg", 2),
                reasoning_min_sim=getattr(config, "reasoning_min_sim", 0.55),
            ).to(device=backbone_device, dtype=torch.bfloat16 if backbone_device.type == "cuda" else torch.float32)
            for idx in valid_indices
        })

        last_ad = self.adapters[str(valid_indices[-1])]
        last_ad.retriever.capture_copy_data = True
        if getattr(config, "use_copy_head", True):
            self.copy_head = CopyPointerHead(
                hidden_size=config.hidden_size,
                d_key=config.d_key,
                init_gate_bias=-2.0,
            ).to(device=backbone_device, dtype=torch.bfloat16 if backbone_device.type == "cuda" else torch.float32)
        else:
            self.copy_head = None

        # Runtime context set per forward pass for hooks
        self._active_shelf_bank: Optional[ExternalShelfBank] = None
        self._active_reasoning_bank: Optional[ReasoningBank] = None
        self._active_input_ids: Optional[torch.Tensor] = None
        self._active_token_history: Optional[torch.Tensor] = None
        self._active_thought_state: Optional[torch.Tensor] = None
        self._active_aux_loss: Optional[torch.Tensor] = None
        self._hooks: List[Any] = []
        self._register_hooks(layers)

    @staticmethod
    def _locate_decoder_layers(backbone: nn.Module) -> nn.ModuleList:
        for attr_path in ("model.layers", "transformer.h", "gpt_neox.layers"):
            obj = backbone
            found = True
            for part in attr_path.split("."):
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    found = False
                    break
            if found and isinstance(obj, nn.ModuleList):
                return obj
        raise ValueError("Could not locate decoder ModuleList on backbone (expected model.layers / transformer.h).")

    def _register_hooks(self, layers: nn.ModuleList):
        def _backbone_pre_hook(_module, args, kwargs):
            cur_ids = None
            if "input_ids" in kwargs and kwargs["input_ids"] is not None:
                cur_ids = kwargs["input_ids"]
            elif len(args) > 0 and isinstance(args[0], torch.Tensor):
                cur_ids = args[0]
            if cur_ids is not None:
                self._active_input_ids = cur_ids
                if self._active_token_history is None or cur_ids.shape[1] > 1:
                    self._active_token_history = cur_ids
                else:
                    self._active_token_history = torch.cat([self._active_token_history, cur_ids], dim=1)

        self._hooks.append(self.backbone.register_forward_pre_hook(_backbone_pre_hook, with_kwargs=True))

        def _backbone_post_hook(_module, _inputs, output):
            if (
                self.copy_head is not None
                and self._active_shelf_bank is not None
                and self._active_shelf_bank.num_shelves > 0
                and hasattr(output, "logits")
                and output.logits is not None
            ):
                last_ad = self.adapters[str(self.config.graft_layers[-1])]
                copy_data = getattr(last_ad.retriever, "_last_copy_data", None)
                if copy_data is not None and last_ad.last_h is not None:
                    q_lex_emb = None
                    if self._active_token_history is not None:
                        tok_emb = self.backbone.get_input_embeddings()
                        hist_emb = tok_emb(self._active_token_history)
                        prev1 = F.pad(hist_emb[:, :-1, :], (0, 0, 1, 0))
                        prev2 = F.pad(hist_emb[:, :-2, :], (0, 0, 2, 0))
                        three_gram = hist_emb + 0.5 * prev1 + 0.25 * prev2
                        H_cur = last_ad.last_h.shape[1]
                        q_lex_emb = three_gram[:, -H_cur:, :]
                    output.logits = self.copy_head(output.logits, last_ad.last_h, copy_data, q_lex_emb=q_lex_emb)
            return output

        self._hooks.append(self.backbone.register_forward_hook(_backbone_post_hook))

        for idx in self.config.graft_layers:
            key = str(idx)

            def _make_hook(layer_key: str):
                def _hook(_module, _inputs, output):
                    # HF layers return either Tensor or (hidden_states, ...)
                    is_tuple = isinstance(output, tuple)
                    h = output[0] if is_tuple else output
                    adapter = self.adapters[layer_key]
                    tok_emb = self.backbone.get_input_embeddings()
                    tok_ids = (
                        self._active_input_ids
                        if (self._active_input_ids is not None and self._active_input_ids.shape[1] == h.shape[1])
                        else None
                    )

                    h_in = h.to(next(adapter.parameters()).dtype)
                    h_out, next_thought, aux = adapter(
                        h=h_in,
                        shelf_bank=self._active_shelf_bank,
                        token_embedding=tok_emb,
                        token_ids=tok_ids,
                        thought_state=self._active_thought_state,
                        reasoning_bank=self._active_reasoning_bank,
                    )
                    self._active_thought_state = next_thought
                    if self._active_aux_loss is None:
                        self._active_aux_loss = aux
                    else:
                        self._active_aux_loss = self._active_aux_loss + aux

                    h_out = h_out.to(h.dtype)
                    if is_tuple:
                        return (h_out,) + output[1:]
                    return h_out

                return _hook

            self._hooks.append(layers[idx].register_forward_hook(_make_hook(key)))

    def trainable_parameters(self):
        params = list(self.adapters.parameters())
        if self.copy_head is not None:
            params.extend(self.copy_head.parameters())
        return params

    def reasoning_parameters(self):
        params = []
        for ad in self.adapters.values():
            if ad.reasoning_retriever is not None:
                params.extend(ad.reasoning_retriever.parameters())
            if ad.thought_carryover is not None:
                params.extend(ad.thought_carryover.parameters())
        if self.copy_head is not None:
            params.extend(self.copy_head.parameters())
        return params

    def get_trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters() if p.requires_grad)

    @staticmethod
    def _collapse_thought_state(ts: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if ts is None:
            return None
        if ts.dim() == 4:
            return ts[:, -1, :, :].detach()
        return ts.detach()

    @torch.no_grad()
    def extract_state_key(self) -> Optional[torch.Tensor]:
        """Returns abstract reasoning-state key [B, d_key] from the last grafted layer."""
        last_key = str(self.config.graft_layers[-1])
        ad = self.adapters[last_key]
        if ad.reasoning_retriever is not None and ad.last_hidden_mean is not None:
            return F.normalize(ad.reasoning_retriever.state_q_proj(ad.last_hidden_mean), p=2, dim=-1)
        return None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        shelf_bank: Optional[ExternalShelfBank] = None,
        reasoning_bank: Optional[ReasoningBank] = None,
        thought_state: Optional[torch.Tensor] = None,
        return_thought_state: bool = False,
        memory_loss_weight: float = 0.01,
        **kwargs,
    ):
        self._active_shelf_bank = shelf_bank
        self._active_reasoning_bank = reasoning_bank
        self._active_input_ids = input_ids
        self._active_thought_state = thought_state
        self._active_aux_loss = None
        try:
            for ad in self.adapters.values():
                ad.retriever._cached_decode_search = None
            use_copy_loss = (
                labels is not None
                and self.copy_head is not None
                and shelf_bank is not None
                and shelf_bank.num_shelves > 0
            )
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None if use_copy_loss else labels,
                **kwargs,
            )
            if use_copy_loss and outputs.logits is not None:
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                # Compute loss in slices to avoid giant [B*T, V] float32 allocation
                B_l, T_l, V_l = shift_logits.shape
                loss_sum = shift_logits.new_zeros((), dtype=torch.float32)
                valid_cnt = 0
                for s_i in range(0, T_l, 256):
                    e_i = min(s_i + 256, T_l)
                    sl = shift_logits[:, s_i:e_i, :].reshape(-1, V_l).float()
                    lb = shift_labels[:, s_i:e_i].reshape(-1)
                    mask = lb != -100
                    if mask.any():
                        loss_sum = loss_sum + F.cross_entropy(sl, lb, ignore_index=-100, reduction="sum")
                        valid_cnt += int(mask.sum().item())
                outputs.loss = loss_sum / max(1, valid_cnt)
            if labels is not None and self._active_aux_loss is not None and outputs.loss is not None:
                outputs.loss = outputs.loss + memory_loss_weight * self._active_aux_loss.to(outputs.loss.device, outputs.loss.dtype)
            final_thought = self._collapse_thought_state(self._active_thought_state)
            if return_thought_state:
                return outputs, final_thought
            return outputs
        finally:
            self._active_shelf_bank = None
            self._active_reasoning_bank = None
            self._active_input_ids = None
            self._active_token_history = None
            self._active_thought_state = None
            self._active_aux_loss = None

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        shelf_bank: Optional[ExternalShelfBank] = None,
        reasoning_bank: Optional[ReasoningBank] = None,
        thought_state: Optional[torch.Tensor] = None,
        return_thought_state: bool = False,
        **gen_kwargs,
    ):
        self._active_shelf_bank = shelf_bank
        self._active_reasoning_bank = reasoning_bank
        self._active_input_ids = input_ids
        self._active_thought_state = thought_state
        self._active_aux_loss = None
        try:
            for ad in self.adapters.values():
                ad.retriever._cached_decode_search = None
            out_ids = self.backbone.generate(input_ids=input_ids, **gen_kwargs)
            final_thought = self._collapse_thought_state(self._active_thought_state)
            if return_thought_state:
                return out_ids, final_thought
            return out_ids
        finally:
            self._active_shelf_bank = None
            self._active_reasoning_bank = None
            self._active_input_ids = None
            self._active_token_history = None
            self._active_thought_state = None
            self._active_aux_loss = None

    def save_adapters(self, path: str, extra: Optional[Dict[str, Any]] = None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "adapters_state_dict": self.adapters.state_dict(),
        }
        if self.copy_head is not None:
            payload["copy_head_state_dict"] = self.copy_head.state_dict()
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load_adapters(self, path: str, map_location: str = "cpu", strict: bool = False) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        missing, unexpected = self.adapters.load_state_dict(ckpt["adapters_state_dict"], strict=strict)
        if self.copy_head is not None and "copy_head_state_dict" in ckpt:
            self.copy_head.load_state_dict(ckpt["copy_head_state_dict"], strict=strict)
        if missing:
            print(f"[*] Loaded adapters with {len(missing)} newly initialized reasoning parameters.")
        if unexpected:
            print(f"[!] Warning: {len(unexpected)} unexpected keys in adapter checkpoint.")
        return ckpt


def load_base_backbone(
    model_name_or_path: str,
    load_in_4bit: bool = True,
    device: str = "cuda",
    trust_remote_code: bool = True,
):
    """
    Loads a HuggingFace CausalLM (e.g. Nanbeige/Nanbeige4.3-3B) in 4-bit NF4 (for 12GB VRAM)
    or BF16/FP32, along with its tokenizer.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit and device.startswith("cuda"):
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as e:
            raise ImportError(
                "4-bit NF4 loading requires 'bitsandbytes' and 'accelerate' "
                "(pip install bitsandbytes accelerate)."
            ) from e

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        backbone = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )
    else:
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        backbone = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        ).to(device)

    return backbone, tokenizer
