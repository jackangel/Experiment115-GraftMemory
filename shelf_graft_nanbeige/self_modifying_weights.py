"""
self_modifying_weights.py - In-Place TTT / SEAL-Style Self-Modifying Weight Layer
=================================================================================
Implements an in-place Test-Time Training (TTT) / SEAL-style fast-weight and
full-rank residual delta-weight neural sidecar operating on live llama.cpp
hidden states `h` and output logits, without modifying frozen GGUF weights on
disk or in C++ memory, and without low-rank A @ B adapter decompositions.

Architecture:
  1. LayerNorm(n_embd) + gated full-rank residual hidden-state delta block
     (`W_gate`, `W_delta` with SiLU activation and learnable scalar `alpha_gate`
     initialized to 0.0 so step-0 behavior is exact hidden-state identity).
  2. Associative Fast-Weight Memory Matrix `M_fast` (shape `(d_fast, d_fast)`)
     with key/output projections (`fast_key_proj`, `fast_out_proj`) and
     learnable scalar `alpha_fast`, supporting both AdamW inner-loop updates
     and Hebbian/delta fast-weight updates.
  3. Bounded logit modulation head (`logit_head` + `logit_scale`) producing
     `delta_logits` clamped to `[-max_delta_logit, +max_delta_logit]`.
  4. Anchor Regularization (L2 parameter drift + KL divergence against base
     logits) with gradient norm clipping and versioned snapshot/rollback
     persistence in sidecar `.pt` checkpoints.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sanitize_label(label: Optional[str]) -> str:
    if not label:
        return "auto"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip())
    return cleaned.strip("_")[:48] or "auto"


class SelfModifyingWeightLayer(nn.Module):
    """
    In-Place TTT / SEAL-style self-modifying fast-weight & full-rank delta-weight
    sidecar layer for frozen GGUF models.
    """

    def __init__(
        self,
        n_embd: int,
        n_vocab: int,
        d_fast: int = 256,
        max_delta_logit: float = 5.0,
        kl_weight: float = 0.1,
        l2_weight: float = 1e-3,
        lr: float = 1e-3,
        max_grad_norm: float = 1.0,
        device: Optional[Union[str, torch.device]] = None,
        weights_path: Optional[str] = None,
        snapshots_dir: Optional[str] = None,
    ):
        super().__init__()
        self.n_embd = int(n_embd)
        self.n_vocab = int(n_vocab)
        self.d_fast = int(d_fast)
        self.max_delta_logit = float(max_delta_logit)
        self.kl_weight = float(kl_weight)
        self.l2_weight = float(l2_weight)
        self.lr = float(lr)
        self.max_grad_norm = float(max_grad_norm)
        self.weights_path = weights_path
        self.snapshots_dir = snapshots_dir
        self.enabled = True

        target_device = torch.device(device) if device is not None else torch.device("cpu")

        # 1. Gated full-rank residual hidden-state delta block
        self.norm = nn.LayerNorm(self.n_embd)
        self.W_gate = nn.Linear(self.n_embd, self.n_embd)
        self.W_delta = nn.Linear(self.n_embd, self.n_embd)
        self.alpha_gate = nn.Parameter(torch.zeros(1))

        # 2. Associative fast-weight memory matrix M_fast + projections
        self.fast_key_proj = nn.Linear(self.n_embd, self.d_fast, bias=False)
        self.M_fast = nn.Parameter(torch.eye(self.d_fast) * 1e-4)
        self.fast_out_proj = nn.Linear(self.d_fast, self.n_embd, bias=False)
        self.alpha_fast = nn.Parameter(torch.zeros(1))

        # 3. Bounded logit modulation head
        self.logit_head = nn.Linear(self.n_embd, self.n_vocab, bias=False)
        nn.init.normal_(self.logit_head.weight, mean=0.0, std=1e-4)
        self.logit_scale = nn.Parameter(torch.tensor([1e-2], dtype=torch.float32))

        self.to(target_device)

        # Frozen anchor parameters for L2 regularization
        self.anchor_params: Dict[str, torch.Tensor] = {
            name: param.detach().clone().to(target_device)
            for name, param in self.named_parameters()
        }

        self.step_count: int = 0
        self.last_loss: Optional[float] = None
        self.last_kl: Optional[float] = None
        self.last_l2: Optional[float] = None
        self.metrics_history: List[Dict[str, Any]] = []

        self._optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.0)

    @property
    def device(self) -> torch.device:
        return self.alpha_gate.device

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _to_tensor(self, arr: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        if isinstance(arr, np.ndarray):
            t = torch.from_numpy(np.array(arr, copy=True))
        elif isinstance(arr, torch.Tensor):
            t = arr
        else:
            t = torch.tensor(arr)
        return t.to(device=self.device, dtype=torch.float32)

    def forward_hidden(self, hidden_state: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        """
        Compute modified hidden state `h_mod = h + alpha_gate * delta(h) + alpha_fast * h_fast`.
        Accepts shape `(n_embd,)` or `(B, n_embd)`.
        """
        h = self._to_tensor(hidden_state)
        squeeze = h.dim() == 1
        if squeeze:
            h = h.unsqueeze(0)

        h_norm = self.norm(h)
        gate = torch.sigmoid(self.W_gate(h_norm))
        delta = F.silu(self.W_delta(h_norm)) * gate

        k_fast = F.normalize(self.fast_key_proj(h_norm), p=2, dim=-1)
        v_fast = torch.matmul(k_fast, self.M_fast)
        h_fast = self.fast_out_proj(v_fast)

        h_mod = h + self.alpha_gate * delta + self.alpha_fast * h_fast
        return h_mod.squeeze(0) if squeeze else h_mod

    def forward_logit_delta(self, hidden_state: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        """
        Compute bounded logit modulation `delta_logits` of shape `(n_vocab,)` or `(B, n_vocab)`.
        Values are smoothly bounded within `[-max_delta_logit, +max_delta_logit]`.
        """
        h = self._to_tensor(hidden_state)
        squeeze = h.dim() == 1
        h_mod = self.forward_hidden(h)
        if squeeze and h_mod.dim() == 1:
            h_mod = h_mod.unsqueeze(0)

        raw_logits = self.logit_scale * self.logit_head(self.norm(h_mod))
        scale = max(self.max_delta_logit, 1e-6)
        bounded = scale * torch.tanh(raw_logits / scale)
        bounded = torch.clamp(bounded, -scale, scale)
        return bounded.squeeze(0) if squeeze else bounded

    @torch.no_grad()
    def apply_logit_delta(
        self,
        hidden_state: Union[torch.Tensor, np.ndarray],
        scores_base: Union[torch.Tensor, np.ndarray],
    ) -> torch.Tensor:
        """
        Apply `delta_logits` to `scores_base` (`scores_base + delta_logits`).
        """
        base = self._to_tensor(scores_base)
        delta = self.forward_logit_delta(hidden_state)
        return base + delta

    @torch.no_grad()
    def ttt_hebbian_update(
        self,
        hidden_state: Union[torch.Tensor, np.ndarray],
        lr_fast: float = 1e-2,
    ) -> float:
        """
        In-place Hebbian/delta fast-weight update on `M_fast` using normalized key-value
        outer-product error: `M_fast += lr_fast * k^T (k_mod - k @ M_fast)`.
        Returns the Frobenius norm of the update.
        """
        h = self._to_tensor(hidden_state)
        if h.dim() == 1:
            h = h.unsqueeze(0)
        h_norm = self.norm(h)
        k = F.normalize(self.fast_key_proj(h_norm), p=2, dim=-1)  # [B, d_fast]
        pred = torch.matmul(k, self.M_fast)
        err = k - pred
        upd = (lr_fast / max(k.shape[0], 1)) * torch.matmul(k.t(), err)
        self.M_fast.data.add_(upd)
        # Keep spectral/Frobenius norm bounded for long-running stability
        f_norm = float(torch.linalg.norm(self.M_fast.data).item())
        max_norm = float(self.d_fast)
        if f_norm > max_norm:
            self.M_fast.data.mul_(max_norm / f_norm)
        return float(torch.linalg.norm(upd).item())

    def compute_l2_anchor_loss(self) -> torch.Tensor:
        """
        Compute `l2_weight * sum(||p - p_anchor||^2)` across all trainable parameters.
        """
        loss = torch.zeros((), device=self.device, dtype=torch.float32)
        for name, param in self.named_parameters():
            anchor = self.anchor_params.get(name)
            if anchor is not None:
                loss = loss + torch.sum((param - anchor.to(self.device)) ** 2)
        return self.l2_weight * loss

    def compute_kl_anchor_loss(
        self,
        scores_base: torch.Tensor,
        delta_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute `kl_weight * KL(softmax(scores_base) || softmax(scores_base + delta_logits))`.
        """
        base = scores_base.detach()
        if base.dim() == 1:
            base = base.unsqueeze(0)
        delta = delta_logits.unsqueeze(0) if delta_logits.dim() == 1 else delta_logits
        scores_mod = base + delta

        p_base = F.softmax(base, dim=-1)
        log_p_mod = F.log_softmax(scores_mod, dim=-1)
        kl = F.kl_div(log_p_mod, p_base, reduction="batchmean")
        return self.kl_weight * kl

    def train_step(
        self,
        hidden_state: Union[torch.Tensor, np.ndarray],
        target_token_id: Union[int, torch.Tensor, List[int]],
        scores_base: Optional[Union[torch.Tensor, np.ndarray]] = None,
        steps: int = 1,
        lr: Optional[float] = None,
        apply_hebbian: bool = True,
    ) -> Dict[str, Any]:
        """
        Run inner-loop TTT / SEAL adaptation on `(hidden_state, target_token_id)`
        with Cross-Entropy + KL anchor + L2 anchor regularization and grad clipping.
        """
        if lr is not None and float(lr) != self.lr:
            for pg in self._optimizer.param_groups:
                pg["lr"] = float(lr)

        h = self._to_tensor(hidden_state)
        if h.dim() == 1:
            h = h.unsqueeze(0)
        batch_size = h.shape[0]

        if isinstance(target_token_id, int):
            targets = torch.full((batch_size,), target_token_id, dtype=torch.long, device=self.device)
        elif isinstance(target_token_id, list):
            targets = torch.tensor(target_token_id, dtype=torch.long, device=self.device).reshape(-1)
        else:
            targets = target_token_id.to(device=self.device, dtype=torch.long).reshape(-1)

        if scores_base is None:
            base = torch.zeros((batch_size, self.n_vocab), dtype=torch.float32, device=self.device)
        else:
            base = self._to_tensor(scores_base)
            if base.dim() == 1:
                base = base.unsqueeze(0)

        self.train()
        metrics: Dict[str, Any] = {}
        num_steps = max(int(steps), 1)
        for _ in range(num_steps):
            self._optimizer.zero_grad(set_to_none=True)
            delta_logits = self.forward_logit_delta(h)
            scores_mod = base + delta_logits

            ce_loss = F.cross_entropy(scores_mod, targets)
            kl_loss = self.compute_kl_anchor_loss(base, delta_logits)
            l2_loss = self.compute_l2_anchor_loss()
            total_loss = ce_loss + kl_loss + l2_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
            self._optimizer.step()

            if apply_hebbian:
                self.ttt_hebbian_update(h, lr_fast=min(self.lr * 5.0, 0.05))

            self.step_count += 1
            self.last_loss = float(total_loss.detach().item())
            self.last_kl = float(kl_loss.detach().item())
            self.last_l2 = float(l2_loss.detach().item())

            metrics = {
                "step": self.step_count,
                "loss": self.last_loss,
                "ce_loss": float(ce_loss.detach().item()),
                "kl_loss": self.last_kl,
                "l2_loss": self.last_l2,
                "delta_norm": float(torch.linalg.norm(delta_logits.detach()).item()),
                "timestamp": time.time(),
            }
            self.metrics_history.append(metrics)
            if len(self.metrics_history) > 1000:
                self.metrics_history = self.metrics_history[-1000:]

        self.eval()
        return metrics

    def save(self, path: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Persist self-modifying parameters, anchor state, and metrics to a sidecar `.pt` file.
        Never touches any `.gguf` file.
        """
        target_path = path or self.weights_path
        if not target_path:
            raise ValueError("No weights_path specified for SelfModifyingWeightLayer.save()")
        parent = os.path.dirname(os.path.abspath(target_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "anchor_params": {k: v.detach().cpu() for k, v in self.anchor_params.items()},
            "step_count": int(self.step_count),
            "last_loss": self.last_loss,
            "last_kl": self.last_kl,
            "last_l2": self.last_l2,
            "metrics_history": list(self.metrics_history),
            "config": {
                "n_embd": self.n_embd,
                "n_vocab": self.n_vocab,
                "d_fast": self.d_fast,
                "max_delta_logit": self.max_delta_logit,
                "kl_weight": self.kl_weight,
                "l2_weight": self.l2_weight,
                "lr": self.lr,
                "max_grad_norm": self.max_grad_norm,
            },
            "metadata": metadata or {},
            "saved_at": time.time(),
        }
        torch.save(payload, target_path)
        return target_path

    def load(self, path: Optional[str] = None) -> bool:
        """
        Load self-modifying parameters, anchor state, and metrics from a sidecar `.pt` file.
        """
        target_path = path or self.weights_path
        if not target_path or not os.path.exists(target_path):
            return False

        payload = torch.load(target_path, map_location=self.device, weights_only=False)
        if "state_dict" in payload:
            self.load_state_dict(payload["state_dict"])
        if "anchor_params" in payload:
            self.anchor_params = {
                k: v.detach().clone().to(self.device)
                for k, v in payload["anchor_params"].items()
            }
        self.step_count = int(payload.get("step_count", 0))
        self.last_loss = payload.get("last_loss")
        self.last_kl = payload.get("last_kl")
        self.last_l2 = payload.get("last_l2")
        self.metrics_history = list(payload.get("metrics_history", []))
        self._optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.0)
        self.eval()
        return True

    def _manifest_path(self, snap_dir: str) -> str:
        return os.path.join(snap_dir, "manifest.json")

    def _read_manifest(self, snap_dir: str) -> List[Dict[str, Any]]:
        mpath = self._manifest_path(snap_dir)
        if not os.path.exists(mpath):
            return []
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("snapshots"), list):
                return data["snapshots"]
            if isinstance(data, list):
                return data
        except Exception:
            pass
        return []

    def _write_manifest(self, snap_dir: str, entries: List[Dict[str, Any]]) -> None:
        mpath = self._manifest_path(snap_dir)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump({"snapshots": entries}, f, indent=2)

    def create_snapshot(
        self,
        snapshots_dir: Optional[str] = None,
        label: Optional[str] = None,
    ) -> str:
        """
        Save a versioned `.pt` snapshot (`snap_<timestamp>_<step>_<label>.pt`) and
        update `manifest.json`, returning `snapshot_id`.
        """
        snap_dir = snapshots_dir or self.snapshots_dir
        if not snap_dir:
            raise ValueError("No snapshots_dir specified for create_snapshot()")
        os.makedirs(snap_dir, exist_ok=True)

        ts_ms = int(time.time() * 1000)
        safe_label = _sanitize_label(label)
        snapshot_id = f"snap_{ts_ms}_{self.step_count}_{safe_label}"
        filename = f"{snapshot_id}.pt"
        snap_path = os.path.join(snap_dir, filename)

        meta = {
            "snapshot_id": snapshot_id,
            "label": safe_label,
            "step_count": self.step_count,
            "created_at": time.time(),
        }
        self.save(snap_path, metadata=meta)

        entries = self._read_manifest(snap_dir)
        entries.append(
            {
                "snapshot_id": snapshot_id,
                "filename": filename,
                "path": snap_path,
                "label": safe_label,
                "step_count": self.step_count,
                "last_loss": self.last_loss,
                "created_at": meta["created_at"],
            }
        )
        self._write_manifest(snap_dir, entries)
        return snapshot_id

    def list_snapshots(self, snapshots_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        snap_dir = snapshots_dir or self.snapshots_dir
        if not snap_dir or not os.path.isdir(snap_dir):
            return []
        return self._read_manifest(snap_dir)

    def rollback(
        self,
        snapshots_dir: Optional[str] = None,
        snapshot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Restore the specified `snapshot_id` (or most recent snapshot if `None`),
        reload weights into memory, re-save the active `weights_path` file if set,
        and return restored metadata.
        """
        snap_dir = snapshots_dir or self.snapshots_dir
        if not snap_dir:
            raise ValueError("No snapshots_dir specified for rollback()")

        entries = self._read_manifest(snap_dir)
        target_entry: Optional[Dict[str, Any]] = None
        if snapshot_id is None:
            if entries:
                target_entry = entries[-1]
        else:
            for entry in entries:
                if entry.get("snapshot_id") == snapshot_id:
                    target_entry = entry
                    break

        if target_entry is None:
            # Fallback to direct file lookup if snapshot_id matches a .pt file
            if snapshot_id is not None:
                candidate = os.path.join(snap_dir, f"{snapshot_id}.pt")
                if os.path.exists(candidate):
                    target_entry = {
                        "snapshot_id": snapshot_id,
                        "path": candidate,
                        "label": "direct",
                    }
        if target_entry is None:
            raise FileNotFoundError(f"Snapshot not found: {snapshot_id or '<latest>'}")

        snap_path = target_entry.get("path") or os.path.join(
            snap_dir, target_entry.get("filename", f"{target_entry['snapshot_id']}.pt")
        )
        if not os.path.exists(snap_path):
            raise FileNotFoundError(f"Snapshot file missing on disk: {snap_path}")

        loaded = self.load(snap_path)
        if not loaded:
            raise RuntimeError(f"Failed to load snapshot from {snap_path}")

        if self.weights_path:
            self.save(
                self.weights_path,
                metadata={
                    "rolled_back_from": target_entry.get("snapshot_id"),
                    "rolled_back_at": time.time(),
                },
            )

        return {
            "snapshot_id": target_entry.get("snapshot_id"),
            "label": target_entry.get("label"),
            "step_count": self.step_count,
            "created_at": target_entry.get("created_at"),
            "weights_path": self.weights_path,
            "restored_from": snap_path,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "step_count": int(self.step_count),
            "param_count": int(self.param_count),
            "last_loss": self.last_loss,
            "last_kl": self.last_kl,
            "last_l2": self.last_l2,
            "snapshots": self.list_snapshots(),
            "weights_path": self.weights_path,
            "snapshots_dir": self.snapshots_dir,
            "n_embd": self.n_embd,
            "n_vocab": self.n_vocab,
            "d_fast": self.d_fast,
        }
