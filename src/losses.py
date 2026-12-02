"""Loss functions for two-task floorplan segmentation.

balanced_entropy   – per-batch inverse-frequency weighted CE (DeepFloorplan port)
focal_loss         – focal CE with fixed per-class weights; robust to batch imbalance
lovasz_softmax     – differentiable surrogate that directly optimises IoU
plain_ce           – vanilla cross-entropy baseline
cross_two_tasks_weight – scalar room/boundary task balance weights
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# original DeepFloorplan loss (kept for reference / LOSS_TYPE="balanced")
# ──────────────────────────────────────────────────────────────────────────────

def balanced_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-batch inverse-frequency weighted CE.  logits:[N,C,H,W]  target:[N,H,W]."""
    n, c, h, w = logits.shape
    log_probs  = F.log_softmax(logits, dim=1)
    target_safe = target.clamp(0, c - 1)
    target_oh  = F.one_hot(target_safe, num_classes=c).permute(0, 3, 1, 2).to(log_probs.dtype)

    n_c    = target_oh.sum(dim=(0, 2, 3))
    total  = n_c.sum().clamp_min(1.0)
    inv    = (total - n_c).clamp_min(0.0)
    weights = inv / inv.sum().clamp_min(1.0)

    denom = float(n * h * w)
    per_class_loss = (-log_probs * target_oh).sum(dim=(0, 2, 3)) / denom
    return (weights * per_class_loss).sum() / float(c)


# ──────────────────────────────────────────────────────────────────────────────
# focal loss with optional fixed per-class weights
# ──────────────────────────────────────────────────────────────────────────────

def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    gamma: float = 2.0,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal CE loss.  logits:[N,C,H,W]  target:[N,H,W]  weight:[C] on same device."""
    n, c, h, w = logits.shape
    target_safe = target.clamp(0, c - 1)

    log_p = F.log_softmax(logits, dim=1)                              # [N,C,H,W]
    p     = log_p.exp()

    target_oh = F.one_hot(target_safe, c).permute(0, 3, 1, 2).to(p.dtype)  # [N,C,H,W]
    p_t     = (p     * target_oh).sum(dim=1)                         # [N,H,W]
    log_p_t = (log_p * target_oh).sum(dim=1)                         # [N,H,W]

    loss = -(1.0 - p_t).pow(gamma) * log_p_t                        # [N,H,W]

    if weight is not None:
        loss = loss * weight[target_safe]                             # broadcast [N,H,W]

    return loss.mean()


# ──────────────────────────────────────────────────────────────────────────────
# Lovász-Softmax  (direct differentiable IoU surrogate)
# ──────────────────────────────────────────────────────────────────────────────

def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Lovász extension gradient for a sorted ground-truth vector."""
    p   = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union        = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard      = 1.0 - intersection / union.clamp_min(1.0)
    if p > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def _lovasz_flat(probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Lovász-Softmax on a flat pixel set.  probs:[P,C]  labels:[P]."""
    if probs.numel() == 0:
        return probs.sum() * 0.0
    C = probs.shape[1]
    losses = []
    for c in labels.unique():
        c  = int(c)
        fg = (labels == c).float()
        errors = (fg - probs[:, c]).abs()
        sorted_errors, perm = errors.sort(descending=True)
        losses.append(torch.dot(sorted_errors, _lovasz_grad(fg[perm])))
    return torch.stack(losses).mean()


def lovasz_softmax(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Lovász-Softmax loss.  logits:[N,C,H,W]  labels:[N,H,W]."""
    probs = F.softmax(logits, dim=1)
    N, C, H, W = probs.shape
    per_img = []
    for n in range(N):
        p = probs[n].view(C, -1).t()    # [H*W, C]
        l = labels[n].view(-1)           # [H*W]
        per_img.append(_lovasz_flat(p, l))
    return torch.stack(per_img).mean()


# ──────────────────────────────────────────────────────────────────────────────
# task-balance and plain CE
# ──────────────────────────────────────────────────────────────────────────────

def cross_two_tasks_weight(
    room_target: torch.Tensor, boundary_target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar task-balance weights: minority task gets larger weight."""
    p_room = (room_target != 0).sum().to(torch.float32)
    p_bd   = (boundary_target != 0).sum().to(torch.float32)
    denom  = (p_room + p_bd).clamp_min(1.0)
    return p_bd / denom, p_room / denom


def plain_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, target)
