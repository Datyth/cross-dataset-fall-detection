"""CTR-GCN encoder with masked pooling, fall classifier, latent future predictor and EMA target encoder.

Classification uses the whole 64-frame window. The past/future split only feeds the auxiliary losses.
Inference needs the encoder and classifier alone.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .ctrgcn import CTRGCN


@dataclass(frozen=True)
class Variant:
    augment: bool = False       # classifier sees T_d(x)
    predict: bool = False       # L_pred
    consistency: str = ""       # "", "feature" (E4-Feat) or "pdi" (E4-PDI)
    trajectory: bool = False    # adds hip displacement channels


VARIANTS = {
    "E0": Variant(), "E0+traj": Variant(trajectory=True), "E1": Variant(augment=True),
    "E2": Variant(predict=True), "E3": Variant(augment=True, predict=True),
    "E4-Feat": Variant(augment=True, predict=True, consistency="feature"),
    "E4-PDI": Variant(augment=True, predict=True, consistency="pdi"),
}


def masked_pool(features, mask):
    """(N,D,T',V) pooled over joints and over the downsampled steps that contain an observed frame."""
    steps = features.shape[2]
    stride = mask.shape[1] // steps
    valid = F.max_pool1d(mask[:, None].float(), stride, stride)[:, 0]
    pooled = features.mean(dim=3)
    return (pooled * valid[:, None]).sum(2) / valid.sum(1, keepdim=True).clamp_min(1)


def cosine_distance(u, v):
    return 1 - F.cosine_similarity(u, v, dim=-1)


class PDIModel(nn.Module):
    def __init__(self, variant: Variant, base_channels=64, classifier_init_std=.01):
        super().__init__()
        self.variant = variant
        self.encoder = CTRGCN(base_channels, 5 if variant.trajectory else 3)
        dim = self.encoder.out_channels
        self.classifier = nn.Linear(dim, 1)
        nn.init.normal_(self.classifier.weight, 0, classifier_init_std)
        nn.init.zeros_(self.classifier.bias)
        self.predictor = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.target = copy.deepcopy(self.encoder).eval()
        self.target.requires_grad_(False)

    def inputs(self, x):
        """(N,5,T,17) stored tensor -> (N,C,T,17,1) with the channels this variant uses."""
        return x[:, :self.encoder.in_channels, :, :, None]

    def encode(self, x, mask, encoder=None):
        return masked_pool((encoder or self.encoder)(self.inputs(x)), mask)

    def forward(self, x, mask):
        return self.classifier(self.encode(x, mask))[:, 0]

    # The target is in training mode whenever the model is (nn.Module.train recurses), so its BatchNorm layers
    # normalise with the statistics of the current batch. Using EMA-averaged running statistics instead
    # lags far behind the EMA weights and collapsed every future embedding onto nearly the same vector.

    @torch.no_grad()
    def monitor(self, x, mask, past):
        """Collapse check on the target branch: spread of future embeddings and matched-vs-shuffled error."""
        m_p, m_f = mask[:, :past], mask[:, past:]
        usable = m_p.any(1) & m_f.any(1)
        x, m_p, m_f = x[usable], m_p[usable], m_f[usable]
        was_training = self.target.training
        self.target.train()
        future = self.encode(x[:, :, past:], m_f, self.target)
        self.target.train(was_training)
        prediction = self.predictor(self.encode(x[:, :, :past], m_p))
        other = future.roll(len(future) // 2 + 1, dims=0)
        return {"target_spread": float(cosine_distance(future, other).mean()),
                "pred_matched": float(cosine_distance(prediction, future).mean()),
                "pred_shuffled": float(cosine_distance(prediction, other).mean())}

    @torch.no_grad()
    def update_target(self, tau):
        for slow, fast in zip(self.target.parameters(), self.encoder.parameters()):
            slow.lerp_(fast, 1 - tau)
        for slow, fast in zip(self.target.buffers(), self.encoder.buffers()):
            if slow.is_floating_point():
                slow.lerp_(fast, 1 - tau)
            else:
                slow.copy_(fast)

    def losses(self, x, mask, x_aug, mask_aug, labels, past, augment_past):
        """Return classification, prediction and consistency losses.

        `augment_past(x_past, mask_past)` applies T_d to the past half for the consistency terms.
        """
        v = self.variant
        logits = self(x_aug, mask_aug) if v.augment else self(x, mask)
        losses = {"cls": F.binary_cross_entropy_with_logits(logits, labels)}
        zero = logits.new_zeros(())
        losses["pred"] = losses["consistency"] = zero
        if not v.predict:
            return losses, logits
        x_p, m_p, x_f, m_f = x[:, :, :past], mask[:, :past], x[:, :, past:], mask[:, past:]
        z_p = self.encode(x_p, m_p)
        with torch.no_grad():
            z_future = self.encode(x_f, m_f, self.target)
        usable = (m_p.any(1) & m_f.any(1)).float()
        prediction = self.predictor(z_p)
        losses["pred"] = (cosine_distance(prediction, z_future) * usable).sum() / usable.sum().clamp_min(1)
        if v.consistency:
            x_t, m_t = augment_past(x_p, m_p)
            z_t = self.encode(x_t, m_t)
            if v.consistency == "feature":
                distance = cosine_distance(z_t, z_p.detach())
            else:  # the clean branch is the fixed reference in both consistency variants
                distance = cosine_distance(self.predictor(z_t), prediction.detach())
            has_past = m_p.any(1).float()
            losses["consistency"] = (distance * has_past).sum() / has_past.sum().clamp_min(1)
        return losses, logits
