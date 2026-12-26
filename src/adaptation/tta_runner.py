"""Test-Time Adaptation (TTA) module for SonoDebias-MIL.

Implements label-free cross-radiologist adaptation methods (REQ-04, EXP-06):
  1. AdaBN  - Target-domain BatchNorm running statistics calibration.
  2. TTAug  - Ultrasound-safe Test-Time Augmentation (h-flip + gamma/contrast).
  3. TENT   - Test-Time Entropy Minimization on BatchNorm affine parameters
              with explicit collapse guards (gradient clipping + entropy floor + rollback).
  4. Combined modes: adabn_ttaug, tent_ttaug.

Supports both single-image CNNs (e.g., ImageBaseline for organ/anomaly)
and patient-level MIL models (GatedAttentionMIL).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TTAConfig:
    """Configuration for Test-Time Adaptation."""

    method: str = "tent"
    # AdaBN settings
    adabn_passes: int = 1
    adabn_momentum: Optional[float] = None  # None => exact cumulative moving average
    adapt_frozen_bn: bool = False
    # TENT settings
    tent_steps: int = 1
    tent_lr: float = 1e-4
    tent_weight_decay: float = 0.0
    tent_optimizer: str = "adam"
    episodic: bool = False
    max_grad_norm: float = 1.0
    entropy_collapse_min: float = 0.05
    confidence_collapse_max: float = 0.98
    min_batch_size: int = 2
    # TTAug settings
    horizontal_flip: bool = True
    gammas: Tuple[float, ...] = (0.85, 1.0, 1.15)
    scales: Tuple[float, ...] = (1.0,)
    # Normalization constants used to invert/reapply normalization during gamma TTAug
    norm_mean: Tuple[float, float, float] = IMAGENET_MEAN
    norm_std: Tuple[float, float, float] = IMAGENET_STD

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path], method: str = "tent") -> "TTAConfig":
        cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        tta_cfg = cfg.get("tta", {})
        adabn = tta_cfg.get("adabn", {})
        tent = tta_cfg.get("tent", {})
        ttaug = tta_cfg.get("ttaug", {})
        norm = cfg.get("normalization", {})
        return cls(
            method=method.lower(),
            adabn_passes=int(adabn.get("num_passes", 1)),
            adabn_momentum=adabn.get("momentum", None),
            adapt_frozen_bn=bool(adabn.get("adapt_frozen_bn", False)),
            tent_steps=int(tent.get("steps", 1)),
            tent_lr=float(tent.get("lr", 1e-4)),
            tent_weight_decay=float(tent.get("weight_decay", 0.0)),
            tent_optimizer=str(tent.get("optimizer", "adam")).lower(),
            episodic=bool(tent.get("episodic", False)),
            max_grad_norm=float(tent.get("max_grad_norm", 1.0)),
            entropy_collapse_min=float(tent.get("entropy_collapse_min", 0.05)),
            confidence_collapse_max=float(tent.get("confidence_collapse_max", 0.98)),
            min_batch_size=int(tent.get("min_batch_size", 2)),
            horizontal_flip=bool(ttaug.get("horizontal_flip", True)),
            gammas=tuple(float(g) for g in ttaug.get("gammas", [0.85, 1.0, 1.15])),
            scales=tuple(float(s) for s in ttaug.get("scales", [1.0])),
            norm_mean=tuple(float(m) for m in norm.get("mean", IMAGENET_MEAN)),
            norm_std=tuple(float(s) for s in norm.get("std", IMAGENET_STD)),
        )


@dataclass
class TTAStats:
    """Diagnostic statistics recorded during TTA for collapse monitoring."""

    method: str
    batches_seen: int = 0
    tent_updates: int = 0
    rollbacks: int = 0
    skipped_small_batches: int = 0
    mean_entropies: List[float] = field(default_factory=list)
    mean_confidences: List[float] = field(default_factory=list)

    def summary(self) -> Dict[str, float]:
        return {
            "method": self.method,
            "batches_seen": self.batches_seen,
            "tent_updates": self.tent_updates,
            "rollbacks": self.rollbacks,
            "skipped_small_batches": self.skipped_small_batches,
            "avg_entropy": float(np.mean(self.mean_entropies)) if self.mean_entropies else float("nan"),
            "min_entropy": float(np.min(self.mean_entropies)) if self.mean_entropies else float("nan"),
            "avg_confidence": float(np.mean(self.mean_confidences)) if self.mean_confidences else float("nan"),
        }


def is_bn_module(module: nn.Module) -> bool:
    return isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))


def collect_bn_modules(model: nn.Module, adapt_frozen_bn: bool = False) -> List[Tuple[str, nn.Module]]:
    """Return BatchNorm modules eligible for TTA."""
    selected: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if not is_bn_module(module):
            continue
        if not adapt_frozen_bn:
            # Skip layers whose affine parameters were intentionally frozen during training
            params = list(module.parameters())
            if params and all(not p.requires_grad for p in params):
                continue
        selected.append((name, module))
    # Fallback: if all BN layers were frozen (e.g., checkpoint loaded with requires_grad=False),
    # adapt all BN layers when explicitly requested or when none are trainable.
    if not selected:
        for name, module in model.named_modules():
            if is_bn_module(module):
                selected.append((name, module))
    return selected


def snapshot_bn_state(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """Capture a lightweight copy of all BatchNorm buffers and affine parameters."""
    snap: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, module in model.named_modules():
        if is_bn_module(module):
            snap[name] = {k: v.detach().clone() for k, v in module.state_dict().items()}
    return snap


def restore_bn_state(model: nn.Module, snap: Dict[str, Dict[str, torch.Tensor]]) -> None:
    """Restore BatchNorm state captured by snapshot_bn_state."""
    for name, module in model.named_modules():
        if name in snap:
            module.load_state_dict(snap[name])


def prediction_entropy_and_confidence(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample Shannon entropy and max predicted probability.

    Supports:
      - Binary single-logit outputs: shape [B] or [B, 1] or scalar []
      - Multi-class logits: shape [B, C] with C >= 2
    """
    eps = 1e-6
    if logits.ndim == 0:
        logits = logits.unsqueeze(0)

    if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[-1] == 1):
        probs_pos = torch.sigmoid(logits.view(-1)).clamp(eps, 1.0 - eps)
        probs_neg = 1.0 - probs_pos
        entropy = -(probs_pos * torch.log(probs_pos) + probs_neg * torch.log(probs_neg))
        confidence = torch.maximum(probs_pos, probs_neg)
        return entropy, confidence

    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1)
    confidence = probs.max(dim=-1).values
    return entropy, confidence


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert raw logits to probabilities (sigmoid for 1-logit binary, softmax otherwise)."""
    if logits.ndim == 0:
        return torch.sigmoid(logits).unsqueeze(0)
    if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[-1] == 1):
        return torch.sigmoid(logits.view(-1))
    return F.softmax(logits, dim=-1)


def apply_gamma_to_normalized(
    x: torch.Tensor,
    gamma: float,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Apply gamma correction in pixel [0, 1] space on a normalized [B, 3, H, W] tensor."""
    if abs(gamma - 1.0) < 1e-6:
        return x
    mean_t = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    img = (x * std_t + mean_t).clamp(0.0, 1.0)
    img = torch.pow(img.clamp(1e-6, 1.0), gamma)
    return (img - mean_t) / std_t


def build_ttaug_views(
    x: torch.Tensor,
    horizontal_flip: bool = True,
    gammas: Sequence[float] = (0.85, 1.0, 1.15),
    scales: Sequence[float] = (1.0,),
    norm_mean: Tuple[float, float, float] = IMAGENET_MEAN,
    norm_std: Tuple[float, float, float] = IMAGENET_STD,
) -> List[torch.Tensor]:
    """Generate ultrasound-safe Test-Time Augmentation views for [B, 3, H, W] input."""
    _, _, orig_h, orig_w = x.shape
    views: List[torch.Tensor] = []
    flip_flags = [False, True] if horizontal_flip else [False]

    for scale in scales:
        if abs(scale - 1.0) > 1e-6:
            scaled_h = max(32, int(round(orig_h * scale)))
            scaled_w = max(32, int(round(orig_w * scale)))
            x_scaled = F.interpolate(x, size=(scaled_h, scaled_w), mode="bilinear", align_corners=False)
            x_scaled = F.interpolate(x_scaled, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        else:
            x_scaled = x

        for gamma in gammas:
            x_gamma = apply_gamma_to_normalized(x_scaled, gamma, mean=norm_mean, std=norm_std)
            for do_flip in flip_flags:
                views.append(torch.flip(x_gamma, dims=[-1]) if do_flip else x_gamma)

    return views


class TTARunner:
    """Unified Test-Time Adaptation runner for CNN and Gated-Attention MIL models."""

    SUPPORTED_METHODS = {"none", "adabn", "ttaug", "tent", "adabn_ttaug", "tent_ttaug"}

    def __init__(
        self,
        model: nn.Module,
        config: TTAConfig,
        device: Union[str, torch.device] = "cpu",
        is_mil: bool = False,
    ) -> None:
        method = config.method.lower()
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported TTA method '{method}'. Choose from {sorted(self.SUPPORTED_METHODS)}")

        self.device = torch.device(device)
        self.config = config
        self.is_mil = is_mil
        # Always operate on a deep copy so the caller's source checkpoint weights stay untouched
        self.model = copy.deepcopy(model).to(self.device)
        self.initial_bn_state = snapshot_bn_state(self.model)
        self.stats = TTAStats(method=method)

        self.bn_modules = collect_bn_modules(self.model, adapt_frozen_bn=config.adapt_frozen_bn)
        self._optimizer: Optional[torch.optim.Optimizer] = None
        if "tent" in method:
            self._configure_tent()

    def _set_eval_except_selected_bn(self, bn_train_mode: bool) -> None:
        """Keep Dropout and non-BN layers in eval mode; toggle only selected BN layers."""
        self.model.eval()
        if bn_train_mode:
            for _, module in self.bn_modules:
                module.train()

    def _configure_tent(self) -> None:
        """Freeze all parameters except BatchNorm affine (weight/bias) parameters."""
        for p in self.model.parameters():
            p.requires_grad_(False)

        bn_params: List[nn.Parameter] = []
        for _, module in self.bn_modules:
            for p in module.parameters():
                p.requires_grad_(True)
                bn_params.append(p)

        if not bn_params:
            raise RuntimeError("TENT requested, but no adaptable BatchNorm affine parameters were found.")

        if self.config.tent_optimizer == "sgd":
            self._optimizer = torch.optim.SGD(
                bn_params,
                lr=self.config.tent_lr,
                momentum=0.9,
                weight_decay=self.config.tent_weight_decay,
            )
        else:
            self._optimizer = torch.optim.Adam(
                bn_params,
                lr=self.config.tent_lr,
                weight_decay=self.config.tent_weight_decay,
            )

    def reset(self) -> None:
        """Restore BatchNorm statistics and affine parameters to pre-TTA state."""
        restore_bn_state(self.model, self.initial_bn_state)
        if "tent" in self.config.method:
            self._configure_tent()

    def _forward_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass returning (logits, optional_attention_weights)."""
        out = self.model(x)
        if self.is_mil:
            logit, attention = out
            return logit, attention
        return out, None

    @torch.no_grad()
    def calibrate_adabn(self, inputs: Iterable[torch.Tensor]) -> None:
        """Run label-free AdaBN passes over target-domain batches or patient bags."""
        original_momenta: Dict[str, Optional[float]] = {}
        for name, module in self.bn_modules:
            original_momenta[name] = module.momentum
            module.reset_running_stats()
            module.momentum = self.config.adabn_momentum

        self._set_eval_except_selected_bn(bn_train_mode=True)
        try:
            cached_inputs = list(inputs) if self.config.adabn_passes > 1 else None
            for _ in range(self.config.adabn_passes):
                stream = cached_inputs if cached_inputs is not None else inputs
                for batch in stream:
                    x = batch[0] if isinstance(batch, (tuple, list)) else batch
                    if x.shape[0] < self.config.min_batch_size:
                        self.stats.skipped_small_batches += 1
                        continue
                    x = x.to(self.device)
                    self._forward_logits(x)
        finally:
            for name, module in self.bn_modules:
                module.momentum = original_momenta[name]
            self.model.eval()

    def _tent_step(self, x: torch.Tensor) -> None:
        """Perform collapse-guarded TENT entropy minimization on a single batch or MIL bag."""
        assert self._optimizer is not None
        if x.shape[0] < self.config.min_batch_size:
            self.stats.skipped_small_batches += 1
            return

        if self.config.episodic:
            self.reset()

        pre_step_snap = snapshot_bn_state(self.model)
        self._set_eval_except_selected_bn(bn_train_mode=True)

        for _ in range(self.config.tent_steps):
            self._optimizer.zero_grad(set_to_none=True)
            logits, _ = self._forward_logits(x)
            entropy, confidence = prediction_entropy_and_confidence(logits)
            mean_ent = float(entropy.mean().item())
            mean_conf = float(confidence.mean().item())

            # Collapse guard BEFORE applying update if already collapsed or non-finite
            if not np.isfinite(mean_ent):
                restore_bn_state(self.model, pre_step_snap)
                self.stats.rollbacks += 1
                break

            loss = entropy.mean()
            loss.backward()

            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    max_norm=self.config.max_grad_norm,
                )
            self._optimizer.step()
            self.stats.tent_updates += 1

            # Post-update collapse check
            with torch.no_grad():
                self._set_eval_except_selected_bn(bn_train_mode=False)
                post_logits, _ = self._forward_logits(x)
                post_ent, post_conf = prediction_entropy_and_confidence(post_logits)
                post_ent_val = float(post_ent.mean().item())
                post_conf_val = float(post_conf.mean().item())

            collapsed = (
                (not np.isfinite(post_ent_val))
                or (post_ent_val < self.config.entropy_collapse_min and post_conf_val > self.config.confidence_collapse_max)
            )
            if collapsed:
                restore_bn_state(self.model, pre_step_snap)
                self.stats.rollbacks += 1
                break

            # Keep pre_step_snap fresh for multi-step TENT
            pre_step_snap = snapshot_bn_state(self.model)
            self._set_eval_except_selected_bn(bn_train_mode=True)

        self.model.eval()

    @torch.no_grad()
    def _predict_single(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Predict probabilities (and optional attention weights) with or without TTAug."""
        self.model.eval()
        use_ttaug = "ttaug" in self.config.method
        if not use_ttaug:
            logits, attn = self._forward_logits(x)
            ent, conf = prediction_entropy_and_confidence(logits)
            self.stats.mean_entropies.append(float(ent.mean().item()))
            self.stats.mean_confidences.append(float(conf.mean().item()))
            return logits_to_probs(logits), attn

        views = build_ttaug_views(
            x,
            horizontal_flip=self.config.horizontal_flip,
            gammas=self.config.gammas,
            scales=self.config.scales,
            norm_mean=self.config.norm_mean,
            norm_std=self.config.norm_std,
        )
        prob_accum: Optional[torch.Tensor] = None
        attn_accum: Optional[torch.Tensor] = None
        ent_vals: List[float] = []
        conf_vals: List[float] = []

        for view in views:
            logits, attn = self._forward_logits(view)
            ent, conf = prediction_entropy_and_confidence(logits)
            ent_vals.append(float(ent.mean().item()))
            conf_vals.append(float(conf.mean().item()))
            probs = logits_to_probs(logits)
            prob_accum = probs if prob_accum is None else (prob_accum + probs)
            if attn is not None:
                attn_accum = attn if attn_accum is None else (attn_accum + attn)

        assert prob_accum is not None
        mean_probs = prob_accum / len(views)
        mean_attn = (attn_accum / len(views)) if attn_accum is not None else None
        self.stats.mean_entropies.append(float(np.mean(ent_vals)))
        self.stats.mean_confidences.append(float(np.mean(conf_vals)))
        return mean_probs, mean_attn

    def adapt_and_predict_batch(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Adapt (if TENT) and return probabilities (+ attention for MIL) for one batch/bag."""
        x = x.to(self.device)
        self.stats.batches_seen += 1
        if "tent" in self.config.method:
            self._tent_step(x)
        return self._predict_single(x)

    def predict_loader(self, loader: Iterable) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Run full TTA pipeline over a standard PyTorch DataLoader returning (x, y) tuples."""
        if "adabn" in self.config.method:
            self.calibrate_adabn(loader)

        y_true_list: List[np.ndarray] = []
        y_prob_list: List[np.ndarray] = []

        for batch in loader:
            x, y = batch[0], batch[1]
            probs, _ = self.adapt_and_predict_batch(x)
            y_prob_list.append(probs.detach().cpu().numpy())
            y_true_list.append(y.detach().cpu().numpy() if torch.is_tensor(y) else np.asarray(y))

        y_true = np.concatenate(y_true_list, axis=0)
        y_prob = np.concatenate(y_prob_list, axis=0)
        return y_true, y_prob, self.stats.summary()

    def predict_mil_dataset(self, dataset) -> Tuple[np.ndarray, np.ndarray, List, List[np.ndarray], Dict[str, float]]:
        """Run full TTA pipeline over a PatientBagDataset yielding (bag, label, patient_id)."""
        if not self.is_mil:
            raise ValueError("TTARunner was initialized with is_mil=False; set is_mil=True for MIL datasets.")

        if "adabn" in self.config.method:
            self.calibrate_adabn(dataset[i][0] for i in range(len(dataset)))

        y_true: List[int] = []
        y_prob: List[float] = []
        patient_ids: List = []
        attentions: List[np.ndarray] = []

        for idx in range(len(dataset)):
            bag, label, pid = dataset[idx]
            prob, attn = self.adapt_and_predict_batch(bag)
            y_true.append(int(label.item()) if torch.is_tensor(label) else int(label))
            y_prob.append(float(prob.view(-1)[0].item()))
            patient_ids.append(pid)
            attentions.append(attn.detach().cpu().numpy() if attn is not None else np.array([]))

        return (
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_prob, dtype=np.float32),
            patient_ids,
            attentions,
            self.stats.summary(),
        )


def _run_self_test() -> None:
    """Synthetic smoke test verifying all TTA methods on CNN and GatedAttentionMIL."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.abmil import GatedAttentionMIL
    from models.baseline import ImageBaseline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TTA Self-Test] Running on device: {device}")
    torch.manual_seed(42)

    # 1. Single-image CNN test (10-class organ model)
    cnn = ImageBaseline(num_classes=10)
    synth_batches = [(torch.randn(4, 3, 224, 224), torch.randint(0, 10, (4,))) for _ in range(3)]
    for method in ["none", "adabn", "ttaug", "tent", "adabn_ttaug", "tent_ttaug"]:
        cfg = TTAConfig(method=method, tent_steps=1, tent_lr=1e-4, gammas=(0.9, 1.0, 1.1))
        runner = TTARunner(cnn, cfg, device=device, is_mil=False)
        y_true, y_prob, summary = runner.predict_loader(synth_batches)
        assert y_true.shape == (12,), f"Unexpected y_true shape: {y_true.shape}"
        assert y_prob.shape == (12, 10), f"Unexpected y_prob shape: {y_prob.shape}"
        assert np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-4), "Softmax probabilities do not sum to 1"
        print(f"  [CNN  | {method:11s}] OK | summary={summary}")

    # 2. Patient-level GatedAttentionMIL test
    mil = GatedAttentionMIL(embedding_dim=512, attention_dim=128, dropout=0.25, pretrained=False, freeze_early_layers=True)
    synth_bags = [
        (torch.randn(6, 3, 224, 224), torch.tensor(1.0), 101),
        (torch.randn(4, 3, 224, 224), torch.tensor(0.0), 102),
        (torch.randn(1, 3, 224, 224), torch.tensor(1.0), 103),  # edge case: bag size 1
    ]
    for method in ["none", "adabn", "ttaug", "tent", "adabn_ttaug", "tent_ttaug"]:
        cfg = TTAConfig(method=method, tent_steps=1, tent_lr=1e-4, gammas=(0.9, 1.0, 1.1))
        runner = TTARunner(mil, cfg, device=device, is_mil=True)
        y_true, y_prob, pids, attns, summary = runner.predict_mil_dataset(synth_bags)
        assert y_true.shape == (3,) and y_prob.shape == (3,)
        assert np.all((y_prob >= 0.0) & (y_prob <= 1.0))
        assert len(pids) == 3 and len(attns) == 3
        print(f"  [MIL  | {method:11s}] OK | summary={summary}")

    print("[TTA Self-Test] All 12 checks passed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SonoDebias-MIL Test-Time Adaptation Runner")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic CNN + ABMIL smoke tests.")
    parser.add_argument("--config", default="configs/train_abmil_tta.yaml", help="Path to YAML TTA config.")
    parser.add_argument("--method", default="tent", choices=sorted(TTARunner.SUPPORTED_METHODS))
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
    else:
        cfg = TTAConfig.from_yaml(args.config, method=args.method)
        print("Loaded TTA config:", cfg)


if __name__ == "__main__":
    main()
