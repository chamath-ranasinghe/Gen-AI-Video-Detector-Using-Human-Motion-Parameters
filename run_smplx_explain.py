#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
"""
run_smplx_explain.py

On-demand SMPL-X explainability for a single video — bundles three analyses:

  1. VideoEvidenceAnalyzer  — rule-based evidence from motion signals (numpy-only)
  2. Temporal signal chart  — per-frame body-motion / orientation magnitude plot
  3. Attention Visualization — Transformer multi-head attention heatmap (torch)
  4. Feature Ablation        — per-feature confidence-drop analysis (torch, slowest)

The script loads the SMPL-X deepfake detector from `detector_output/best_model.pth`
(relative to this script) for analyses 3 and 4.  Analyses 1 and 2 run even if the
model cannot be loaded.

CLI
---
python run_smplx_explain.py \\
    --npz         /path/to/all_frame_params.npz \\
    --output-dir  /path/to/output \\
    --output-json /path/to/result.json \\
    [--model-path /path/to/best_model.pth]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE          = Path(__file__).resolve().parent
_DEFAULT_MODEL = _HERE / "detector_output" / "best_model.pth"

# Make sure expose dir is on sys.path for deepfake_detector / explainability_toolkit
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


# ===========================================================================
# Part 1 — VideoEvidenceAnalyzer (numpy-only, inlined)
# ===========================================================================

class VideoEvidenceAnalyzer:
    """Rule-based evidence analysis from SMPL-X frame parameters."""

    MIN_VALID_FRAMES: int = 15
    SHAPE_VARIANCE_WARN: float = 0.12
    ORIENT_VARIANCE_WARN: float = 0.60
    HAND_ZERO_RATIO_WARN: float = 0.40
    FACE_ZERO_RATIO_WARN: float = 0.40

    SMOOTH_BODY_MOTION_THRESH: float = 0.025
    NATURAL_BODY_MOTION_THRESH: float = 0.060
    SMOOTH_ORIENT_THRESH: float = 0.015
    NATURAL_ORIENT_THRESH: float = 0.150
    STABLE_SHAPE_THRESH: float = 0.005
    HIGH_EXPR_DRIFT_THRESH: float = 0.030

    _SEVERITY_HIGH   = "high"
    _SEVERITY_MEDIUM = "medium"

    def analyze(self, video_params_path: str) -> dict:
        data   = np.load(video_params_path, allow_pickle=True)
        params = data["params"]
        signals  = self._compute_signals(params)
        warnings = self._check_quality(signals)
        evidence = self._build_evidence(signals)
        is_reliable = not any(
            w["severity"] == self._SEVERITY_HIGH for w in warnings
        )
        return {
            "video_path":       video_params_path,
            "signals":          signals,
            "quality_warnings": warnings,
            "evidence":         evidence,
            "is_reliable":      is_reliable,
        }

    def _compute_signals(self, params) -> dict:
        n = len(params)
        if n == 0:
            return {"n_valid_frames": 0,
                    "_body_motion_per_frame": np.array([0.0]),
                    "_orient_change_per_frame": np.array([0.0])}

        body_poses = np.array([p["body_pose"].flatten()       for p in params])
        betas_all  = np.array([p["betas"].flatten()           for p in params])
        lhand      = np.array([p["left_hand_pose"].flatten()  for p in params])
        rhand      = np.array([p["right_hand_pose"].flatten() for p in params])
        expression = np.array([p["expression"].flatten()      for p in params])
        gorient    = np.array([p["global_orient"].flatten()   for p in params])

        def near_zero_ratio(arr):
            return float(np.mean(np.abs(arr).mean(axis=1) < 1e-4))

        if n > 1:
            body_diffs    = np.diff(body_poses, axis=0)
            gorient_diffs = np.diff(gorient, axis=0)
            body_motion_std   = float(np.std(body_diffs))
            body_motion_mean  = float(np.mean(np.abs(body_diffs)))
            orient_std        = float(np.std(gorient_diffs))
            orient_max_jump   = float(np.max(np.abs(gorient_diffs)))
            body_motion_per_frame   = np.concatenate([[0.0], np.mean(np.abs(body_diffs), axis=1)])
            orient_change_per_frame = np.concatenate([[0.0], np.mean(np.abs(gorient_diffs), axis=1)])
        else:
            body_motion_std = body_motion_mean = orient_std = orient_max_jump = 0.0
            body_motion_per_frame   = np.array([0.0])
            orient_change_per_frame = np.array([0.0])

        return {
            "n_valid_frames":            n,
            "body_motion_std":           body_motion_std,
            "body_motion_mean_diff":     body_motion_mean,
            "shape_variance":            float(np.var(betas_all, axis=0).mean()),
            "lhand_zero_ratio":          near_zero_ratio(lhand),
            "rhand_zero_ratio":          near_zero_ratio(rhand),
            "expr_zero_ratio":           near_zero_ratio(expression),
            "expr_variance":             float(np.var(expression, axis=0).mean()),
            "orient_std":                orient_std,
            "orient_max_jump":           orient_max_jump,
            "_body_motion_per_frame":    body_motion_per_frame,
            "_orient_change_per_frame":  orient_change_per_frame,
        }

    def _check_quality(self, signals: dict) -> list:
        warnings = []

        def warn(code, message, severity, value=None):
            w = {"code": code, "message": message, "severity": severity}
            if value is not None:
                w["value"] = value
            warnings.append(w)

        n = signals.get("n_valid_frames", 0)
        if n < self.MIN_VALID_FRAMES:
            warn("LOW_FRAME_COUNT",
                 "Too few valid body-pose frames detected (%d < %d required). "
                 "The prediction may be unreliable." % (n, self.MIN_VALID_FRAMES),
                 self._SEVERITY_HIGH, value=n)
        if signals.get("shape_variance", 0) > self.SHAPE_VARIANCE_WARN:
            warn("UNSTABLE_BODY_SHAPE",
                 "Body shape parameters vary significantly across frames "
                 "(variance %.4f)." % signals["shape_variance"],
                 self._SEVERITY_HIGH, value=signals["shape_variance"])
        lh = signals.get("lhand_zero_ratio", 0)
        rh = signals.get("rhand_zero_ratio", 0)
        if lh > self.HAND_ZERO_RATIO_WARN or rh > self.HAND_ZERO_RATIO_WARN:
            warn("MISSING_HAND_DATA",
                 "Hand pose parameters are absent or zeroed in %.0f%% of frames."
                 % (max(lh, rh) * 100),
                 self._SEVERITY_MEDIUM, value=max(lh, rh))
        if signals.get("expr_zero_ratio", 0) > self.FACE_ZERO_RATIO_WARN:
            warn("MISSING_FACE_DATA",
                 "Facial expression parameters are absent or zeroed in "
                 "%.0f%% of frames." % (signals["expr_zero_ratio"] * 100),
                 self._SEVERITY_MEDIUM, value=signals["expr_zero_ratio"])
        if signals.get("orient_std", 0) > self.ORIENT_VARIANCE_WARN:
            warn("HIGH_ORIENTATION_VARIANCE",
                 "Body orientation changes are unusually large (std %.3f)."
                 % signals["orient_std"],
                 self._SEVERITY_MEDIUM, value=signals["orient_std"])
        return warnings

    def _build_evidence(self, signals: dict) -> dict:
        supports_fake, supports_real = [], []

        def add_fake(signal, desc, value):
            supports_fake.append({"signal": signal, "description": desc, "value": value})

        def add_real(signal, desc, value):
            supports_real.append({"signal": signal, "description": desc, "value": value})

        bms = signals.get("body_motion_std")
        if bms is not None:
            if bms < self.SMOOTH_BODY_MOTION_THRESH:
                add_fake("motion_smoothness",
                         "Unusually smooth body-pose transitions (std %.4f). "
                         "AI-generated motion is often over-smoothed." % bms, bms)
            elif bms > self.NATURAL_BODY_MOTION_THRESH:
                add_real("motion_dynamics",
                         "Body-pose temporal variation (std %.4f) is consistent "
                         "with natural human movement." % bms, bms)

        os_ = signals.get("orient_std")
        if os_ is not None:
            if os_ < self.SMOOTH_ORIENT_THRESH:
                add_fake("orientation_stability",
                         "Body/head orientation is suspiciously static (std %.4f). "
                         "Real recordings typically show natural drift." % os_, os_)
            elif os_ > self.NATURAL_ORIENT_THRESH:
                add_real("orientation_dynamics",
                         "Body orientation shows natural variation (std %.4f)." % os_, os_)

        sv = signals.get("shape_variance")
        if sv is not None and sv < self.STABLE_SHAPE_THRESH:
            add_real("shape_consistency",
                     "Body shape parameters are highly consistent (variance %.5f), "
                     "indicating stable single-subject tracking." % sv, sv)

        ev = signals.get("expr_variance")
        if ev is not None and ev > self.HIGH_EXPR_DRIFT_THRESH:
            add_fake("expression_drift",
                     "Facial expression coefficients show high temporal drift "
                     "(variance %.4f)." % ev, ev)

        return {"supports_fake": supports_fake, "supports_real": supports_real}


# ===========================================================================
# Part 2 — Temporal signal chart (matplotlib)
# ===========================================================================

def _render_signal_chart(signals: dict, output_path: str) -> None:
    body_motion   = signals.get("_body_motion_per_frame",   np.array([0.0]))
    orient_change = signals.get("_orient_change_per_frame", np.array([0.0]))
    n      = max(len(body_motion), len(orient_change))
    frames = np.arange(n)

    bg_dark  = "#111111"
    bg_panel = "#1c1c1c"
    a1, a2   = "#e05252", "#52a0e0"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), facecolor=bg_dark)
    fig.subplots_adjust(hspace=0.45, left=0.07, right=0.97, top=0.88, bottom=0.08)

    def _style(ax):
        ax.set_facecolor(bg_panel)
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#3a3a3a")
        ax.xaxis.label.set_color("#cccccc")
        ax.yaxis.label.set_color("#cccccc")
        ax.title.set_color("#ffffff")
        ax.grid(True, color="#2e2e2e", linewidth=0.6, alpha=0.8)

    ax1.fill_between(frames, body_motion,   alpha=0.20, color=a1)
    ax1.plot(frames,          body_motion,   color=a1, linewidth=1.6)
    ax1.set_xlabel("Frame index", fontsize=9)
    ax1.set_ylabel("|Δpose| per frame", fontsize=9)
    ax1.set_title("Body-Pose Motion Magnitude", fontsize=10, pad=6)
    _style(ax1)

    ax2.fill_between(frames, orient_change, alpha=0.20, color=a2)
    ax2.plot(frames,          orient_change, color=a2, linewidth=1.6)
    ax2.set_xlabel("Frame index", fontsize=9)
    ax2.set_ylabel("|Δorient| per frame", fontsize=9)
    ax2.set_title("Body-Orientation Change Magnitude", fontsize=10, pad=6)
    _style(ax2)

    fig.suptitle("SMPL-X Temporal Motion Signals",
                 color="#ffffff", fontsize=12, fontweight="bold", y=0.96)
    plt.savefig(output_path, dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[run_smplx_explain] Signal chart saved ->", output_path)


# ===========================================================================
# Part 3 & 4 — Attention viz + Feature ablation (torch-based)
# ===========================================================================

def _load_model(model_path: str):
    """
    Load DeepfakeDetectorTransformer from a checkpoint that stores
    model_config and norm_stats alongside the weights.
    Returns (model, norm_mean, norm_std, add_derivatives, use_motion_features, device).
    """
    import torch
    from deepfake_detector import DeepfakeDetectorTransformer

    checkpoint = torch.load(model_path, map_location="cpu")
    cfg        = checkpoint["model_config"]
    ns         = checkpoint["norm_stats"]
    norm_mean  = np.array(ns["mean"])
    norm_std   = np.array(ns["std"])
    add_deriv  = checkpoint.get("add_derivatives",    False)
    use_motion = checkpoint.get("use_motion_features", True)

    model = DeepfakeDetectorTransformer(
        input_dim  = cfg["input_dim"],
        d_model    = cfg["hidden_dim"],
        num_layers = cfg["num_layers"],
        dropout    = cfg["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device).eval()
    print("[run_smplx_explain] Model loaded on", device)
    return model, norm_mean, norm_std, add_deriv, use_motion, device


def _run_attention(npz_path: str, model, norm_mean, norm_std,
                   add_deriv, use_motion, device, output_dir: Path) -> Optional[str]:
    """Run TransformerAttentionVisualizer and save summary PNG. Returns filename or None."""
    try:
        from explainability_toolkit import TransformerAttentionVisualizer
        viz = TransformerAttentionVisualizer(
            model=model, device=device,
            norm_mean=norm_mean, norm_std=norm_std,
            add_derivatives=add_deriv, use_motion_features=use_motion,
        )
        result   = viz.extract_attention(npz_path)
        out_path = str(output_dir / "attention_summary.png")
        viz.visualize_summary(result, out_path)
        print("[run_smplx_explain] Attention visualization saved ->", out_path)
        return "attention_summary.png"
    except Exception as exc:
        print("[run_smplx_explain] Attention visualization failed:", exc)
        return None


def _run_ablation(npz_path: str, model, norm_mean, norm_std,
                  add_deriv, use_motion, device, output_dir: Path,
                  top_k: int = 20) -> Optional[str]:
    """Run SingleVideoExplainer feature ablation and save bar chart. Returns filename or None."""
    try:
        from explainability_toolkit import SingleVideoExplainer
        explainer = SingleVideoExplainer(
            model=model, device=device,
            norm_mean=norm_mean, norm_std=norm_std,
            add_derivatives=add_deriv, use_motion_features=use_motion,
        )
        result   = explainer.ablate_features(npz_path, top_k=top_k)
        out_path = str(output_dir / "feature_ablation.png")
        explainer.visualize_ablation(result, out_path)
        print("[run_smplx_explain] Feature ablation chart saved ->", out_path)
        return "feature_ablation.png"
    except Exception as exc:
        print("[run_smplx_explain] Feature ablation failed:", exc)
        return None


# ===========================================================================
# JSON helper
# ===========================================================================

def _json_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError("Not JSON serializable: %s" % type(obj))


# ===========================================================================
# Entry point
# ===========================================================================

def _fail(message: str, output_json: Optional[str]) -> None:
    payload = json.dumps({"error": message})
    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        print(payload, file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "SMPL-X on-demand explainability: evidence analysis, "
            "signal chart, attention visualization, and feature ablation."
        )
    )
    parser.add_argument("--npz",         required=True,
                        help="Path to all_frame_params.npz")
    parser.add_argument("--output-dir",  required=True,
                        help="Directory to write output images")
    parser.add_argument("--output-json", default=None,
                        help="Path to write result JSON (stdout if omitted)")
    parser.add_argument("--model-path",  default=str(_DEFAULT_MODEL),
                        help="Path to best_model.pth (default: detector_output/best_model.pth)")
    parser.add_argument("--top-k",       type=int, default=20,
                        help="Top-k features to show in ablation chart")
    args = parser.parse_args()

    npz_path   = Path(args.npz)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not npz_path.exists():
        _fail("NPZ file not found: %s" % npz_path, args.output_json)

    # ── 1. Evidence analysis ──────────────────────────────────────────────
    print("[run_smplx_explain] Running VideoEvidenceAnalyzer…")
    try:
        analyzer = VideoEvidenceAnalyzer()
        ev_result = analyzer.analyze(str(npz_path))
    except Exception as exc:
        _fail("Evidence analysis failed: %s" % exc, args.output_json)

    # ── 2. Signal chart ───────────────────────────────────────────────────
    chart_filename = None
    try:
        _render_signal_chart(ev_result["signals"], str(output_dir / "smplx_signals.png"))
        chart_filename = "smplx_signals.png"
    except Exception as exc:
        print("[run_smplx_explain] Signal chart failed:", exc, file=sys.stderr)

    # ── 3 & 4. Attention viz + Feature ablation ────────────────────────
    attention_filename = None
    ablation_filename  = None
    model_path = Path(args.model_path)

    if model_path.exists():
        print("[run_smplx_explain] Loading SMPL-X detector model…")
        try:
            model, norm_mean, norm_std, add_deriv, use_motion, device = _load_model(str(model_path))

            print("[run_smplx_explain] Running attention visualization…")
            attention_filename = _run_attention(
                str(npz_path), model, norm_mean, norm_std,
                add_deriv, use_motion, device, output_dir,
            )

            print("[run_smplx_explain] Running feature ablation (top-%d)…" % args.top_k)
            ablation_filename = _run_ablation(
                str(npz_path), model, norm_mean, norm_std,
                add_deriv, use_motion, device, output_dir, top_k=args.top_k,
            )
        except Exception as exc:
            print("[run_smplx_explain] Model-based analyses failed:", exc, file=sys.stderr)
    else:
        print("[run_smplx_explain] Model not found at %s — skipping attention & ablation." % model_path,
              file=sys.stderr)

    # ── Assemble output ───────────────────────────────────────────────────
    public_signals = {
        k: v for k, v in ev_result["signals"].items()
        if not k.startswith("_")
    }

    output = {
        "modality":            "smplx",
        "video_path":          ev_result["video_path"],
        "signals":             public_signals,
        "quality_warnings":    ev_result["quality_warnings"],
        "evidence":            ev_result["evidence"],
        "is_reliable":         ev_result["is_reliable"],
        "chart_filename":      chart_filename,
        "attention_filename":  attention_filename,
        "ablation_filename":   ablation_filename,
    }

    json_str = json.dumps(output, indent=2, default=_json_serializable)
    print("[run_smplx_explain] Done.")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as fh:
            fh.write(json_str)
    else:
        print(json_str)


if __name__ == "__main__":
    main()
