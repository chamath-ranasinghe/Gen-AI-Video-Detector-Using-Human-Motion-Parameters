#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Standalone evidence analysis runner.

Runs VideoEvidenceAnalyzer on a single all_frame_params.npz file and
writes the JSON result to stdout (or an optional output file).  This
script intentionally keeps its imports minimal (only numpy + stdlib) so
it can be called from the main Flask venv without requiring PyTorch or
scikit-learn.

Usage
-----
python run_evidence.py --video-params /path/to/all_frame_params.npz
python run_evidence.py --video-params /path/to/all_frame_params.npz --output /path/to/result.json
"""

import argparse
import json
import sys
import numpy as np


# ---------------------------------------------------------------------------
# VideoEvidenceAnalyzer (inline — no torch/sklearn dependencies)
# ---------------------------------------------------------------------------

class VideoEvidenceAnalyzer:
    """Rule-based evidence analysis derived from SMPL-X frame parameters."""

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

    MODEL_CARD: dict = {
        "model_name": "SMPL-X Temporal Deepfake Detector",
        "approach": (
            "Classifies videos as AI-generated or real by analysing the "
            "temporal dynamics of SMPL-X body-model parameters (pose, "
            "shape, expression) extracted frame-by-frame."
        ),
        "known_limitations": [
            "Low-light or heavily blurred video reduces SMPL-X pose "
            "quality and may produce unreliable predictions.",
            "Videos with heavy occlusion (e.g. partially off-frame "
            "subjects, crowds) cause tracking instability that can bias "
            "the model toward 'Real'.",
            "Multiple people in frame: the pipeline processes only the "
            "most prominent detected person; bystanders can disrupt "
            "tracking across frames.",
            "Extreme or non-standard motion (professional sports, dance, "
            "martial arts) may fall outside the training distribution "
            "and reduce confidence.",
            "AI-generated videos that deliberately introduce synthetic "
            "jitter or noise to mimic natural motion may evade detection.",
            "Confidence scores are not calibrated probabilities; treat "
            "borderline results (45-55% range) with extra caution.",
        ],
        "intended_use": (
            "Research and educational tool for studying temporal motion "
            "patterns in deepfake videos. Not validated for legal, "
            "forensic, or high-stakes deployment."
        ),
    }

    _SEVERITY_HIGH = "high"
    _SEVERITY_MEDIUM = "medium"

    def analyze(self, video_params_path: str) -> dict:
        data = np.load(video_params_path, allow_pickle=True)
        params = data['params']
        signals = self._compute_signals(params)
        warnings = self._check_quality(signals)
        evidence = self._build_evidence(signals)
        is_reliable = not any(w['severity'] == self._SEVERITY_HIGH for w in warnings)
        return {
            'video_path': video_params_path,
            'signals': signals,
            'quality_warnings': warnings,
            'evidence': evidence,
            'model_card': self.MODEL_CARD,
            'is_reliable': is_reliable,
        }

    def _compute_signals(self, params) -> dict:
        n = len(params)
        if n == 0:
            return {'n_valid_frames': 0}
        body_poses = np.array([p['body_pose'].flatten()       for p in params])
        betas_all  = np.array([p['betas'].flatten()           for p in params])
        lhand      = np.array([p['left_hand_pose'].flatten()  for p in params])
        rhand      = np.array([p['right_hand_pose'].flatten() for p in params])
        expression = np.array([p['expression'].flatten()      for p in params])
        gorient    = np.array([p['global_orient'].flatten()   for p in params])

        def near_zero_ratio(arr):
            return float(np.mean(np.abs(arr).mean(axis=1) < 1e-4))

        if n > 1:
            body_diffs    = np.diff(body_poses, axis=0)
            gorient_diffs = np.diff(gorient, axis=0)
            body_motion_std  = float(np.std(body_diffs))
            body_motion_mean = float(np.mean(np.abs(body_diffs)))
            orient_std       = float(np.std(gorient_diffs))
            orient_max_jump  = float(np.max(np.abs(gorient_diffs)))
        else:
            body_motion_std = body_motion_mean = orient_std = orient_max_jump = 0.0

        return {
            'n_valid_frames':        n,
            'body_motion_std':       body_motion_std,
            'body_motion_mean_diff': body_motion_mean,
            'shape_variance':        float(np.var(betas_all, axis=0).mean()),
            'lhand_zero_ratio':      near_zero_ratio(lhand),
            'rhand_zero_ratio':      near_zero_ratio(rhand),
            'expr_zero_ratio':       near_zero_ratio(expression),
            'expr_variance':         float(np.var(expression, axis=0).mean()),
            'orient_std':            orient_std,
            'orient_max_jump':       orient_max_jump,
        }

    def _check_quality(self, signals: dict) -> list:
        warnings = []

        def warn(code, message, severity, value=None):
            w = {'code': code, 'message': message, 'severity': severity}
            if value is not None:
                w['value'] = value
            warnings.append(w)

        n = signals.get('n_valid_frames', 0)
        if n < self.MIN_VALID_FRAMES:
            warn('LOW_FRAME_COUNT',
                 'Too few valid body-pose frames detected (%d < %d required). '
                 'The prediction may be unreliable.' % (n, self.MIN_VALID_FRAMES),
                 self._SEVERITY_HIGH, value=n)

        if signals.get('shape_variance', 0) > self.SHAPE_VARIANCE_WARN:
            warn('UNSTABLE_BODY_SHAPE',
                 'Body shape parameters vary significantly across frames '
                 '(variance %.4f).' % signals['shape_variance'],
                 self._SEVERITY_HIGH, value=signals['shape_variance'])

        lh = signals.get('lhand_zero_ratio', 0)
        rh = signals.get('rhand_zero_ratio', 0)
        if lh > self.HAND_ZERO_RATIO_WARN or rh > self.HAND_ZERO_RATIO_WARN:
            worst = max(lh, rh)
            warn('MISSING_HAND_DATA',
                 'Hand pose parameters are absent or zeroed in %.0f%% of frames.' % (worst * 100),
                 self._SEVERITY_MEDIUM, value=worst)

        if signals.get('expr_zero_ratio', 0) > self.FACE_ZERO_RATIO_WARN:
            warn('MISSING_FACE_DATA',
                 'Facial expression parameters are absent or zeroed in '
                 '%.0f%% of frames.' % (signals['expr_zero_ratio'] * 100),
                 self._SEVERITY_MEDIUM, value=signals['expr_zero_ratio'])

        if signals.get('orient_std', 0) > self.ORIENT_VARIANCE_WARN:
            warn('HIGH_ORIENTATION_VARIANCE',
                 'Body orientation changes are unusually large (std %.3f).' % signals['orient_std'],
                 self._SEVERITY_MEDIUM, value=signals['orient_std'])

        return warnings

    def _build_evidence(self, signals: dict) -> dict:
        supports_fake = []
        supports_real = []

        def add_fake(signal, description, value):
            supports_fake.append({'signal': signal, 'description': description, 'value': value})

        def add_real(signal, description, value):
            supports_real.append({'signal': signal, 'description': description, 'value': value})

        bms = signals.get('body_motion_std')
        if bms is not None:
            if bms < self.SMOOTH_BODY_MOTION_THRESH:
                add_fake('motion_smoothness',
                         'Unusually smooth body-pose transitions (std %.4f). '
                         'AI-generated motion is often over-smoothed.' % bms, bms)
            elif bms > self.NATURAL_BODY_MOTION_THRESH:
                add_real('motion_dynamics',
                         'Body-pose temporal variation (std %.4f) is consistent '
                         'with natural human movement.' % bms, bms)

        os_ = signals.get('orient_std')
        if os_ is not None:
            if os_ < self.SMOOTH_ORIENT_THRESH:
                add_fake('orientation_stability',
                         'Body/head orientation is suspiciously static (std %.4f). '
                         'Real recordings typically show natural drift.' % os_, os_)
            elif os_ > self.NATURAL_ORIENT_THRESH:
                add_real('orientation_dynamics',
                         'Body orientation shows natural variation (std %.4f).' % os_, os_)

        sv = signals.get('shape_variance')
        if sv is not None and sv < self.STABLE_SHAPE_THRESH:
            add_real('shape_consistency',
                     'Body shape parameters are highly consistent (variance %.5f), '
                     'indicating stable single-subject tracking.' % sv, sv)

        ev = signals.get('expr_variance')
        if ev is not None and ev > self.HIGH_EXPR_DRIFT_THRESH:
            add_fake('expression_drift',
                     'Facial expression coefficients show high temporal drift '
                     '(variance %.4f), which can indicate unstable synthetic face generation.' % ev, ev)

        return {'supports_fake': supports_fake, 'supports_real': supports_real}


# ---------------------------------------------------------------------------
# JSON serialiser helper
# ---------------------------------------------------------------------------

def _json_serializable(obj):
    if isinstance(obj, (float,)):
        return float(obj)
    if isinstance(obj, (int,)):
        return int(obj)
    # numpy scalar types
    try:
        import numpy as _np
        if isinstance(obj, _np.integer):
            return int(obj)
        if isinstance(obj, _np.floating):
            return float(obj)
        if isinstance(obj, _np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    raise TypeError('Object of type %s is not JSON serializable' % type(obj))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Run VideoEvidenceAnalyzer on all_frame_params.npz and output JSON'
    )
    parser.add_argument('--video-params', required=True,
                        help='Path to all_frame_params.npz')
    parser.add_argument('--output', default=None,
                        help='Optional path to write JSON output (default: stdout)')
    args = parser.parse_args()

    try:
        analyzer = VideoEvidenceAnalyzer()
        result = analyzer.analyze(args.video_params)

        # Serialise — strip model_card to reduce payload size
        output = {
            'video_path':       result['video_path'],
            'signals':          result['signals'],
            'quality_warnings': result['quality_warnings'],
            'evidence':         result['evidence'],
            'is_reliable':      result['is_reliable'],
        }

        json_str = json.dumps(output, indent=2, default=_json_serializable)

        if args.output:
            with open(args.output, 'w', encoding='utf-8') as fh:
                fh.write(json_str)
        else:
            print(json_str)

    except Exception as exc:
        error_payload = json.dumps({'error': str(exc)})
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as fh:
                fh.write(error_payload)
        else:
            print(error_payload, file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
