#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared feature extraction utilities for deepfake detection.

Both deepfake_detector.py (training) and deepfake_predictor.py (inference)
import from here so that the feature schema stays in one place.

Confirmed shapes (audited across all 717 videos, 358 real / 359 fake):
  All parameters are stored as rotation matrices, not axis-angle vectors.

  camera_scale        (1,)    weak-perspective scale scalar
  camera_translation  (2,)    weak-perspective 2D translation
  body_pose           (189,)  21 joints × 9  (3×3 rotation matrix per joint)
  global_orient       (9,)    1  joint  × 9
  betas               (10,)   10 shape coefficients
  left_hand_pose      (135,)  15 joints × 9
  right_hand_pose     (135,)  15 joints × 9
  jaw_pose            (9,)    1  joint  × 9
  expression          (10,)   10 expression coefficients

  Total: FEATURE_DIM = 500
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Schema: ordered list of (parameter_key, expected_flat_length).
# Order defines the position of each slot in the feature vector.
# ---------------------------------------------------------------------------
FEATURE_SCHEMA: List[Tuple[str, int]] = [
    ("camera_scale",       1),
    ("camera_translation", 2),
    ("body_pose",          189),
    ("global_orient",      9),
    ("betas",              10),
    ("left_hand_pose",     135),
    ("right_hand_pose",    135),
    ("jaw_pose",           9),
    ("expression",         10),
]

FEATURE_DIM: int = sum(size for _, size in FEATURE_SCHEMA)  # 500

# When temporal derivatives are enabled, velocity and acceleration are appended
# to each frame, tripling the feature dimension.
FEATURE_DIM_WITH_DERIVATIVES: int = FEATURE_DIM * 3  # 1500

# Map key -> (offset, size) for fast lookup
_SLOT_MAP: Dict[str, Tuple[int, int]] = {}
_offset = 0
for _key, _size in FEATURE_SCHEMA:
    _SLOT_MAP[_key] = (_offset, _size)
    _offset += _size


def extract_features(frame_param: dict) -> np.ndarray:
    """
    Build a fixed-length (FEATURE_DIM) feature vector from one frame's
    SMPL-X parameter dict.

    Slot layout is defined by FEATURE_SCHEMA.  Missing keys contribute
    zeros in their allocated slot so the position of every other parameter
    is never affected by absent data.  If a stored value is shorter than
    the expected slot size (should not happen with the current dataset but
    is handled defensively), only the available values are written and the
    remainder of the slot stays zero.

    Args:
        frame_param: Dict mapping SMPL-X parameter names to scalars or arrays.

    Returns:
        float32 numpy array of shape (FEATURE_DIM,).
    """
    out = np.zeros(FEATURE_DIM, dtype=np.float32)

    for key, (offset, size) in _SLOT_MAP.items():
        if key not in frame_param:
            continue
        v = np.array(frame_param[key], dtype=np.float32).flatten()
        n = min(len(v), size)
        out[offset : offset + n] = v[:n]

    return out


def compute_sequence_derivatives(seq: np.ndarray) -> np.ndarray:
    """
    Append per-frame velocity (first-order) and acceleration (second-order)
    finite differences along the feature axis.

    Operates on the *unpadded* real-frame sequence so that no artificial
    derivative spike is created at the real-frame / zero-pad boundary.

    Boundary handling (zero-order hold at start):
        velocity[0]     = 0   (no preceding frame)
        acceleration[0] = 0   (no preceding velocity)
        acceleration[1] = velocity[1] − velocity[0] = velocity[1]

    Args:
        seq: float32 array of shape (T, D), T ≥ 1, containing normalized
             features for T real frames.

    Returns:
        float32 array of shape (T, 3 × D):
            columns 0 : D      → original features
            columns D : 2D     → velocity  (Δx)
            columns 2D : 3D    → acceleration (Δ²x)
    """
    T, D = seq.shape
    velocity     = np.zeros((T, D), dtype=np.float32)
    acceleration = np.zeros((T, D), dtype=np.float32)
    if T > 1:
        velocity[1:]     = np.diff(seq,      axis=0)  # v[t] = x[t] − x[t−1]
        acceleration[1:] = np.diff(velocity, axis=0)  # a[t] = v[t] − v[t−1]
    return np.concatenate([seq, velocity, acceleration], axis=1)


def compute_normalization_stats(
    param_files: List[str],
    max_frames: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-feature mean and std over a list of training .npz files.

    Call this ONLY on the training split to avoid data leakage into
    validation/test sets.

    Uses Welford's online algorithm so no large intermediate array is
    held in memory — safe even for hundreds of videos × 100 frames.

    Args:
        param_files: Paths to all_frame_params.npz files in the training set.
        max_frames:  If set, only the first max_frames of each video are used
                     (should match the max_frames argument used during training).

    Returns:
        mean: float32 array of shape (FEATURE_DIM,)
        std:  float32 array of shape (FEATURE_DIM,), clipped to min 1e-6
              so division is always safe even for near-constant features.
    """
    from tqdm import tqdm

    n = 0
    mean = np.zeros(FEATURE_DIM, dtype=np.float64)
    M2   = np.zeros(FEATURE_DIM, dtype=np.float64)

    for path in tqdm(param_files, desc="Computing normalization stats"):
        data   = np.load(path, allow_pickle=True)
        params = data["params"]
        frames = params if max_frames is None else params[:max_frames]
        for frame in frames:
            frame_dict = frame if isinstance(frame, dict) else frame.item()
            vec = extract_features(frame_dict).astype(np.float64)
            n     += 1
            delta  = vec - mean
            mean  += delta / n
            delta2 = vec - mean
            M2    += delta * delta2

    if n < 2:
        raise RuntimeError(
            f"Need at least 2 frames to compute normalization stats, got {n}."
        )

    std  = np.sqrt(M2 / (n - 1)).astype(np.float32)
    mean = mean.astype(np.float32)
    std  = np.clip(std, 1e-6, None)

    return mean, std


def validate_frame_param(frame_param: dict) -> List[str]:
    """
    Check a frame parameter dict against the expected schema.

    Returns a list of warning strings (empty if everything looks correct).
    Useful for debugging data quality before training.
    """
    warnings = []
    for key, (_, expected_size) in _SLOT_MAP.items():
        if key not in frame_param:
            warnings.append(f"Missing key '{key}' (slot size {expected_size})")
            continue
        actual = np.array(frame_param[key]).flatten().shape[0]
        if actual != expected_size:
            warnings.append(
                f"Key '{key}': expected flat size {expected_size}, got {actual}"
            )
    return warnings
