#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared feature extraction utilities for deepfake detection.

Both deepfake_detector.py (training) and deepfake_predictor.py (inference)
import from here so that the feature schema stays in one place.

Confirmed shapes (audited across all 717 videos, 358 real / 359 fake):
  All parameters are stored as rotation matrices, not axis-angle vectors.

  body_pose           (189,)  21 joints × 9  (3×3 rotation matrix per joint)
  global_orient       (9,)    1  joint  × 9
  betas               (10,)   10 shape coefficients
  left_hand_pose      (135,)  15 joints × 9
  right_hand_pose     (135,)  15 joints × 9
  jaw_pose            (9,)    1  joint  × 9
  expression          (10,)   10 expression coefficients

  Total: FEATURE_DIM = 497

  camera_scale and camera_translation are intentionally excluded: they encode
  framing / subject distance rather than body motion and can introduce
  dataset-source bias unrelated to motion dynamics.

Motion feature mode (--motion-features / use_motion_features=True):
  Instead of raw absolute values, pose params are replaced with their
  first- and second-order temporal differences (velocity, acceleration).
  global_orient is first normalised relative to the first frame of the
  sequence so that absolute camera orientation does not leak in.
  betas (body shape) are kept as absolute values because they do not
  vary over time and their derivatives would be identically zero.

  Layout of the (T, FEATURE_DIM_MOTION) output:
    [:, :POSE_DIM]            pose velocity   (Δ pose)
    [:, POSE_DIM:2*POSE_DIM]  pose acceleration (Δ² pose)
    [:, 2*POSE_DIM:]          absolute betas
  FEATURE_DIM_MOTION = POSE_DIM * 2 + SHAPE_DIM = 487 * 2 + 10 = 984
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Schema: ordered list of (parameter_key, expected_flat_length).
# camera_scale and camera_translation are excluded — they reflect camera/
# framing conditions, not motion, and would introduce dataset-source bias.
# ---------------------------------------------------------------------------
FEATURE_SCHEMA: List[Tuple[str, int]] = [
    ("body_pose",          189),
    ("global_orient",      9),
    ("betas",              10),
    ("left_hand_pose",     135),
    ("right_hand_pose",    135),
    ("jaw_pose",           9),
    ("expression",         10),
]

FEATURE_DIM: int = sum(size for _, size in FEATURE_SCHEMA)  # 497

# When temporal derivatives are enabled (--add-derivatives), velocity and
# acceleration are appended alongside originals, tripling the feature dim.
FEATURE_DIM_WITH_DERIVATIVES: int = FEATURE_DIM * 3  # 1491

# Map key -> (offset, size) for fast lookup
_SLOT_MAP: Dict[str, Tuple[int, int]] = {}
_offset = 0
for _key, _size in FEATURE_SCHEMA:
    _SLOT_MAP[_key] = (_offset, _size)
    _offset += _size

# ---------------------------------------------------------------------------
# Motion feature mode: split schema into pose (differentiated) vs shape
# (kept absolute).  Pose params already live in body/parent-relative space
# (body_pose is per-joint-parent-relative; global_orient is normalised to
# frame-0 before differentiation).  betas do not change frame-to-frame.
# ---------------------------------------------------------------------------
_POSE_KEYS = frozenset({"body_pose", "global_orient", "left_hand_pose",
                         "right_hand_pose", "jaw_pose", "expression"})
_SHAPE_KEYS = frozenset({"betas"})

_pose_idx_list: List[int] = []
_shape_idx_list: List[int] = []
for _key, (_off, _sz) in _SLOT_MAP.items():
    target = _pose_idx_list if _key in _POSE_KEYS else _shape_idx_list
    target.extend(range(_off, _off + _sz))

_POSE_INDICES  = np.array(_pose_idx_list,  dtype=np.intp)   # 487 indices
_SHAPE_INDICES = np.array(_shape_idx_list, dtype=np.intp)   # 10  indices

POSE_DIM:  int = len(_POSE_INDICES)                          # 487
SHAPE_DIM: int = len(_SHAPE_INDICES)                         # 10
FEATURE_DIM_MOTION: int = POSE_DIM * 2 + SHAPE_DIM          # 984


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


def build_motion_sequence(seq: np.ndarray) -> np.ndarray:
    """
    Convert a (T, FEATURE_DIM) array of *normalised* absolute features into
    a (T, FEATURE_DIM_MOTION) motion-only feature array.

    Three operations are applied in order:

    1. **Camera/body normalisation** — global_orient (the root joint rotation
       in camera space) is expressed relative to the first frame:
           R_rel[t] = R_0^T  @  R_t
       so that frame 0 always maps to the identity rotation and subsequent
       frames capture rotation *away from the starting pose*, independent of
       absolute camera orientation.

    2. **Temporal differentiation** — first-order (velocity) and second-order
       (acceleration) finite differences are computed for all pose parameters
       (body_pose, global_orient, left_hand_pose, right_hand_pose, jaw_pose,
       expression).  Boundary: velocity[0] = 0, acceleration[0] = 0.

    3. **Shape passthrough** — betas are concatenated as absolute values
       because they do not vary over time; their derivatives would be zero.

    Output layout per frame (FEATURE_DIM_MOTION = 984):
        [0 : POSE_DIM]            pose velocity   (487 dims)
        [POSE_DIM : 2*POSE_DIM]   pose acceleration (487 dims)
        [2*POSE_DIM : ]           absolute betas  (10 dims)

    Args:
        seq: float32 array of shape (T, FEATURE_DIM), T ≥ 1.  Must be the
             *unpadded* real-frame sequence (padding must not have been applied
             yet, otherwise the normalisation anchor and derivative boundary
             conditions will be contaminated by zeros).

    Returns:
        float32 array of shape (T, FEATURE_DIM_MOTION).
    """
    T = len(seq)
    seq = seq.copy()   # avoid mutating the caller's cache

    # --- Step 1: normalise global_orient relative to frame 0 ---------------
    go_off, go_sz = _SLOT_MAP["global_orient"]   # offset=189, size=9
    R_0 = seq[0, go_off:go_off + go_sz].reshape(3, 3)
    R_0_T = R_0.T   # rotation-matrix inverse = transpose
    for t in range(T):
        R_t   = seq[t, go_off:go_off + go_sz].reshape(3, 3)
        R_rel = R_0_T @ R_t
        seq[t, go_off:go_off + go_sz] = R_rel.flatten()
    # frame 0 now has identity (all-zeros except diagonal 1s) in global_orient

    # --- Step 2: velocity and acceleration of pose sub-vector ---------------
    pose_seq = seq[:, _POSE_INDICES]          # (T, POSE_DIM)
    velocity     = np.zeros_like(pose_seq)
    acceleration = np.zeros_like(pose_seq)
    if T > 1:
        velocity[1:]     = np.diff(pose_seq,  axis=0)
        acceleration[1:] = np.diff(velocity,  axis=0)

    # --- Step 3: shape passthrough ------------------------------------------
    shape_seq = seq[:, _SHAPE_INDICES]        # (T, SHAPE_DIM)

    return np.concatenate([velocity, acceleration, shape_seq], axis=1).astype(np.float32)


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
