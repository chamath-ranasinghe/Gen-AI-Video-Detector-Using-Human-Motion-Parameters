#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Deepfake Video Predictor
Uses trained model to predict if videos are real or AI-generated
Supports both pre-extracted parameters and direct video input
"""

import os
import os.path as osp
import sys
import numpy as np
import argparse
from typing import Optional, Dict, List
import json
import cv2
from tqdm import tqdm
import shutil
import tempfile
import functools

import torch
import torch.nn as nn
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from torchvision.transforms import Compose, ToTensor
import torch.nn.functional as F
import torch.utils.data as dutils
from loguru import logger

# Import from the training script
from deepfake_detector import DeepfakeDetectorLSTM, DeepfakeDetectorTransformer
from feature_utils import (
    extract_features, FEATURE_DIM, FEATURE_DIM_MOTION,
    compute_sequence_derivatives, build_motion_sequence,
)

# Visualization imports
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Import SMPL-X processing components
try:
    from expose.data.datasets import ImageFolderWithBoxes
    from expose.data.transforms import build_transforms
    from expose.models.smplx_net import SMPLXNet
    from expose.config import cfg
    from expose.config.cmd_parser import set_face_contour
    from expose.utils.checkpointer import Checkpointer
    from expose.data.build import collate_batch
    from expose.data.targets.image_list import to_image_list
    from threadpoolctl import threadpool_limits
    SMPLX_AVAILABLE = True
except ImportError:
    SMPLX_AVAILABLE = False
    logger.warning("SMPL-X modules not available. Direct video processing will be disabled.")


class VideoPredictor:
    """Predicts if a video is real or AI-generated"""
    
    def __init__(self, model_path: str, model_type: str = 'lstm',
                 expose_config: Optional[str] = None,
                 device: Optional[torch.device] = None):
        """
        Args:
            model_path: Path to trained model checkpoint (.pth file)
            model_type: 'lstm' or 'transformer'
            expose_config: Path to ExPose config (required for direct video processing)
            device: Computing device
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type
        self.expose_config = expose_config
        self.smplx_model = None
        
        # Load checkpoint
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model configuration from checkpoint if available
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
            input_dim = config['input_dim']
            hidden_dim = config.get('hidden_dim', 256)
            num_layers = config.get('num_layers', 2)
            dropout = config.get('dropout', 0.3)
        else:
            print("Warning: Model config not found in checkpoint, using defaults")
            input_dim = FEATURE_DIM
            hidden_dim = 256
            num_layers = 2
            dropout = 0.3
        
        # Initialize model
        if model_type == 'lstm':
            self.model = DeepfakeDetectorLSTM(input_dim, hidden_dim, num_layers, dropout)
        else:
            self.model = DeepfakeDetectorTransformer(input_dim, hidden_dim, 
                                                     num_layers=num_layers, dropout=dropout)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        self.input_dim = input_dim

        # Load normalization statistics saved during training
        if 'norm_stats' in checkpoint:
            self.norm_mean = np.array(checkpoint['norm_stats']['mean'], dtype=np.float32)
            self.norm_std  = np.array(checkpoint['norm_stats']['std'],  dtype=np.float32)
            print("Normalization stats loaded from checkpoint")
        else:
            print("Warning: no normalization stats in checkpoint — "
                  "inference will use raw (unnormalized) features")
            self.norm_mean = None
            self.norm_std  = None

        # Whether this checkpoint was trained with temporal derivative features.
        # Defaults to False for backward compatibility with older checkpoints.
        self.add_derivatives: bool = bool(checkpoint.get('add_derivatives', False))
        if self.add_derivatives:
            print("Temporal derivatives enabled (velocity + acceleration appended)")

        # Motion feature mode: global_orient normalised to frame 0, pose params
        # replaced with velocity + acceleration, betas kept absolute.
        self.use_motion_features: bool = bool(checkpoint.get('use_motion_features', False))
        if self.use_motion_features:
            print("Motion feature mode enabled "
                  "(pose velocity + acceleration + absolute betas, "
                  f"input_dim={FEATURE_DIM_MOTION})")

        print(f"Model loaded successfully on {self.device}")
        print(f"Input dimension: {input_dim}")
    
    def _initialize_smplx_model(self):
        """Initialize SMPL-X model for video processing (lazy loading)"""
        if self.smplx_model is not None:
            return
        
        if not SMPLX_AVAILABLE:
            raise ImportError("SMPL-X modules not available. Please install ExPose.")
        
        if self.expose_config is None:
            raise ValueError("ExPose config path required for direct video processing")
        
        logger.info("Loading SMPL-X model for video processing...")
        cfg.merge_from_file(self.expose_config)
        cfg.datasets.body.batch_size = 8
        cfg.is_training = False
        
        use_face_contour = cfg.datasets.use_face_contour
        set_face_contour(cfg, use_face_contour=use_face_contour)
        
        self.smplx_model = SMPLXNet(cfg)
        self.smplx_model = self.smplx_model.to(device=self.device)
        
        output_folder_cfg = cfg.output_folder
        checkpoint_folder = osp.join(output_folder_cfg, cfg.checkpoint_folder)
        checkpointer = Checkpointer(self.smplx_model, save_dir=checkpoint_folder, 
                                   pretrained=cfg.pretrained)
        checkpointer.load_checkpoint()
        self.smplx_model.eval()
        
        self.smplx_cfg = cfg
        logger.info("SMPL-X model loaded successfully")
    
    def extract_features_from_frame_params(self, frame_param: dict) -> np.ndarray:
        """Extract features from a single frame's parameters"""
        return extract_features(frame_param)

    def _normalize(self, frame_features: np.ndarray) -> np.ndarray:
        """Apply training-set z-score normalization if stats are available."""
        if self.norm_mean is not None:
            return (frame_features - self.norm_mean) / self.norm_std
        return frame_features

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """IoU between two [x1, y1, x2, y2] bounding boxes."""
        xi1 = max(box_a[0], box_b[0])
        yi1 = max(box_a[1], box_b[1])
        xi2 = min(box_a[2], box_b[2])
        yi2 = min(box_a[3], box_b[3])
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        inter = (xi2 - xi1) * (yi2 - yi1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return float(inter / union) if union > 0 else 0.0

    @staticmethod
    def _filter_params_by_scale(all_params: List[dict]) -> List[dict]:
        """
        Drop frames whose weak-perspective camera_scale is an outlier relative
        to the rest of the sequence, using the Tukey IQR fence (1.5 × IQR).

        A degenerate ExPose fit — caused by a non-human crop or severe occlusion
        — typically produces a camera scale far outside the range of the genuine
        fits in the same video.  Fewer than 5 frames is not enough for reliable
        statistics, so those sequences are returned unchanged.
        """
        if len(all_params) < 5:
            return all_params

        scales = np.array(
            [np.array(p['camera_scale']).flatten()[0] for p in all_params],
            dtype=np.float32,
        )
        q1, q3 = np.percentile(scales, [25, 75])
        iqr = q3 - q1
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr

        filtered = [p for p, s in zip(all_params, scales) if lo <= s <= hi]
        n_removed = len(all_params) - len(filtered)
        if n_removed > 0:
            logger.info(
                f"Scale filter: removed {n_removed}/{len(all_params)} frames "
                f"with camera_scale outside [{lo:.3f}, {hi:.3f}]"
            )
        return filtered

    def _extract_frames(self, video_path: str, output_folder: str, 
                       frame_rate: int = 5) -> List[str]:
        """Extract frames from video"""
        os.makedirs(output_folder, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        
        frame_paths = []
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_rate == 0:
                frame_filename = f"frame_{frame_count:06d}.jpg"
                frame_path = osp.join(output_folder, frame_filename)
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        logger.info(f"Extracted {extracted_count} frames from {frame_count} total frames")
        return frame_paths
    
    def _detect_bodies(self, frame_paths: List[str], batch_size: int = 4,
                       min_score: float = 0.5, iou_threshold: float = 0.3,
                       min_keypoint_score: float = 0.3) -> tuple:
        """
        Detect human bodies with IoU-based person tracking and keypoint quality
        filtering.

        Three-layer acceptance gate per frame:
          1. Detection confidence  — score must be ≥ min_score.
          2. Temporal consistency  — after the first accepted frame, the chosen
             detection must overlap the previous track box by IoU ≥ iou_threshold.
             Frames with no consistent detection are skipped (gap).
          3. Keypoint quality      — mean R-CNN keypoint visibility across all 17
             COCO body keypoints must be ≥ min_keypoint_score.  Low scores are
             typical of false-positive detections on non-human objects.

        Args:
            frame_paths:        Ordered list of frame image paths.
            batch_size:         R-CNN inference batch size.
            min_score:          Minimum detection confidence to consider a box.
            iou_threshold:      Minimum IoU with previous track box (gates 2).
            min_keypoint_score: Minimum mean keypoint visibility (gate 3).

        Returns:
            (img_paths, bboxes): Accepted frame paths and corresponding boxes.
        """
        rcnn_model = keypointrcnn_resnet50_fpn(pretrained=True)
        rcnn_model.eval()
        rcnn_model = rcnn_model.to(device=self.device)

        transform = Compose([ToTensor()])

        img_paths: List[str] = []
        bboxes: List[np.ndarray] = []
        track_box: Optional[np.ndarray] = None   # last accepted box for IoU tracking

        for i in tqdm(range(0, len(frame_paths), batch_size), desc="Detecting bodies"):
            batch_paths = frame_paths[i:i + batch_size]
            batch_imgs = []

            for path in batch_paths:
                img = cv2.imread(path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                batch_imgs.append(transform(img).to(device=self.device))

            with torch.no_grad():
                outputs = rcnn_model(batch_imgs)

            for idx, output in enumerate(outputs):
                boxes     = output['boxes']
                scores    = output['scores']
                keypoints = output['keypoints']   # (N, 17, 3): x, y, visibility

                if len(boxes) == 0:
                    continue

                # Gate 1: confidence threshold
                valid = scores >= min_score
                if not valid.any():
                    continue

                valid_boxes = boxes[valid].detach().cpu().numpy()       # (M, 4)
                valid_scores = scores[valid].detach().cpu().numpy()     # (M,)
                valid_kps   = keypoints[valid].detach().cpu().numpy()   # (M, 17, 3)

                # Gate 2: IoU tracking — pick highest-score on first frame,
                # then the best-overlapping detection on subsequent frames.
                if track_box is None:
                    chosen = int(np.argmax(valid_scores))
                else:
                    ious   = np.array([self._iou(track_box, b) for b in valid_boxes])
                    chosen = int(np.argmax(ious))
                    if ious[chosen] < iou_threshold:
                        continue   # no detection consistent with tracked person

                # Gate 3: keypoint quality — mean visibility across 17 keypoints
                mean_kp = float(valid_kps[chosen, :, 2].mean())
                if mean_kp < min_keypoint_score:
                    continue   # poor keypoint confidence → likely a false positive

                track_box = valid_boxes[chosen]
                img_paths.append(batch_paths[idx])
                bboxes.append(track_box)

        logger.info(
            f"Tracking: accepted {len(img_paths)}/{len(frame_paths)} frames "
            f"(score≥{min_score}, IoU≥{iou_threshold}, mean-kp≥{min_keypoint_score})"
        )
        return img_paths, bboxes
    
    def _extract_smplx_params(self, img_paths: List[str], bboxes: List[np.ndarray]) -> List[dict]:
        """Extract SMPL-X parameters from detected bodies"""
        dataset_cfg = self.smplx_cfg.get('datasets', {})
        body_dsets_cfg = dataset_cfg.get('body', {})
        body_transfs_cfg = body_dsets_cfg.get('transforms', {})
        transforms = build_transforms(body_transfs_cfg, is_train=False)
        batch_size = body_dsets_cfg.get('batch_size', 8)
        
        expose_dset = ImageFolderWithBoxes(img_paths, bboxes, 
                                          scale_factor=1.2, transforms=transforms)
        
        expose_collate = functools.partial(collate_batch, use_shared_memory=False,
                                          return_full_imgs=True)
        
        expose_dloader = dutils.DataLoader(expose_dset, batch_size=batch_size,
                                          num_workers=0, collate_fn=expose_collate,
                                          drop_last=False, pin_memory=True)
        
        all_params = []
        
        for batch in tqdm(expose_dloader, desc="Extracting SMPL-X params"):
            full_imgs_list, body_imgs, body_targets = batch
            
            if full_imgs_list is None:
                continue
            
            full_imgs = to_image_list(full_imgs_list)
            body_imgs = body_imgs.to(device=self.device)
            body_targets = [target.to(self.device) for target in body_targets]
            full_imgs = full_imgs.to(device=self.device)
            
            with torch.no_grad():
                model_output = self.smplx_model(body_imgs, body_targets, 
                                               full_imgs=full_imgs, device=self.device)
            
            body_output = model_output.get('body', {})
            num_stages = body_output.get('num_stages', 3)
            stage_n_out = body_output.get(f'stage_{num_stages - 1:02d}', {})
            
            camera_parameters = body_output.get('camera_parameters', {})
            camera_scale = camera_parameters['scale'].detach().cpu().numpy()
            camera_transl = camera_parameters['translation'].detach().cpu().numpy()
            
            for idx in range(len(body_targets)):
                frame_params = {
                    'camera_scale': camera_scale[idx],
                    'camera_translation': camera_transl[idx],
                }
                
                for key, val in stage_n_out.items():
                    if torch.is_tensor(val):
                        frame_params[key] = val[idx].detach().cpu().numpy()
                
                all_params.append(frame_params)
        
        return all_params
    
    def predict_from_params(self, params_path: str, max_frames: int = 100,
                            min_valid_fraction: float = 0.2) -> Dict:
        """
        Predict from pre-extracted parameters.

        Args:
            params_path:         Path to .npz file containing frame parameters.
            max_frames:          Maximum number of frames to use.
            min_valid_fraction:  Minimum fraction of max_frames that must be
                                 present in the file before a prediction is
                                 attempted.  Default 0.2.

        Returns:
            Dictionary with prediction results.
        """
        # Load parameters
        data = np.load(params_path, allow_pickle=True)
        params = data['params']

        min_frames = max(1, int(min_valid_fraction * max_frames))
        num_available = min(len(params), max_frames)
        if num_available < min_frames:
            raise RuntimeError(
                f"'{params_path}' has only {num_available} frame(s) "
                f"(need ≥ {min_frames}, which is {min_valid_fraction*100:.0f}% "
                f"of max_frames={max_frames})."
            )

        # Extract features from each frame
        frame_features = []
        for frame_param in params[:max_frames]:
            features = self.extract_features_from_frame_params(frame_param)
            frame_features.append(features)

        if len(frame_features) == 0:
            raise RuntimeError(
                f"No usable frames in '{params_path}'. "
                f"The file contains {len(params)} parameter entries but none produced features."
            )

        num_actual_frames = len(frame_features)

        frame_features = np.stack(frame_features[:max_frames])
        frame_features = self._normalize(frame_features)

        # Build temporal features on the unpadded normalised sequence so that
        # no artificial spike appears at the real-frame / zero-pad boundary.
        if self.use_motion_features:
            frame_features = build_motion_sequence(frame_features)
        elif self.add_derivatives:
            frame_features = compute_sequence_derivatives(frame_features)

        # Pad to max_frames with zeros
        if num_actual_frames < max_frames:
            padding = np.zeros(
                (max_frames - num_actual_frames, frame_features.shape[1]), dtype=np.float32
            )
            frame_features = np.vstack([frame_features, padding])

        # Convert to tensor and add batch dimension
        features_tensor = torch.FloatTensor(frame_features).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(features_tensor, lengths=[num_actual_frames])
            probs = F.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = probs[0, predicted_class].item()

        # Get probabilities for both classes
        prob_real = probs[0, 0].item()
        prob_fake = probs[0, 1].item()

        return {
            'prediction': 'AI-Generated' if predicted_class == 1 else 'Real',
            'predicted_class': predicted_class,
            'confidence': confidence * 100,
            'prob_real': prob_real * 100,
            'prob_fake': prob_fake * 100,
            'num_frames_analyzed': num_actual_frames
        }

    def predict_from_video(self, video_path: str, frame_rate: int = 5,
                          max_frames: int = 100, cleanup: bool = True,
                          min_valid_fraction: float = 0.2) -> Dict:
        """
        Predict directly from video file.

        Args:
            video_path:          Path to video file.
            frame_rate:          Extract every Nth decoded frame.
            max_frames:          Maximum number of frames to process.
            cleanup:             Delete temporary frame files after prediction.
            min_valid_fraction:  Minimum fraction of max_frames that must survive
                                 both the tracking/keypoint gate and the ExPose
                                 scale filter before a prediction is attempted.
                                 Default 0.2 → at least 20 frames for max_frames=100.

        Returns:
            Dictionary with prediction results.
        """
        if not SMPLX_AVAILABLE:
            raise ImportError("SMPL-X modules not available. Please install ExPose.")
        
        # Initialize SMPL-X model if needed
        self._initialize_smplx_model()
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp(prefix='video_prediction_')
        frames_dir = osp.join(temp_dir, 'frames')
        
        try:
            logger.info(f"Processing video: {video_path}")
            
            # Step 1: Extract frames
            logger.info("Step 1: Extracting frames...")
            frame_paths = self._extract_frames(video_path, frames_dir, frame_rate)
            
            if len(frame_paths) == 0:
                raise RuntimeError("No frames extracted from video")
            
            # Step 2: Detect bodies
            logger.info("Step 2: Detecting human bodies...")
            img_paths, bboxes = self._detect_bodies(frame_paths)
            
            if len(img_paths) == 0:
                raise RuntimeError("No human bodies detected in video")

            min_frames = max(1, int(min_valid_fraction * max_frames))
            if len(img_paths) < min_frames:
                raise RuntimeError(
                    f"Insufficient tracked detections: {len(img_paths)} frames accepted "
                    f"but need ≥ {min_frames} ({min_valid_fraction*100:.0f}% of "
                    f"max_frames={max_frames}). Video may contain no consistent human "
                    f"subject or too many false-positive detections."
                )

            # Step 3: Extract SMPL-X parameters
            logger.info("Step 3: Extracting body parameters...")
            with threadpool_limits(limits=1):
                all_params = self._extract_smplx_params(img_paths, bboxes)
            
            if len(all_params) == 0:
                raise RuntimeError("Failed to extract body parameters")

            # Filter frames with outlier camera scale — degenerate ExPose fits
            # from non-human crops produce extreme scale values.
            all_params = self._filter_params_by_scale(all_params)
            if len(all_params) < min_frames:
                raise RuntimeError(
                    f"Too many frames removed by ExPose scale filter: "
                    f"{len(all_params)} remain but need ≥ {min_frames}."
                )

            # Step 4: Extract features and predict
            logger.info("Step 4: Making prediction...")
            frame_features = []
            for frame_param in all_params[:max_frames]:
                features = self.extract_features_from_frame_params(frame_param)
                frame_features.append(features)

            if len(frame_features) == 0:
                raise RuntimeError(
                    f"No usable frames could be extracted from '{video_path}'. "
                    f"SMPL-X returned {len(all_params)} parameter entries but none produced features."
                )

            num_actual_frames = len(frame_features)

            frame_features = np.stack(frame_features[:max_frames])
            frame_features = self._normalize(frame_features)

            # Build temporal features on the unpadded normalised sequence.
            if self.use_motion_features:
                frame_features = build_motion_sequence(frame_features)
            elif self.add_derivatives:
                frame_features = compute_sequence_derivatives(frame_features)

            # Pad to max_frames with zeros
            if num_actual_frames < max_frames:
                padding = np.zeros(
                    (max_frames - num_actual_frames, frame_features.shape[1]), dtype=np.float32
                )
                frame_features = np.vstack([frame_features, padding])

            features_tensor = torch.FloatTensor(frame_features).unsqueeze(0).to(self.device)

            # Predict
            with torch.no_grad():
                outputs = self.model(features_tensor, lengths=[num_actual_frames])
                probs = F.softmax(outputs, dim=1)
                predicted_class = torch.argmax(outputs, dim=1).item()
                confidence = probs[0, predicted_class].item()

            prob_real = probs[0, 0].item()
            prob_fake = probs[0, 1].item()

            return {
                'prediction': 'AI-Generated' if predicted_class == 1 else 'Real',
                'predicted_class': predicted_class,
                'confidence': confidence * 100,
                'prob_real': prob_real * 100,
                'prob_fake': prob_fake * 100,
                'num_frames_analyzed': num_actual_frames
            }
        
        finally:
            # Cleanup temporary files
            if cleanup and osp.exists(temp_dir):
                shutil.rmtree(temp_dir)
                logger.info("Cleaned up temporary files")


def print_prediction_result(result: Dict, video_name: str):
    """Pretty print prediction results"""
    print("\n" + "="*70)
    print(f"PREDICTION RESULTS FOR: {video_name}")
    print("="*70)
    print(f"\n{'Prediction:':<25} {result['prediction']}")
    print(f"{'Confidence:':<25} {result['confidence']:.2f}%")
    print(f"\n{'Probability (Real):':<25} {result['prob_real']:.2f}%")
    print(f"{'Probability (Fake):':<25} {result['prob_fake']:.2f}%")
    print(f"\n{'Frames Analyzed:':<25} {result['num_frames_analyzed']}")
    print("="*70)
    
    # Visual bar
    print("\nConfidence Visualization:")
    bar_length = 50
    real_bars = int(result['prob_real'] / 100 * bar_length)
    fake_bars = bar_length - real_bars
    print(f"Real [{'█' * real_bars}{'░' * fake_bars}] Fake")
    print(f"     {result['prob_real']:.1f}%{' ' * (bar_length - 10)}{result['prob_fake']:.1f}%")
    print()


def batch_predict(model_path: str, params_dir: str, model_type: str = 'lstm',
                  true_label: Optional[str] = None, max_frames: int = 100,
                  min_valid_fraction: float = 0.2) -> List[Dict]:
    """
    Predict on multiple videos and calculate accuracy if labels are known.
    Videos that do not meet the min_valid_fraction frame-count threshold are
    skipped and counted separately so they do not inflate accuracy.
    """
    predictor = VideoPredictor(model_path, model_type)
    
    # Find all parameter files
    param_files = []
    for root, dirs, files in os.walk(params_dir):
        for file in files:
            if file == 'all_frame_params.npz':
                param_files.append(osp.join(root, file))
    
    if len(param_files) == 0:
        print(f"No parameter files found in {params_dir}")
        return []
    
    print(f"\nFound {len(param_files)} videos to analyze")
    if true_label:
        print(f"True label: {true_label.upper()}")
    print()
    
    # Predict on all files
    results = []
    correct_predictions = 0
    skipped = 0

    for param_file in tqdm(param_files, desc="Processing videos"):
        video_name = osp.basename(osp.dirname(param_file))

        try:
            result = predictor.predict_from_params(
                param_file, max_frames=max_frames,
                min_valid_fraction=min_valid_fraction,
            )
            result['video_name'] = video_name
            result['param_file'] = param_file
            results.append(result)

            if true_label:
                predicted_label = 'fake' if result['predicted_class'] == 1 else 'real'
                if predicted_label == true_label.lower():
                    correct_predictions += 1

        except Exception as e:
            skipped += 1
            print(f"\nSkipped {video_name}: {e}")
            continue

    if skipped:
        print(f"\n[Warning] {skipped} video(s) skipped — excluded from accuracy denominator.")
    
    # Print summary
    print("\n" + "="*70)
    print("BATCH PREDICTION SUMMARY")
    print("="*70)
    print(f"\nTotal videos processed: {len(results)}")
    
    # Count predictions
    real_count = sum(1 for r in results if r['predicted_class'] == 0)
    fake_count = sum(1 for r in results if r['predicted_class'] == 1)
    
    print(f"Predicted as Real: {real_count} ({real_count/len(results)*100:.1f}%)")
    print(f"Predicted as Fake: {fake_count} ({fake_count/len(results)*100:.1f}%)")
    
    # Calculate and display accuracy if true label provided
    if true_label:
        accuracy = (correct_predictions / len(results)) * 100
        print(f"\n{'ACCURACY:':<25} {accuracy:.2f}%")
        print(f"{'Correct Predictions:':<25} {correct_predictions}/{len(results)}")
    
    # Average confidence
    avg_confidence = np.mean([r['confidence'] for r in results])
    print(f"\nAverage Confidence: {avg_confidence:.2f}%")
    
    print("="*70)
    
    # ===== CONFUSION MATRIX SECTION =====
    if true_label:
        print("\n" + "="*70)
        print("CONFUSION MATRIX & CLASSIFICATION METRICS")
        print("="*70)
        
        # Collect true and predicted labels
        true_labels = []
        pred_labels = []
        
        for result in results:
            predicted_label = 'fake' if result['predicted_class'] == 1 else 'real'
            pred_labels.append(predicted_label)
            true_labels.append(true_label.lower())
        
        # Convert to numeric for confusion matrix
        y_true_numeric = np.array([1 if label == 'fake' else 0 for label in true_labels])
        y_pred_numeric = np.array([1 if label == 'fake' else 0 for label in pred_labels])
        
        # Compute confusion matrix
        cm = confusion_matrix(y_true_numeric, y_pred_numeric, labels=[0, 1])
        
        # Create detailed report
        report = classification_report(
            y_true_numeric,
            y_pred_numeric,
            labels=[0, 1],
            target_names=['REAL', 'FAKE'],
            digits=3,
            zero_division=0,
        )
        
        print("\nCONFUSION MATRIX:")
        print("-"*40)
        print("                Predicted")
        print("                REAL  FAKE")
        print(f"Actual REAL      {cm[0,0]:<4} {cm[0,1]:<4}")
        print(f"       FAKE      {cm[1,0]:<4} {cm[1,1]:<4}")
        
        print("\nCLASSIFICATION METRICS:")
        print("-"*40)
        print(report)
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        print(f"Specificity (True Negative Rate): {specificity:.3f}")
        print(f"Sensitivity (True Positive Rate): {sensitivity:.3f}")
        print("="*70)
        
        # Visualize confusion matrix if matplotlib is available
        try:
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['REAL', 'FAKE'],
                       yticklabels=['REAL', 'FAKE'],
                       cbar_kws={'label': 'Count'})
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.title(f'Confusion Matrix (True Label: {true_label.upper()})')
            plt.tight_layout()
            
            # Save confusion matrix
            cm_path = osp.join(osp.dirname(model_path), 'confusion_matrix.png')
            plt.savefig(cm_path, dpi=150, bbox_inches='tight')
            print(f"\nConfusion matrix saved to: {cm_path}")
            plt.close()
        except Exception as e:
            print(f"\nCould not save confusion matrix visualization: {e}")
    
    # ===== END CONFUSION MATRIX SECTION =====
    
    # Detailed results
    print("\nDETAILED RESULTS:")
    print("-"*70)
    for result in results:
        status = ""
        if true_label:
            predicted_label = 'fake' if result['predicted_class'] == 1 else 'real'
            correct = "✓" if predicted_label == true_label.lower() else "✗"
            status = f" [{correct}]"
        
        print(f"{result['video_name']:<30} -> {result['prediction']:<15} "
              f"({result['confidence']:.1f}%){status}")
    print("-"*70)
    
    return results


def batch_predict_videos(model_path: str, video_dir: str, model_type: str = 'lstm',
                         expose_config: str = None, frame_rate: int = 5,
                         max_frames: int = 100, true_label: Optional[str] = None,
                         cleanup: bool = True,
                         min_valid_fraction: float = 0.2) -> List[Dict]:
    """
    Predict on multiple videos directly.
    Videos that do not meet the min_valid_fraction threshold are skipped and
    counted separately so they do not inflate accuracy.
    """
    predictor = VideoPredictor(model_path, model_type, expose_config=expose_config)
    
    # Find all video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    video_files = [f for f in os.listdir(video_dir)
                   if osp.isfile(osp.join(video_dir, f)) and
                   osp.splitext(f)[1].lower() in video_extensions]
    
    if len(video_files) == 0:
        print(f"No video files found in {video_dir}")
        return []
    
    print(f"\nFound {len(video_files)} videos to analyze")
    if true_label:
        print(f"True label: {true_label.upper()}")
    print()
    
    # Predict on all videos
    results = []
    correct_predictions = 0
    skipped = 0

    for video_file in tqdm(video_files, desc="Processing videos"):
        video_path = osp.join(video_dir, video_file)

        try:
            result = predictor.predict_from_video(
                video_path, frame_rate, max_frames, cleanup,
                min_valid_fraction=min_valid_fraction,
            )
            result['video_name'] = video_file
            result['video_path'] = video_path
            results.append(result)

            if true_label:
                predicted_label = 'fake' if result['predicted_class'] == 1 else 'real'
                if predicted_label == true_label.lower():
                    correct_predictions += 1

        except Exception as e:
            skipped += 1
            print(f"\nSkipped {video_file}: {e}")
            continue

    if skipped:
        print(f"\n[Warning] {skipped} video(s) skipped — excluded from accuracy denominator.")
    
    # Print summary
    print("\n" + "="*70)
    print("BATCH PREDICTION SUMMARY")
    print("="*70)
    print(f"\nTotal videos processed: {len(results)}")
    
    real_count = sum(1 for r in results if r['predicted_class'] == 0)
    fake_count = sum(1 for r in results if r['predicted_class'] == 1)
    
    print(f"Predicted as Real: {real_count} ({real_count/len(results)*100:.1f}%)")
    print(f"Predicted as Fake: {fake_count} ({fake_count/len(results)*100:.1f}%)")
    
    if true_label:
        accuracy = (correct_predictions / len(results)) * 100
        print(f"\n{'ACCURACY:':<25} {accuracy:.2f}%")
        print(f"{'Correct Predictions:':<25} {correct_predictions}/{len(results)}")
    
    avg_confidence = np.mean([r['confidence'] for r in results])
    print(f"\nAverage Confidence: {avg_confidence:.2f}%")
    print("="*70)
    
    # Detailed results
    print("\nDETAILED RESULTS:")
    print("-"*70)
    for result in results:
        status = ""
        if true_label:
            predicted_label = 'fake' if result['predicted_class'] == 1 else 'real'
            correct = "Correct" if predicted_label == true_label.lower() else "False"
            status = f" [{correct}]"
        
        print(f"{result['video_name']:<30} -> {result['prediction']:<15} "
              f"({result['confidence']:.1f}%){status}")
    print("-"*70)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Predict if videos are real or AI-generated'
    )
    
    # Model parameters
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model checkpoint (.pth file)')
    parser.add_argument('--model-type', type=str, default='lstm',
                       choices=['lstm', 'transformer'],
                       help='Model architecture type')
    
    # Input options (video or params)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--video-path', type=str,
                            help='Path to video file for direct prediction')
    input_group.add_argument('--params-path', type=str,
                            help='Path to parameters file (all_frame_params.npz)')
    input_group.add_argument('--video-dir', type=str,
                            help='Directory containing video files for batch processing')
    input_group.add_argument('--params-dir', type=str,
                            help='Directory containing parameter files for batch processing')
    
    # For direct video processing
    parser.add_argument('--expose-config', type=str,
                       help='Path to ExPose config file (required for --video-path/--video-dir)')
    parser.add_argument('--frame-rate', type=int, default=5,
                       help='Extract every Nth frame from video')
    
    # Batch mode options
    parser.add_argument('--true-label', type=str, choices=['real', 'fake'],
                       help='True label for accuracy calculation (batch mode only)')
    
    # Processing parameters
    parser.add_argument('--max-frames', type=int, default=100,
                       help='Maximum number of frames to analyze')
    parser.add_argument('--min-valid-fraction', type=float, default=0.2,
                       help='Minimum fraction of --max-frames that must survive '
                            'tracking, keypoint quality, and ExPose scale filtering '
                            'before a prediction is attempted. '
                            'Default 0.2 → 20 frames for max-frames=100. '
                            'Applies to both video and params input modes.')
    parser.add_argument('--keep-temp', action='store_true',
                       help='Keep temporary files (for video input)')
    
    # Output
    parser.add_argument('--save-results', type=str,
                       help='Path to save prediction results as JSON')
    
    args = parser.parse_args()
    
    # Validate arguments
    if (args.video_path or args.video_dir) and not args.expose_config:
        parser.error("--expose-config is required when using --video-path or --video-dir")
    
    if not osp.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        sys.exit(1)
    
    # Determine actual mode based on inputs
    if args.video_path or args.params_path:
        actual_mode = 'single'
    elif args.video_dir or args.params_dir:
        actual_mode = 'batch'
    else:
        parser.error("Must specify one of: --video-path, --params-path, --video-dir, --params-dir")
    
    # Initialize predictor
    print(f"Initializing predictor with {args.model_type.upper()} model...")
    
    # Run prediction
    if actual_mode == 'single':
        # Single video/params prediction
        if args.video_path:
            # Direct video prediction
            if not osp.exists(args.video_path):
                print(f"Error: Video file not found: {args.video_path}")
                sys.exit(1)
            
            predictor = VideoPredictor(args.model_path, args.model_type, 
                                      expose_config=args.expose_config)
            
            video_name = osp.basename(args.video_path)
            print(f"\nAnalyzing video: {video_name}")
            print("This may take several minutes...")
            
            result = predictor.predict_from_video(
                args.video_path,
                frame_rate=args.frame_rate,
                max_frames=args.max_frames,
                cleanup=not args.keep_temp,
                min_valid_fraction=args.min_valid_fraction,
            )
            print_prediction_result(result, video_name)
            
            if args.save_results:
                result['video_name'] = video_name
                result['video_path'] = args.video_path
                with open(args.save_results, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"\nResults saved to: {args.save_results}")
        
        else:
            # Params prediction
            if not osp.exists(args.params_path):
                print(f"Error: Parameters file not found: {args.params_path}")
                sys.exit(1)
            
            predictor = VideoPredictor(args.model_path, args.model_type)
            
            video_name = osp.basename(osp.dirname(args.params_path))
            print(f"\nAnalyzing video: {video_name}")
            
            result = predictor.predict_from_params(
                args.params_path, args.max_frames,
                min_valid_fraction=args.min_valid_fraction,
            )
            print_prediction_result(result, video_name)
            
            if args.save_results:
                result['video_name'] = video_name
                result['params_path'] = args.params_path
                with open(args.save_results, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"\nResults saved to: {args.save_results}")
    
    else:
        # Batch prediction
        if args.video_dir:
            # Batch video prediction
            if not osp.exists(args.video_dir):
                print(f"Error: Video directory not found: {args.video_dir}")
                sys.exit(1)
            
            results = batch_predict_videos(
                args.model_path, args.video_dir, args.model_type,
                args.expose_config, args.frame_rate, args.max_frames,
                args.true_label, not args.keep_temp,
                min_valid_fraction=args.min_valid_fraction,
            )
        else:
            # Batch params prediction
            if not osp.exists(args.params_dir):
                print(f"Error: Parameters directory not found: {args.params_dir}")
                sys.exit(1)
            
            results = batch_predict(
                args.model_path, args.params_dir, args.model_type,
                args.true_label, args.max_frames,
                min_valid_fraction=args.min_valid_fraction,
            )
        
        # Save results if requested
        if args.save_results and results:
            with open(args.save_results, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {args.save_results}")


if __name__ == '__main__':
    main()