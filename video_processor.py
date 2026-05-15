#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Video Frame Processor for SMPL-X Parameter Extraction
Processes videos, extracts frames, and generates body model parameters
"""

import sys
import os
import os.path as osp
from typing import Optional, List
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from loguru import logger
import torch
import torch.utils.data as dutils
from collections import defaultdict
import shutil

# Import necessary modules from the original code
from expose.data.datasets import ImageFolderWithBoxes
from expose.data.transforms import build_transforms
from expose.models.smplx_net import SMPLXNet
from expose.config import cfg
from expose.config.cmd_parser import set_face_contour
from expose.utils.checkpointer import Checkpointer
from expose.data.build import collate_batch
from expose.data.targets.image_list import to_image_list
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from torchvision.transforms import Compose, ToTensor
import functools
from threadpoolctl import threadpool_limits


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


def filter_params_by_scale(all_params: List[dict]) -> List[dict]:
    """
    Remove frames whose weak-perspective camera_scale is an outlier relative
    to the sequence using the Tukey IQR fence (1.5 × IQR).

    A degenerate ExPose fit — caused by a false-positive crop or severe
    occlusion — typically produces a camera scale far outside the range of
    genuine fits in the same video.  Sequences with fewer than 5 frames are
    returned unchanged (not enough samples for reliable statistics).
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


def extract_frames(video_path: str, output_folder: str, 
                   frame_rate: int = 1, max_frames: Optional[int] = None) -> List[str]:
    """
    Extract frames from video at specified frame rate
    
    Args:
        video_path: Path to input video
        output_folder: Folder to save extracted frames
        frame_rate: Extract every Nth frame (1 = every frame, 2 = every other frame, etc.)
        max_frames: Maximum number of frames to extract (None = all frames)
    
    Returns:
        List of paths to extracted frame images
    """
    os.makedirs(output_folder, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video: {video_path}")
        sys.exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    logger.info(f"Video: {video_path}")
    logger.info(f"Total frames: {total_frames}, FPS: {fps}")
    logger.info(f"Extracting every {frame_rate} frame(s)")
    
    frame_paths = []
    frame_count = 0
    extracted_count = 0
    
    pbar = tqdm(total=total_frames, desc="Extracting frames")
    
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
            
            if max_frames is not None and extracted_count >= max_frames:
                break
        
        frame_count += 1
        pbar.update(1)
    
    cap.release()
    pbar.close()
    
    logger.info(f"Extracted {extracted_count} frames from {frame_count} total frames")
    return frame_paths


def load_rcnn_model(device: torch.device) -> torch.nn.Module:
    """Load Keypoint R-CNN once and return it ready for inference."""
    rcnn_model = keypointrcnn_resnet50_fpn(pretrained=True)
    rcnn_model.eval()
    rcnn_model = rcnn_model.to(device=device)
    return rcnn_model


def detect_bodies_in_frames(frame_paths: List[str],
                             device: torch.device,
                             batch_size: int = 4,
                             min_score: float = 0.5,
                             iou_threshold: float = 0.3,
                             min_keypoint_score: float = 0.3,
                             rcnn_model: Optional[torch.nn.Module] = None) -> tuple:
    """
    Detect human bodies with IoU-based person tracking and keypoint quality
    filtering.

    Three-layer acceptance gate per frame:
      1. Detection confidence  — score must be ≥ min_score.
      2. Temporal consistency  — after the first accepted frame, the chosen
         detection must overlap the previous track box by IoU ≥ iou_threshold.
         Frames with no consistent detection are skipped (treated as gaps).
      3. Keypoint quality      — mean R-CNN keypoint visibility across all 17
         COCO body keypoints must be ≥ min_keypoint_score.  Low scores are
         typical of false-positive detections on non-human objects.

    Args:
        frame_paths:        Ordered list of frame image paths.
        device:             Torch compute device.
        batch_size:         R-CNN inference batch size.
        min_score:          Minimum detection confidence (gate 1).
        iou_threshold:      Minimum IoU overlap with previous track box (gate 2).
        min_keypoint_score: Minimum mean keypoint visibility (gate 3).
        rcnn_model:         Pre-loaded Keypoint R-CNN; loaded on demand if None.
                            Pass a cached instance in batch mode to avoid
                            reloading the model for every video.

    Returns:
        Tuple of (accepted_frame_paths, bounding_boxes).
    """
    if rcnn_model is None:
        rcnn_model = load_rcnn_model(device)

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
            batch_imgs.append(transform(img).to(device=device))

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

            valid_boxes  = boxes[valid].detach().cpu().numpy()      # (M, 4)
            valid_scores = scores[valid].detach().cpu().numpy()     # (M,)
            valid_kps    = keypoints[valid].detach().cpu().numpy()  # (M, 17, 3)

            # Gate 2: IoU tracking
            if track_box is None:
                chosen = int(np.argmax(valid_scores))
            else:
                ious   = np.array([_iou(track_box, b) for b in valid_boxes])
                chosen = int(np.argmax(ious))
                if ious[chosen] < iou_threshold:
                    continue   # no detection consistent with tracked person

            # Gate 3: keypoint quality
            mean_kp = float(valid_kps[chosen, :, 2].mean())
            if mean_kp < min_keypoint_score:
                continue   # low keypoint confidence → likely a false positive

            track_box = valid_boxes[chosen]
            img_paths.append(batch_paths[idx])
            bboxes.append(track_box)

    logger.info(
        f"Tracking: accepted {len(img_paths)}/{len(frame_paths)} frames "
        f"(score≥{min_score}, IoU≥{iou_threshold}, mean-kp≥{min_keypoint_score})"
    )
    return img_paths, bboxes


def process_frames_with_smplx(img_paths: List[str],
                              bboxes: List[np.ndarray],
                              exp_cfg,
                              device: torch.device,
                              scale_factor: float = 1.2,
                              num_workers: int = 0) -> dutils.DataLoader:
    """
    Create dataloader for SMPL-X processing
    """
    dataset_cfg = exp_cfg.get('datasets', {})
    body_dsets_cfg = dataset_cfg.get('body', {})
    body_transfs_cfg = body_dsets_cfg.get('transforms', {})
    transforms = build_transforms(body_transfs_cfg, is_train=False)
    batch_size = body_dsets_cfg.get('batch_size', 8)
    
    expose_dset = ImageFolderWithBoxes(
        img_paths, bboxes, 
        scale_factor=scale_factor,
        transforms=transforms
    )
    
    expose_collate = functools.partial(
        collate_batch, 
        use_shared_memory=num_workers > 0,
        return_full_imgs=True
    )
    
    expose_dloader = dutils.DataLoader(
        expose_dset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=expose_collate,
        drop_last=False,
        pin_memory=(num_workers > 0),
    )
    
    return expose_dloader


@torch.no_grad()
def extract_smplx_parameters(dloader: dutils.DataLoader,
                            model: SMPLXNet,
                            device: torch.device,
                            output_folder: str) -> List[dict]:
    """
    Extract SMPL-X parameters from frames
    
    Returns:
        List of parameter dictionaries for each frame
    """
    model = model.eval()
    all_params = []
    
    for bidx, batch in enumerate(tqdm(dloader, desc="Extracting SMPL-X params")):
        full_imgs_list, body_imgs, body_targets = batch
        
        if full_imgs_list is None:
            continue
        
        full_imgs = to_image_list(full_imgs_list)
        body_imgs = body_imgs.to(device=device)
        body_targets = [target.to(device) for target in body_targets]
        full_imgs = full_imgs.to(device=device)
        
        model_output = model(body_imgs, body_targets, 
                           full_imgs=full_imgs, device=device)
        
        body_output = model_output.get('body', {})
        num_stages = body_output.get('num_stages', 3)
        stage_n_out = body_output.get(f'stage_{num_stages - 1:02d}', {})
        
        camera_parameters = body_output.get('camera_parameters', {})
        camera_scale = camera_parameters['scale'].detach().cpu().numpy()
        camera_transl = camera_parameters['translation'].detach().cpu().numpy()
        
        # Extract parameters for each frame in batch
        for idx in range(len(body_targets)):
            fname = body_targets[idx].get_field('fname')
            frame_params = {
                'frame_name': fname,
                'camera_scale': camera_scale[idx],
                'camera_translation': camera_transl[idx],
            }
            
            # Extract body parameters
            for key, val in stage_n_out.items():
                if torch.is_tensor(val):
                    frame_params[key] = val[idx].detach().cpu().numpy()
                else:
                    frame_params[key] = val
            
            all_params.append(frame_params)
    
    # Remove frames whose ExPose camera_scale is an outlier — these typically
    # correspond to degenerate fits on false-positive or heavily occluded crops.
    all_params = filter_params_by_scale(all_params)

    # Save filtered parameters
    params_file = osp.join(output_folder, 'all_frame_params.npz')
    np.savez_compressed(params_file, params=all_params)
    logger.info(f"Saved parameters for {len(all_params)} frames to {params_file}")

    return all_params


def main():
    parser = argparse.ArgumentParser(
        description='Extract SMPL-X parameters from video frames'
    )
    
    # Single video processing
    parser.add_argument('--video', type=str, default=None,
                       help='Path to a single video file to process (alternative to batch processing)')
    parser.add_argument('--video-label', type=str, choices=['real', 'fake'], default='fake',
                       help='Label for the single video (real or fake)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output folder for single video (if not specified, auto-generated from video name)')
    
    # Processing options
    parser.add_argument('--frame-rate', type=int, default=5,
                       help='Extract every Nth frame (1=all frames, 5=every 5th frame)')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Maximum number of frames to process')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for processing')
    parser.add_argument('--min-score', type=float, default=0.5,
                       help='Minimum R-CNN detection confidence (gate 1 of 3)')
    parser.add_argument('--iou-threshold', type=float, default=0.3,
                       help='Minimum IoU overlap with the previous accepted bounding '
                            'box required to accept a detection as the same person '
                            '(gate 2 of 3). Prevents identity switches and rejects '
                            'detections that jump to different objects between frames.')
    parser.add_argument('--min-keypoint-score', type=float, default=0.3,
                       help='Minimum mean R-CNN keypoint visibility across all 17 '
                            'COCO body keypoints (gate 3 of 3). False-positive '
                            'detections on non-human objects rarely produce confident '
                            'keypoint estimates.')
    parser.add_argument('--min-valid-fraction', type=float, default=0.2,
                       help='Minimum fraction of the reference frame count '
                            '(--max-frames, or 100 if unset) that must survive all '
                            'three detection gates AND the ExPose scale filter for a '
                            'video to produce a usable .npz file. Videos that fall '
                            'below this threshold are skipped. Default 0.2.')
    parser.add_argument('--keep-frames', action='store_true',
                       help='Keep extracted frame images (default: delete after processing)')
    parser.add_argument('--exp-opts', default=[], nargs='*',
                       help='Extra configuration options')
    
    args = parser.parse_args()
    
    # Hardcoded path for EXPOSE config
    EXPOSE_CONFIG = './data/conf.yaml'
    
    # Get script directory and setup paths
    script_dir = osp.dirname(osp.abspath(__file__))
    DATASET_FOLDER = osp.join(script_dir, 'test_dataset')
    OUTPUT_BASE_FOLDER = './processed_test_videos'  # Base folder for all processed videos
    
    # Check if dataset folder exists
    if not osp.exists(DATASET_FOLDER):
        logger.error(f"Dataset folder not found: {DATASET_FOLDER}")
        logger.error("Please create a 'dataset' folder with 'real' and 'fake' subfolders")
        sys.exit(1)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not torch.cuda.is_available():
        logger.warning('CUDA not available, using CPU (will be slow)')
    
    model = None  # Will be initialized on first use
    
    # ===== SINGLE VIDEO MODE =====
    if args.video:
        logger.info("="*70)
        logger.info("SINGLE VIDEO PROCESSING MODE")
        logger.info("="*70)
        
        if not osp.exists(args.video):
            logger.error(f"Video file not found: {args.video}")
            sys.exit(1)
        
        # Determine output folder
        if args.output:
            video_output_folder = osp.expanduser(osp.expandvars(args.output))
        else:
            # Auto-generate output folder name
            video_name = osp.splitext(osp.basename(args.video))[0]
            output_base = './processed_single_videos'
            video_output_folder = osp.join(output_base, args.video_label, video_name)
        
        os.makedirs(video_output_folder, exist_ok=True)
        
        logger.info(f"Processing video: {args.video}")
        logger.info(f"Label: {args.video_label}")
        logger.info(f"Output folder: {video_output_folder}")
        
        # Create subfolders
        frames_folder = osp.join(video_output_folder, 'frames')
        params_folder = osp.join(video_output_folder, 'params')
        os.makedirs(frames_folder, exist_ok=True)
        os.makedirs(params_folder, exist_ok=True)
        
        try:
            # Step 1: Extract frames
            logger.info("Step 1: Extracting frames from video")
            frame_paths = extract_frames(
                args.video,
                frames_folder,
                frame_rate=args.frame_rate,
                max_frames=args.max_frames
            )
            
            if len(frame_paths) == 0:
                logger.error("No frames extracted!")
                sys.exit(1)
            
            # Step 2: Detect bodies
            logger.info("Step 2: Detecting human bodies in frames")
            img_paths, bboxes = detect_bodies_in_frames(
                frame_paths,
                device,
                batch_size=args.batch_size,
                min_score=args.min_score,
                iou_threshold=args.iou_threshold,
                min_keypoint_score=args.min_keypoint_score,
            )

            if len(img_paths) == 0:
                logger.error("No human bodies detected in any frames!")
                sys.exit(1)

            reference_frames = args.max_frames if args.max_frames is not None else 100
            min_frames = max(1, int(args.min_valid_fraction * reference_frames))
            if len(img_paths) < min_frames:
                logger.error(
                    f"Insufficient tracked detections: {len(img_paths)} frames "
                    f"accepted but need ≥ {min_frames} "
                    f"({args.min_valid_fraction*100:.0f}% of {reference_frames}). "
                    f"Video may contain no consistent human subject."
                )
                sys.exit(1)
            
            # Step 3: Load SMPL-X model
            logger.info("Step 3: Loading SMPL-X model")
            EXPOSE_CONFIG = './data/conf.yaml'
            cfg.merge_from_file(EXPOSE_CONFIG)
            cfg.merge_from_list(args.exp_opts)
            cfg.datasets.body.batch_size = args.batch_size
            cfg.is_training = False
            
            use_face_contour = cfg.datasets.use_face_contour
            set_face_contour(cfg, use_face_contour=use_face_contour)
            
            model = SMPLXNet(cfg)
            model = model.to(device=device)
            
            output_folder_cfg = cfg.output_folder
            checkpoint_folder = osp.join(output_folder_cfg, cfg.checkpoint_folder)
            checkpointer = Checkpointer(model, save_dir=checkpoint_folder, 
                                       pretrained=cfg.pretrained)
            checkpointer.load_checkpoint()
            logger.info("✓ SMPL-X model loaded")
            
            # Step 4: Create dataloader
            logger.info("Step 4: Preparing data for SMPL-X processing")
            dloader = process_frames_with_smplx(img_paths, bboxes, cfg, device)
            
            # Step 5: Extract parameters
            logger.info("Step 5: Extracting SMPL-X parameters")
            with threadpool_limits(limits=1):
                all_params = extract_smplx_parameters(dloader, model, device, params_folder)
            
            if len(all_params) < min_frames:
                logger.error(
                    f"Too many frames removed by ExPose scale filter: "
                    f"{len(all_params)} remain but need ≥ {min_frames}. "
                    f"Video will not produce a usable .npz file."
                )
                if not args.keep_frames:
                    shutil.rmtree(frames_folder, ignore_errors=True)
                shutil.rmtree(video_output_folder, ignore_errors=True)
                sys.exit(1)

            # Cleanup frames if requested
            if not args.keep_frames:
                logger.info("Cleaning up frame images")
                shutil.rmtree(frames_folder)

            logger.info(f"✓ Successfully processed video!")
            logger.info(f"✓ Extracted parameters for {len(all_params)} frames")
            logger.info(f"✓ Output saved to: {video_output_folder}")

        except Exception as e:
            logger.error(f"Error processing video: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

        return  # Exit after single video processing
    
    # ===== BATCH MODE (original behavior) =====
    logger.info("="*70)
    logger.info("BATCH PROCESSING MODE")
    logger.info("="*70)
    
    # Create output directory structure
    output_base = osp.expanduser(osp.expandvars(OUTPUT_BASE_FOLDER))
    os.makedirs(output_base, exist_ok=True)
    
    # Process both 'real' and 'fake' folders
    video_classes = ['real', 'fake']
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    
    model = None       # SMPLXNet — initialized on first use
    rcnn_model = None  # Keypoint R-CNN — loaded once, reused for all videos

    for video_class in video_classes:
        video_folder = osp.join(DATASET_FOLDER, video_class)
        
        # Check if class folder exists
        if not osp.exists(video_folder):
            logger.warning(f"Folder not found: {video_folder}, skipping '{video_class}' class")
            continue
        
        # Create output class folder
        class_folder = osp.join(output_base, video_class)
        os.makedirs(class_folder, exist_ok=True)
        
        # Get list of video files
        video_files = [f for f in os.listdir(video_folder) 
                       if osp.isfile(osp.join(video_folder, f)) and 
                       osp.splitext(f)[1].lower() in video_extensions]
        
        if len(video_files) == 0:
            logger.warning(f"No video files found in {video_folder}")
            continue
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing {len(video_files)} videos from '{video_class}' class")
        logger.info(f"Input folder: {video_folder}")
        logger.info(f"Output folder: {class_folder}")
        logger.info(f"{'='*70}\n")
        
        reference_frames = args.max_frames if args.max_frames is not None else 100
        min_frames = max(1, int(args.min_valid_fraction * reference_frames))
        skipped = 0

        # Process each video in this class
        for video_idx, video_file in enumerate(video_files):
            video_path = osp.join(video_folder, video_file)
            video_name = osp.splitext(video_file)[0]

            logger.info(f"\n{'-'*60}")
            logger.info(f"[{video_class.upper()}] Processing video {video_idx + 1}/{len(video_files)}: {video_file}")
            logger.info(f"{'-'*60}")
            
            # Create output folder for this video
            video_output_folder = osp.join(class_folder, video_name)
            os.makedirs(video_output_folder, exist_ok=True)
            
            frames_folder = osp.join(video_output_folder, 'frames')
            params_folder = video_output_folder  # Save params directly in video folder
            
            # Step 1: Extract frames
            logger.info("Step 1: Extracting frames from video")
            try:
                frame_paths = extract_frames(
                    video_path,
                    frames_folder,
                    frame_rate=args.frame_rate,
                    max_frames=args.max_frames
                )
            except Exception as e:
                logger.error(f"Failed to extract frames: {e}")
                continue
            
            if len(frame_paths) == 0:
                logger.error("No frames extracted! Skipping this video.")
                continue
            
            # Step 2: Detect bodies in frames (load R-CNN once across all videos)
            logger.info("Step 2: Detecting human bodies in frames")
            if rcnn_model is None:
                logger.info("Loading Keypoint R-CNN (first time only)...")
                rcnn_model = load_rcnn_model(device)
            try:
                img_paths, bboxes = detect_bodies_in_frames(
                    frame_paths,
                    device,
                    batch_size=args.batch_size,
                    min_score=args.min_score,
                    iou_threshold=args.iou_threshold,
                    min_keypoint_score=args.min_keypoint_score,
                    rcnn_model=rcnn_model,
                )
            except Exception as e:
                logger.error(f"Failed to detect bodies: {e}")
                if not args.keep_frames:
                    shutil.rmtree(frames_folder, ignore_errors=True)
                continue

            if len(img_paths) == 0:
                logger.warning("No bodies detected — skipping video.")
                skipped += 1
                if not args.keep_frames:
                    shutil.rmtree(frames_folder, ignore_errors=True)
                shutil.rmtree(video_output_folder, ignore_errors=True)
                continue

            if len(img_paths) < min_frames:
                logger.warning(
                    f"Only {len(img_paths)} frames accepted after tracking/quality "
                    f"gates (need ≥ {min_frames}) — skipping video."
                )
                skipped += 1
                if not args.keep_frames:
                    shutil.rmtree(frames_folder, ignore_errors=True)
                shutil.rmtree(video_output_folder, ignore_errors=True)
                continue
            
            # Step 3: Setup SMPL-X model (only once)
            if model is None:
                logger.info("Step 3: Loading SMPL-X model (first time only)")
                cfg.merge_from_file(EXPOSE_CONFIG)
                cfg.merge_from_list(args.exp_opts)
                cfg.datasets.body.batch_size = args.batch_size
                cfg.is_training = False
                
                use_face_contour = cfg.datasets.use_face_contour
                set_face_contour(cfg, use_face_contour=use_face_contour)
                
                model = SMPLXNet(cfg)
                model = model.to(device=device)
                
                output_folder_cfg = cfg.output_folder
                checkpoint_folder = osp.join(output_folder_cfg, cfg.checkpoint_folder)
                checkpointer = Checkpointer(model, save_dir=checkpoint_folder, 
                                           pretrained=cfg.pretrained)
                checkpointer.load_checkpoint()
                logger.info("SMPL-X model loaded successfully")
            
            # Step 4: Create dataloader
            logger.info("Step 4: Preparing data for SMPL-X processing")
            try:
                dloader = process_frames_with_smplx(img_paths, bboxes, cfg, device)
            except Exception as e:
                logger.error(f"Failed to create dataloader: {e}")
                if not args.keep_frames:
                    shutil.rmtree(frames_folder)
                continue
            
            # Step 5: Extract parameters
            logger.info("Step 5: Extracting SMPL-X parameters")
            try:
                with threadpool_limits(limits=1):
                    all_params = extract_smplx_parameters(dloader, model, device, params_folder)
            except Exception as e:
                logger.error(f"Failed to extract parameters: {e}")
                if not args.keep_frames:
                    shutil.rmtree(frames_folder)
                continue
            
            if len(all_params) < min_frames:
                logger.warning(
                    f"Only {len(all_params)} frames remain after ExPose scale "
                    f"filter (need ≥ {min_frames}) — skipping video."
                )
                skipped += 1
                if not args.keep_frames:
                    shutil.rmtree(frames_folder, ignore_errors=True)
                shutil.rmtree(video_output_folder, ignore_errors=True)
                continue

            # Cleanup frames if requested
            if not args.keep_frames:
                logger.info("Cleaning up frame images")
                shutil.rmtree(frames_folder)

            logger.info(f"✓ Successfully processed {len(all_params)} frames from {video_file}")
            logger.info(f"✓ Output saved to: {video_output_folder}")

        if skipped:
            logger.warning(
                f"[{video_class.upper()}] {skipped}/{len(video_files)} video(s) "
                f"skipped due to insufficient valid frames."
            )

    logger.info(f"\n{'='*70}")
    logger.info(f"ALL PROCESSING COMPLETE!")
    logger.info(f"Results saved to: {output_base}")
    logger.info(f"{'='*70}")


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    main()