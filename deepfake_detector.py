#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AI-Generated Video Detector
Trains a deep learning model to classify videos as real or AI-generated
based on SMPL-X body model parameters and visual features
"""

import os
import os.path as osp
import math
import numpy as np
import argparse
from tqdm import tqdm
from typing import List, Optional, Tuple, Dict
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import matplotlib.pyplot as plt
from feature_utils import (
    extract_features, FEATURE_DIM, FEATURE_DIM_WITH_DERIVATIVES,
    FEATURE_DIM_MOTION,
    compute_normalization_stats, compute_sequence_derivatives,
    build_motion_sequence,
)


class VideoParameterDataset(Dataset):
    """Dataset for video SMPL-X parameters"""
    
    def __init__(self, param_files: List[str], labels: List[int],
                 max_frames: int = 100, augment: bool = False,
                 norm_mean: Optional[np.ndarray] = None,
                 norm_std: Optional[np.ndarray] = None,
                 add_derivatives: bool = False,
                 use_motion_features: bool = False):
        """
        Args:
            param_files: List of paths to .npz files containing frame parameters
            labels: List of labels (0=real, 1=AI-generated)
            max_frames: Maximum number of frames to use per video
            augment: Whether to apply data augmentation
            norm_mean: Per-feature mean array of shape (FEATURE_DIM,) computed
                       from the training split; if None no normalization is applied
            norm_std:  Per-feature std array of shape (FEATURE_DIM,); must be
                       provided together with norm_mean
            add_derivatives: If True, velocity and acceleration are *appended*
                             alongside originals, tripling the feature dimension
                             to FEATURE_DIM_WITH_DERIVATIVES.
            use_motion_features: If True, use motion-only features via
                             build_motion_sequence(): global_orient is normalised
                             relative to frame 0, pose params are replaced with
                             velocity + acceleration, betas are kept absolute.
                             Output dim becomes FEATURE_DIM_MOTION (984).
                             Mutually exclusive with add_derivatives.
        """
        if add_derivatives and use_motion_features:
            raise ValueError(
                "--add-derivatives and --motion-features are mutually exclusive."
            )
        self.param_files = param_files
        self.labels = labels
        self.max_frames = max_frames
        self.augment = augment
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.add_derivatives = add_derivatives
        self.use_motion_features = use_motion_features

        # Pre-process every file once and cache the raw normalized (unpadded)
        # sequences.  Padding and derivative computation happen lazily in
        # __getitem__ so augmentation (jitter) never corrupts the derivatives.
        # Total RAM: ~717 files × 100 frames × 500 dims × 4 B ≈ 143 MB.
        self._cache: List[np.ndarray] = []   # (num_real, FEATURE_DIM) per video
        self._num_frames: List[int] = []     # real (unpadded) frame count per video
        self._build_cache()

    def _build_cache(self):
        for path in tqdm(self.param_files, desc="Caching dataset", leave=False):
            data = np.load(path, allow_pickle=True)
            params = data['params']

            frame_features = []
            for frame_param in params[:self.max_frames]:
                frame_features.append(self._extract_features(frame_param))

            if len(frame_features) == 0:
                raise RuntimeError(
                    f"No usable frames extracted from '{path}'. "
                    f"The file contains {len(params)} parameter entries but none "
                    f"produced features. Remove or repair this file before training."
                )

            num_real = len(frame_features)
            arr = np.stack(frame_features)  # (num_real, FEATURE_DIM)

            if self.norm_mean is not None:
                arr = (arr - self.norm_mean) / self.norm_std

            # Store the raw normalized, UNPADDED sequence.
            # Padding and derivative computation happen in __getitem__.
            self._cache.append(arr.astype(np.float32))
            self._num_frames.append(num_real)

    def __len__(self):
        return len(self.param_files)

    def __getitem__(self, idx):
        seq = self._cache[idx].copy()  # (num_real, FEATURE_DIM); copy avoids mutating cache

        # Temporal jitter on raw (unpadded) sequence — must come before derivatives
        # so jitter does not create artefacts in the derivative channels.
        if self.augment and np.random.random() > 0.5:
            seq = self._temporal_jitter(seq)

        # Build temporal features BEFORE zero-padding so that no artificial
        # spike appears at the real-frame / pad boundary.
        if self.use_motion_features:
            # Replace absolute pose values with velocity + acceleration;
            # normalises global_orient relative to frame 0 first.
            seq = build_motion_sequence(seq)         # (num_real, FEATURE_DIM_MOTION)
        elif self.add_derivatives:
            # Append velocity + acceleration alongside originals.
            seq = compute_sequence_derivatives(seq)  # (num_real, FEATURE_DIM * 3)

        num_real, out_dim = seq.shape

        # Trim if longer than max_frames (can only happen if the source file had
        # more frames than max_frames; the jitter never lengthens the sequence).
        if num_real > self.max_frames:
            seq = seq[:self.max_frames]
            num_real = self.max_frames

        # Zero-pad to max_frames
        if num_real < self.max_frames:
            padding = np.zeros((self.max_frames - num_real, out_dim), dtype=np.float32)
            seq = np.vstack([seq, padding])

        return {
            'features': torch.from_numpy(seq),
            'label': torch.LongTensor([self.labels[idx]])[0],
            'num_frames': num_real,
        }
    
    def _extract_features(self, frame_param: dict) -> np.ndarray:
        """Extract relevant features from frame parameters"""
        return extract_features(frame_param)
    
    def _temporal_jitter(self, seq: np.ndarray) -> np.ndarray:
        """Drop up to 5 frames from the start of the unpadded sequence.

        Operates on the raw (unpadded) array returned by _build_cache.
        Trimming rather than shift-and-zero-pad preserves the contiguous
        real-frame signal that derivative computation relies on.
        """
        T = len(seq)
        max_shift = min(5, T - 1)
        if max_shift <= 0:
            return seq
        shift = np.random.randint(0, max_shift + 1)
        return seq[shift:] if shift > 0 else seq


def _make_padding_mask(
    lengths, seq_len: int, device: torch.device
) -> torch.BoolTensor:
    """Return (batch, seq_len) BoolTensor — True where the frame is padding."""
    if isinstance(lengths, torch.Tensor):
        lengths = lengths.clone().detach().long()
    else:
        lengths = torch.tensor(lengths, dtype=torch.long)
    lengths = lengths.to(device)
    idx = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, seq_len)
    return idx >= lengths.unsqueeze(1)                        # (batch, seq_len)


def _to_lengths_cpu(lengths, seq_len: int) -> torch.Tensor:
    """Coerce lengths (list or tensor) to a clamped CPU LongTensor for packing."""
    if isinstance(lengths, torch.Tensor):
        t = lengths.clone().detach().long().cpu()
    else:
        t = torch.tensor(lengths, dtype=torch.long)
    return torch.clamp(t, min=1, max=seq_len)


class DeepfakeDetectorLSTM(nn.Module):
    """LSTM-based detector with pack_padded_sequence and masked attention."""

    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()

        # cuDNN 7.6 (PyTorch 1.6+cu101) requires bidirectional LSTM input size
        # to be a multiple of 8.  Project to the next multiple of 8 if needed.
        lstm_input_dim = ((input_dim + 7) // 8) * 8
        self.input_proj = (
            nn.Linear(input_dim, lstm_input_dim, bias=False)
            if lstm_input_dim != input_dim else nn.Identity()
        )
        if lstm_input_dim != input_dim:
            print(f"[LSTM] input projection: {input_dim} → {lstm_input_dim} "
                  f"(cuDNN alignment fix)")

        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Attention scoring — Softmax applied manually so we can mask padding.
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def _attend(self, lstm_out: torch.Tensor, lengths=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute masked attention weights and context vector.

        Returns:
            attended: (batch, hidden*2) context vector
            attn_weights: (batch, seq_len) normalised weights (for visualisation)
        """
        scores = self.attn_proj(lstm_out).squeeze(-1)  # (batch, seq_len)
        if lengths is not None:
            pad_mask = _make_padding_mask(lengths, lstm_out.size(1), lstm_out.device)
            scores = scores.masked_fill(pad_mask, float('-inf'))
        attn_weights = torch.softmax(scores, dim=1)
        # Guard against all-padding edge case (produces NaN from -inf softmax).
        # nan_to_num is PyTorch >= 1.8; use where() for 1.6 compatibility.
        attn_weights = torch.where(
            torch.isnan(attn_weights),
            torch.zeros_like(attn_weights),
            attn_weights,
        )
        attended = torch.sum(lstm_out * attn_weights.unsqueeze(-1), dim=1)
        return attended, attn_weights

    def forward(self, x, lengths=None):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)           # → (batch, seq_len, lstm_input_dim)
        self.lstm.flatten_parameters()   # keep weights contiguous for cuDNN

        if lengths is not None:
            packed = pack_padded_sequence(
                x, _to_lengths_cpu(lengths, x.size(1)),
                batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.size(1)
            )
        else:
            lstm_out, _ = self.lstm(x)

        attended, _ = self._attend(lstm_out, lengths)
        return self.classifier(attended)

    def forward_with_attention(
        self, x, lengths=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Same as forward but also returns attention weights (batch, seq_len).

        Used by LSTMAttentionVisualizer so visualisation exactly mirrors training.
        """
        x = self.input_proj(x)
        self.lstm.flatten_parameters()

        if lengths is not None:
            packed = pack_padded_sequence(
                x, _to_lengths_cpu(lengths, x.size(1)),
                batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.size(1)
            )
        else:
            lstm_out, _ = self.lstm(x)

        attended, attn_weights = self._attend(lstm_out, lengths)
        logits = self.classifier(attended)
        return logits, attn_weights


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017).

    Adds fixed sin/cos encodings to a (batch, seq_len, d_model) tensor.
    No learnable parameters — safe to load into any checkpoint.
    """

    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class DeepfakeDetectorTransformer(nn.Module):
    """Transformer-based detector with sinusoidal PE, padding masks, and masked pooling."""

    def __init__(self, input_dim: int, d_model: int = 256,
                 nhead: int = 8, num_layers: int = 4, dropout: float = 0.3):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead}). "
                f"Use --hidden-dim that is a multiple of {nhead}."
            )

        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model, max_len=200)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)
        )

    def forward(self, x, lengths=None):
        # x: (batch, seq_len, input_dim)
        x = self.embedding(x)     # (batch, seq_len, d_model)
        x = self.pos_encoder(x)   # adds sinusoidal position signal

        src_key_padding_mask = None
        if lengths is not None:
            # (batch, seq_len) — True marks positions to ignore
            src_key_padding_mask = _make_padding_mask(lengths, x.size(1), x.device)

        x = x.transpose(0, 1)   # (seq_len, batch, d_model)  — PyTorch convention
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        x = x.transpose(0, 1)   # (batch, seq_len, d_model)

        # Masked mean pooling: average only over valid (non-padding) frames
        if src_key_padding_mask is not None:
            valid = (~src_key_padding_mask).unsqueeze(-1).float()  # (batch, seq_len, 1)
            x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            x = x.mean(dim=1)

        return self.classifier(x)


def train_epoch(model: nn.Module, dataloader: DataLoader,
                criterion, optimizer, device: torch.device,
                scaler: Optional['torch.cuda.amp.GradScaler'] = None) -> float:
    """Train for one epoch, optionally with AMP mixed precision."""
    model.train()
    total_loss = 0
    use_amp = scaler is not None

    for batch in tqdm(dataloader, desc="Training"):
        features = batch['features'].to(device)
        labels   = batch['label'].to(device)
        lengths  = batch['num_frames']

        optimizer.zero_grad()

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(features, lengths)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(features, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model: nn.Module, dataloader: DataLoader,
             criterion, device: torch.device) -> Tuple[float, Dict]:
    """Evaluate model."""
    model.eval()
    total_loss = 0
    all_preds  = []
    all_labels = []
    all_probs  = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            features = batch['features'].to(device)
            labels   = batch['label'].to(device)
            lengths  = batch['num_frames']

            outputs = model(features, lengths)
            loss    = criterion(outputs, labels)
            
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    auc = roc_auc_score(all_labels, all_probs)
    
    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }
    
    return avg_loss, metrics


def plot_training_history(history: Dict, save_path: str):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # F1 Score
    axes[1, 0].plot(history['val_f1'], label='Validation F1')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].set_title('Validation F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # AUC
    axes[1, 1].plot(history['val_auc'], label='Validation AUC')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('AUC')
    axes[1, 1].set_title('Validation AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Train deepfake detector using SMPL-X parameters'
    )
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Directory containing processed video parameters')
    parser.add_argument('--real-subdir', type=str, default='real',
                       help='Subdirectory name for real videos')
    parser.add_argument('--fake-subdir', type=str, default='fake',
                       help='Subdirectory name for AI-generated videos')
    parser.add_argument('--model-type', type=str, default='lstm',
                       choices=['lstm', 'transformer'],
                       help='Model architecture to use')
    parser.add_argument('--max-frames', type=int, default=100,
                       help='Maximum frames per video')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--num-workers', type=int, default=0,
                       help='DataLoader worker processes (default 0: dataset is '
                            'fully cached in RAM so workers add no benefit and '
                            'cause CUDA context races on Windows with PyTorch 1.6)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--hidden-dim', type=int, default=256,
                       help='Hidden dimension size')
    parser.add_argument('--num-layers', type=int, default=2,
                       help='Number of layers (recommended: 2 for LSTM, 4 for Transformer)')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--output-dir', type=str, default='detector_output',
                       help='Output directory for model and results')
    parser.add_argument('--test-split', type=float, default=0.2,
                       help='Test set split ratio')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='Validation set split ratio')
    parser.add_argument('--early-stop-patience', type=int, default=10,
                       help='Stop training if val F1 does not improve for this many epochs '
                            '(0 = disabled)')
    parser.add_argument('--add-derivatives', action='store_true',
                       help=f'Append per-frame velocity and acceleration '
                            f'(1st- and 2nd-order temporal differences) alongside originals, '
                            f'tripling input_dim to {FEATURE_DIM_WITH_DERIVATIVES}. '
                            f'Mutually exclusive with --motion-features.')
    parser.add_argument('--motion-features', action='store_true',
                       help=f'Use motion-only features (recommended). '
                            f'global_orient is normalised relative to frame 0 to remove '
                            f'camera orientation bias; all pose params are replaced with '
                            f'velocity (Δ pose) and acceleration (Δ² pose); betas are kept '
                            f'as absolute values. Input dim becomes {FEATURE_DIM_MOTION}. '
                            f'Mutually exclusive with --add-derivatives. '
                            f'Requires retraining from scratch.')

    args = parser.parse_args()

    if args.add_derivatives and args.motion_features:
        parser.error("--add-derivatives and --motion-features are mutually exclusive.")

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        # benchmark=True causes CUDNN_STATUS_BAD_PARAM on PyTorch 1.6 bidirectional
        # LSTM + dropout — cuDNN selects a buggy kernel during its profiling phase.
        torch.backends.cudnn.benchmark = False
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    real_dir = osp.join(args.data_dir, args.real_subdir)
    fake_dir = osp.join(args.data_dir, args.fake_subdir)
    
    real_files = [osp.join(real_dir, f, 'all_frame_params.npz') 
                  for f in os.listdir(real_dir) 
                  if osp.isdir(osp.join(real_dir, f))]
    fake_files = [osp.join(fake_dir, f, 'all_frame_params.npz') 
                  for f in os.listdir(fake_dir) 
                  if osp.isdir(osp.join(fake_dir, f))]
    
    all_files = real_files + fake_files
    all_labels = [0] * len(real_files) + [1] * len(fake_files)
    
    print(f"Found {len(real_files)} real videos and {len(fake_files)} fake videos")
    
    # Split data
    train_val_files, test_files, train_val_labels, test_labels = train_test_split(
        all_files, all_labels, test_size=args.test_split, random_state=42, stratify=all_labels
    )
    
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_val_files, train_val_labels, 
        test_size=args.val_split / (1 - args.test_split),
        random_state=42, stratify=train_val_labels
    )
    
    # Compute normalization statistics from the training split only
    print("Computing per-feature normalization statistics from training set...")
    norm_mean, norm_std = compute_normalization_stats(
        train_files, max_frames=args.max_frames
    )
    print(f"  mean  range: [{norm_mean.min():.4f}, {norm_mean.max():.4f}]")
    print(f"  std   range: [{norm_std.min():.4f},  {norm_std.max():.4f}]")

    # Create datasets — val/test receive the same stats so they are scaled
    # identically to the training data (no data leakage)
    train_dataset = VideoParameterDataset(
        train_files, train_labels, args.max_frames, augment=True,
        norm_mean=norm_mean, norm_std=norm_std,
        add_derivatives=args.add_derivatives,
        use_motion_features=args.motion_features,
    )
    val_dataset = VideoParameterDataset(
        val_files, val_labels, args.max_frames,
        norm_mean=norm_mean, norm_std=norm_std,
        add_derivatives=args.add_derivatives,
        use_motion_features=args.motion_features,
    )
    test_dataset = VideoParameterDataset(
        test_files, test_labels, args.max_frames,
        norm_mean=norm_mean, norm_std=norm_std,
        add_derivatives=args.add_derivatives,
        use_motion_features=args.motion_features,
    )

    # Input dimension is determined by the schema (and derivative flag);
    # verify the first sample agrees so mismatches are caught early.
    sample = train_dataset[0]
    input_dim = sample['features'].shape[1]
    if args.motion_features:
        expected_dim = FEATURE_DIM_MOTION
        dim_note = " (pose velocity + acceleration + absolute betas)"
    elif args.add_derivatives:
        expected_dim = FEATURE_DIM_WITH_DERIVATIVES
        dim_note = " (original + velocity + acceleration)"
    else:
        expected_dim = FEATURE_DIM
        dim_note = ""
    if input_dim != expected_dim:
        raise RuntimeError(
            f"First training sample has feature dim {input_dim} but "
            f"expected {expected_dim}. Check feature_utils.py and your data."
        )
    print(f"Input feature dimension: {input_dim}{dim_note}")
    
    # Create dataloaders.
    # pin_memory only helps when workers are pre-fetching; with num_workers=0
    # it adds allocation cost with no benefit, so we gate it on both conditions.
    pin = (device.type == 'cuda') and (args.num_workers > 0)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )
    
    # Create model
    print(f"Creating {args.model_type} model...")
    if args.model_type == 'lstm':
        model = DeepfakeDetectorLSTM(
            input_dim, args.hidden_dim, args.num_layers, args.dropout
        )
    else:
        model = DeepfakeDetectorTransformer(
            input_dim, args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout
        )
    
    model = model.to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    # AMP requires cuDNN FP16 LSTM input size to be a multiple of 8.
    # FEATURE_DIM=500 is not a multiple of 8, which causes CUDNN_STATUS_BAD_PARAM
    # on PyTorch 1.6. Disable AMP; the GTX 1660 Ti has no Tensor Cores so the
    # compute benefit would be negligible anyway.
    scaler = None
    print("AMP disabled (PyTorch 1.6 + non-multiple-of-8 input dim)")
    
    # Training loop
    print("Starting training...")
    history = {
        'train_loss': [], 'val_loss': [],
        'val_accuracy': [], 'val_precision': [],
        'val_recall': [], 'val_f1': [], 'val_auc': []
    }
    
    best_val_f1 = 0
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        # Update history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['val_precision'].append(val_metrics['precision'])
        history['val_recall'].append(val_metrics['recall'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}")
        
        # Save best model / early stopping
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'model_config': {
                    'input_dim': input_dim,
                    'hidden_dim': args.hidden_dim,
                    'num_layers': args.num_layers,
                    'dropout': args.dropout,
                    'model_type': args.model_type
                },
                'norm_stats': {
                    'mean': norm_mean.tolist(),
                    'std':  norm_std.tolist(),
                },
                'add_derivatives': args.add_derivatives,
                'use_motion_features': args.motion_features,
            }, osp.join(args.output_dir, 'best_model.pth'))
            print(f"Saved best model (F1: {best_val_f1:.4f})")
        else:
            epochs_no_improve += 1
            if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
                print(f"\nEarly stopping: val F1 did not improve for "
                      f"{args.early_stop_patience} consecutive epochs.")
                break

    # Evaluate on test set
    print("\nEvaluating on test set...")
    checkpoint = torch.load(osp.join(args.output_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Results:")
    print(f"Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1 Score: {test_metrics['f1']:.4f}")
    print(f"AUC: {test_metrics['auc']:.4f}")
    
    # Save results
    results = {
        'test_metrics': test_metrics,
        'history': history,
        'args': vars(args)
    }
    
    with open(osp.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training history
    plot_training_history(history, osp.join(args.output_dir, 'training_history.png'))
    
    print(f"\nTraining complete! Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()