#!/usr/bin/env python3
"""Evaluate the opt-in 3-class residual reference with original author KNN."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from helper.mfmos_reference_training import evaluate_checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dataset-root', type=Path, help='Directory containing sequence 00, 01, ...')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.output_dir, torch.device(args.device),
                        max_frames=args.max_frames, dataset_root=args.dataset_root)
