"""Author MF-MOS Movable supervision; MOS remains binary.

The vendored sources and GPL-3.0 license are in third_party/mfmos. Targets
use the author IDs 0=ignore, 1=unmovable, 2=movable. The NLL/Lovasz formula
and rank-local DDP reduction match the executed author Trainer.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import yaml

REFERENCE_ROOT = Path(__file__).resolve().parents[2] / 'third_party' / 'mfmos'


@lru_cache(None)
def author_module(name):
    module_name = '_mfmos_author_' + name
    spec = importlib.util.spec_from_file_location(module_name, REFERENCE_ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def author_movable_weights():
    # Reproduce the float32 accumulation and epsilon from Trainer.set_loss_weight.
    data = yaml.safe_load((REFERENCE_ROOT / 'semantic-kitti-mos.raw.yaml').read_text())
    content = torch.zeros(3, dtype=torch.float32, device='cpu')
    for label, frequency in data['content'].items():
        content[data['movable_learning_map'][label]] += frequency
    weights = 1 / (content + .001)
    weights[0] = 0
    return weights


class MFMOSMovableLoss(nn.Module):
    """Original softmax/clamp/log/double-NLL + original Lovasz(ignore=0)."""
    ignore_index = 0
    lovasz_weight = 1.
    author_rank_local_reduction = True
    non_movable_index = 1
    movable_index = 2

    def __init__(self):
        super().__init__()
        self.register_buffer('weight', author_movable_weights())
        self.lovasz = author_module('lovasz_softmax').Lovasz_softmax(ignore=0)

    def components(self, logits, target):
        if logits.ndim != 4 or logits.shape[1] != 3 or target.shape != logits.shape[:1] + logits.shape[2:]:
            raise ValueError('MF-MOS Movable requires logits [B,3,H,W], targets [B,H,W]')
        if target.dtype != torch.long or ((target < 0) | (target > 2)).any():
            raise ValueError('MF-MOS Movable targets must be int64 in {0,1,2}')
        if not (target != 0).any():
            # The author loss is undefined on an entirely ignored batch.
            # Keep its graph connected, without NaNs or a DDP rank skipping backward.
            zero = logits.reshape(-1)[:0].sum()
            return dict(loss_ce=zero, loss_lovasz=zero, loss_total=zero)
        probabilities = logits.softmax(1)
        ce = F.nll_loss(probabilities.clamp(min=1e-8).log().double(), target,
                        weight=self.weight.double()).float()
        # Upstream flatten_probas squeezes P=1 to a vector. Duplicating the
        # sole valid pixel leaves the one-pixel Lovasz and its gradient intact.
        if int((target != 0).sum()) == 1:
            selected = probabilities.movedim(1, -1)[target != 0]
            probabilities = selected.reshape(1, 3, 1, 1).expand(1, 3, 1, 2)
            target = target[target != 0].reshape(1, 1, 1).expand(1, 1, 2).contiguous()
        lovasz = self.lovasz(probabilities, target)
        return dict(loss_ce=ce, loss_lovasz=lovasz, loss_total=ce + lovasz)

    def forward(self, logits, target):
        return self.components(logits, target)['loss_total']


def movable_counts(prediction, target):
    """Author IoU removes BOTH the ignore row and column; expose discarded preds.

    The additional counter makes class-0 predictions on labeled pixels visible,
    instead of silently crediting them as unmovable in a binary metric.
    """
    from helper.mos_eval_utils import compute_counts_from_pred_target
    valid = target != 0
    accepted = valid & (prediction != 0)
    binary_target = (target - 1).masked_fill(~accepted, -1)
    counts = compute_counts_from_pred_target(prediction - 1, binary_target)
    counts['ignored_predictions_on_labeled_pixels'] = int((valid & (prediction == 0)).sum())
    return counts
