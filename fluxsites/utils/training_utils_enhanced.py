"""
Enhanced training management utilities.

This module is a thin facade over the ``utils.training_manager`` package. The
implementation was split into mixins and standalone modules so that every source
file stays under the 1500-line limit, while all previously importable names remain
available from this import path.
"""

import os
import time
import json
import math
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    precision_score, recall_score, f1_score, fbeta_score, roc_auc_score,
    matthews_corrcoef, precision_recall_curve, auc, confusion_matrix,
    balanced_accuracy_score
)

from utils.training_manager.tensor_range_observer import (
    TensorRangeObserver,
    _try_import_tensorboard,
    check_gpu_memory,
    HAS_TENSORBOARD,
    SummaryWriter,
)
from utils.training_manager.losses import EnhancedLoss
from utils.training_manager.weight_scheduler import AdaptiveWeightScheduler
from utils.training_manager.manager_setup import (
    SCHEDULER_ALIASES,
    HAS_DROPOUT_SCHEDULER,
    DropoutScheduler,
)
from utils.training_manager.manager import EnhancedTrainingManager

__all__ = [
    # Core domain API (previously defined in this module).
    'EnhancedTrainingManager',
    'TensorRangeObserver',
    'EnhancedLoss',
    'AdaptiveWeightScheduler',
    'check_gpu_memory',
    '_try_import_tensorboard',
    'SCHEDULER_ALIASES',
    'HAS_TENSORBOARD',
    'SummaryWriter',
    'HAS_DROPOUT_SCHEDULER',
    'DropoutScheduler',
]
