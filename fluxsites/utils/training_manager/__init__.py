"""
Training manager subpackage.

Re-exports the public names that used to live in ``utils.training_utils_enhanced``
so that subpackages expose a stable import surface.
"""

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
    'EnhancedTrainingManager',
    'TensorRangeObserver',
    'EnhancedLoss',
    'AdaptiveWeightScheduler',
    'check_gpu_memory',
    '_try_import_tensorboard',
    'HAS_TENSORBOARD',
    'SummaryWriter',
    'SCHEDULER_ALIASES',
    'HAS_DROPOUT_SCHEDULER',
    'DropoutScheduler',
]
