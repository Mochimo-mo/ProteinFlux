"""
Composed enhanced training manager.

``EnhancedTrainingManager`` is assembled from the mixins defined across the
``utils.training_manager`` package. Each mixin contributes a disjoint set of
methods, so the composed class exposes every original method exactly once.
"""

from utils.training_manager.manager_setup import TrainingManagerSetupMixin
from utils.training_manager.manager_loop import TrainingLoopMixin
from utils.training_manager.manager_regularization import RegularizationMixin
from utils.training_manager.manager_validation import ValidationMixin
from utils.training_manager.manager_loss import LossMixin
from utils.training_manager.manager_history import HistoryMixin


class EnhancedTrainingManager(
    TrainingManagerSetupMixin,
    TrainingLoopMixin,
    RegularizationMixin,
    ValidationMixin,
    LossMixin,
    HistoryMixin,
):
    """Enhanced training manager implementing the end-to-end training workflow with verbose logs."""
    pass
