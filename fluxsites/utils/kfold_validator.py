"""Utilities for K-fold cross-validation and model evaluation.

This module is a thin facade kept for backward compatibility. The
implementation now lives in the :mod:`utils.kfold` subpackage, which splits the
former monolithic ``KFoldValidator`` into responsibility-focused mixins that are
composed back together by ``utils.kfold.validator.KFoldValidator``.
"""

import logging

from utils.kfold.validator import KFoldValidator
from utils.kfold import (
    KFoldCalibrationMixin,
    KFoldEnsembleMixin,
    KFoldReportingMixin,
    KFoldSplitMixin,
    KFoldTrainMixin,
)

LOGGER = logging.getLogger(__name__)

try:
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:  # pragma: no cover - plotting is optional
    HAS_MATPLOTLIB = False
    fm = None
    plt = None

__all__ = [
    "KFoldValidator",
    "KFoldSplitMixin",
    "KFoldTrainMixin",
    "KFoldCalibrationMixin",
    "KFoldEnsembleMixin",
    "KFoldReportingMixin",
    "LOGGER",
    "HAS_MATPLOTLIB",
    "fm",
    "plt",
]
