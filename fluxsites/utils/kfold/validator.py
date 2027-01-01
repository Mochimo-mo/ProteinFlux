"""Composed K-fold validator assembled from responsibility mixins.

The behaviour is identical to the former monolithic ``KFoldValidator``
implementation: every method is defined on exactly one mixin and this class
merely composes them through multiple inheritance.
"""

from utils.kfold.calibration_mixin import KFoldCalibrationMixin
from utils.kfold.ensemble_mixin import KFoldEnsembleMixin
from utils.kfold.reporting_mixin import KFoldReportingMixin
from utils.kfold.split_mixin import KFoldSplitMixin
from utils.kfold.train_mixin import KFoldTrainMixin


class KFoldValidator(
    KFoldSplitMixin,
    KFoldTrainMixin,
    KFoldCalibrationMixin,
    KFoldEnsembleMixin,
    KFoldReportingMixin,
):
    """K-fold validator implementing the training and evaluation workflow."""
