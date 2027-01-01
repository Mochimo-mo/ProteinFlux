from trainer.setup_mixin import TrainingSetupMixin
from trainer.data_prep_mixin import TrainingDataPrepMixin
from trainer.data_loading_mixin import TrainingDataLoadingMixin
from trainer.model_mixin import TrainingModelMixin
from trainer.calibration_mixin import TrainingCalibrationMixin
from trainer.evaluation_mixin import TrainingEvaluationMixin
from trainer.kfold_mixin import TrainingKFoldMixin
from trainer.run_mixin import TrainingRunMixin


class EnhancedPTMsTrainer(
    TrainingSetupMixin,
    TrainingDataPrepMixin,
    TrainingDataLoadingMixin,
    TrainingModelMixin,
    TrainingCalibrationMixin,
    TrainingEvaluationMixin,
    TrainingKFoldMixin,
    TrainingRunMixin,
):
    """
    Enhanced PTM prediction trainer.
    Integrates training logging, visualization, and metric computation.
    """
