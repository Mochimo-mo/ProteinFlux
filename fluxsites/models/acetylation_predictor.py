import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import math
import warnings
import logging

# Import matplotlib and seaborn only when needed to avoid dependency issues
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError as e:
    HAS_PLOTTING = False
    plt = None
    sns = None
    logging.warning("Failed to import visualization libraries: %s", e)
except Exception as e:
    HAS_PLOTTING = False
    plt = None
    sns = None
    logging.warning("Error importing visualization libraries: %s", e)

# Set up logging
logger = logging.getLogger("acetylation_predictor")

# The predictor implementations previously defined in this file now live in the
# models.predictors subpackage. They are imported first so that the concrete
# class names are bound in this module's namespace before the `utils` imports
# further down execute: utils/__init__ -> utils.model_utils imports this module
# (models.acetylation_predictor), so binding the classes first avoids the
# pre-existing circular-import failure on `from models.acetylation_predictor
# import AcetylationPredictor, DualBranchFusionPredictor`.
from models.predictors.interpretability import InterpretabilityModule
from models.predictors.ablation_wrapper import AblationWrapper
from models.predictors.dual_branch import DualBranchFusionPredictor
from models.predictors.acetylation_model import AcetylationPredictionModel
from models.predictors.multi_task_loss import MultiTaskLoss
from models.predictors.acetylation_predictor import AcetylationPredictor

# Everything below was module-level in the original single-file module and is
# re-exported here so that existing imports keep working unchanged.
from models.dual_branch_modules import (
    SequenceTower,
    StructureTower,
    GatedFusionModule,
    SequenceContextEncoder,
    StructureContextEncoder,
    CrossModalFusionLayer,
    AdaptiveGating,
    ProjectionHead,
    masked_mean
)
from models.enhanced_components import (
    EnhancedAttentionModule,
    MultiScaleFusionNetwork,
    DynamicFeatureSelector
)
from models.encoders import (
    MultiModalFusion,
    ProjectionLayer,
    ProteinSequenceEncoder,
    ProteinStructureEncoder,
    AcetylationInfoEncoder
)
from models.reinforcement import RLClassifier, BERTBiLSTMRLClassifier

try:
    from utils.adaptive_dropout import create_adaptive_dropout_layer
except ImportError:
    create_adaptive_dropout_layer = None
from utils.enhanced_loss import FocalLoss, SupervisedContrastiveLoss

__all__ = [
    "torch", "nn", "F",
    "Any", "Dict", "List", "Optional", "Tuple",
    "create_adaptive_dropout_layer",
    "SequenceTower", "StructureTower", "GatedFusionModule",
    "SequenceContextEncoder", "StructureContextEncoder", "CrossModalFusionLayer",
    "AdaptiveGating", "ProjectionHead", "masked_mean",
    "EnhancedAttentionModule", "MultiScaleFusionNetwork", "DynamicFeatureSelector",
    "MultiModalFusion", "ProjectionLayer", "ProteinSequenceEncoder",
    "ProteinStructureEncoder", "AcetylationInfoEncoder",
    "RLClassifier", "BERTBiLSTMRLClassifier",
    "FocalLoss", "SupervisedContrastiveLoss",
    "plt", "sns", "HAS_PLOTTING", "logger",
    "InterpretabilityModule", "AcetylationPredictor", "AblationWrapper",
    "DualBranchFusionPredictor", "AcetylationPredictionModel", "MultiTaskLoss",
]
