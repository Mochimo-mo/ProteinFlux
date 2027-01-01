"""Trainer subpackage for the Enhanced PTM prediction pipeline."""
from trainer.helpers import adjust_cross_attention_hyperparams
from trainer.kfold_data_manager import TrainerKFoldDataManager
from trainer.trainer import EnhancedPTMsTrainer
from trainer.cli import parse_arguments, main

__all__ = [
    'EnhancedPTMsTrainer',
    'TrainerKFoldDataManager',
    'parse_arguments',
    'main',
    'adjust_cross_attention_hyperparams',
]
