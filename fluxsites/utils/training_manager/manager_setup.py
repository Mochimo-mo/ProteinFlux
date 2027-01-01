"""
Training-manager setup mixin.

Holds ``__init__`` and the one-time setup helpers (logger, TensorBoard, loss
config, early stopping, dropout caching). Method bodies are moved verbatim from
``utils.training_utils_enhanced``.
"""

import os
import logging

import torch
import torch.nn as nn

import utils.training_manager.tensor_range_observer as tensor_range_observer
from utils.training_manager.tensor_range_observer import TensorRangeObserver
from utils.training_manager.losses import EnhancedLoss
from utils.training_manager.weight_scheduler import AdaptiveWeightScheduler

# Optional adaptive-dropout scheduler.
try:
    from utils.adaptive_dropout import DropoutScheduler
    HAS_DROPOUT_SCHEDULER = True
except ImportError:
    HAS_DROPOUT_SCHEDULER = False
    DropoutScheduler = None


SCHEDULER_ALIASES = {
    'cosineannealing': 'cosine',
    'cosineannealinglr': 'cosine',
    'cosine_warm_restart': 'cosine_warm_restarts',
    'cosine_warm_restarts': 'cosine_warm_restarts',
    'cosinewarmrestarts': 'cosine_warm_restarts',
    'cosine_with_warmup': 'warmup_cosine',
    'cosine-warmup': 'warmup_cosine',
    'cosinewarmup': 'warmup_cosine',
    'cosine_warmup': 'warmup_cosine',
    'one_cycle': 'onecycle'
}


class TrainingManagerSetupMixin:
    """Setup/init helpers for the enhanced training manager."""

    def __init__(self, model, config, train_loader, val_loader, optimizer, scheduler, device, output_dir):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = output_dir
        
        # Logging.
        self.logger = self._setup_logger()
        
        # TensorBoard.
        self.tb_writer = self._setup_tensorboard()
        
        # Loss configuration.
        self._setup_loss_config()
        
        # Early stopping.
        self._setup_early_stopping()
        
        # Training history.
        self.training_history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': [],
            'val_precision': [], 'val_recall': [], 'val_mcc': [], 'val_auprc': []
        }

        # Adaptive dropout scheduler.
        self.dropout_scheduler = None
        if HAS_DROPOUT_SCHEDULER and self.config.get('adaptive_dropout', True):
            try:
                self.dropout_scheduler = DropoutScheduler(self.model, self.config)
                self.logger.info(" Initialize Dropout ")
            except Exception as e:
                self.logger.warning(f"InitializeDropout Failed: {e}")
                self.dropout_scheduler = None

        # Cache standard Dropout layers to support stage-wise regularization adjustments.
        self._dropout_layers = []
        self._dropout_base_rates = {}
        self._cache_dropout_layers()

        # NaN/Inf debugging observer
        self.nan_observer = TensorRangeObserver(
            model=self.model,
            logger=self.logger,
            output_dir=self.output_dir,
            config=self.config,
        )

        # Mixup and random masking.
        self.use_mixup = bool(self.config.get('use_mixup', False))
        self.mixup_alpha = float(self.config.get('mixup_alpha', 0.2))
        self.mixup_prob = float(self.config.get('mixup_prob', 0.0))
        self.random_mask_prob = float(self.config.get('random_mask_prob', 0.0))
        self.random_mask_scale = float(self.config.get('random_mask_scale', 0.0))
        self.random_mask_apply_to_structure = bool(self.config.get('random_mask_apply_to_structure', True))
        self.random_mask_apply_to_local = bool(self.config.get('random_mask_apply_to_local', True))

        # Gradient accumulation and clipping.
        self.grad_accum_steps = max(1, int(self.config.get('grad_accum_steps', 1)))
        
        # Automatic mixed precision (AMP).
        self.use_amp = bool(self.config.get('use_amp', False))
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        if self.use_amp:
            self.logger.info(" Enable (AMP) Training")

        gradient_clip = self.config.get('gradient_clip_val', None)
        try:
            self.gradient_clip_val = float(gradient_clip) if gradient_clip is not None else None
        except (TypeError, ValueError):
            self.gradient_clip_val = None
        if self.gradient_clip_val is not None and self.gradient_clip_val <= 0:
            self.gradient_clip_val = None

        # Weight decay warmup.
        self.weight_decay_warmup_steps = int(self.config.get('weight_decay_warmup_steps', 0))
        self.weight_decay_warmup_init = float(self.config.get('weight_decay_warmup_init', 0.0))
        self._target_weight_decays = [group.get('weight_decay', self.config.get('weight_decay', 0.0)) for group in self.optimizer.param_groups]
        self._base_target_weight_decays = list(self._target_weight_decays)
        wd_final_cfg = self.config.get('weight_decay_warmup_final')
        self.weight_decay_warmup_final = float(wd_final_cfg) if wd_final_cfg is not None else None
        if self.weight_decay_warmup_final is None and self.config.get('weight_decay') is not None:
            self.weight_decay_warmup_final = float(self.config.get('weight_decay'))
        if self.weight_decay_warmup_final is None and self._target_weight_decays:
            self.weight_decay_warmup_final = float(self._target_weight_decays[0])
        if self.weight_decay_warmup_final is None:
            self.weight_decay_warmup_final = 0.0
        self._base_weight_decay_final = float(self.weight_decay_warmup_final)
        if self.weight_decay_warmup_steps > 0:
            self.logger.info(
                f"Enable Warmup: steps={self.weight_decay_warmup_steps}, "
                f"start={self.weight_decay_warmup_init}, target≈{self.weight_decay_warmup_final}"
            )
            for idx, group in enumerate(self.optimizer.param_groups):
                target = self._target_weight_decays[idx]
                if target == 0.0 and self.weight_decay_warmup_final:
                    target = self.weight_decay_warmup_final
                    self._target_weight_decays[idx] = target
                group['weight_decay'] = self.weight_decay_warmup_init

        # Scheduler info.
        scheduler_config_name = self.config.get('scheduler_normalized', self.config.get('scheduler', 'cosine')) if self.config else 'cosine'
        scheduler_name = str(scheduler_config_name).lower()
        self.scheduler_type = SCHEDULER_ALIASES.get(scheduler_name, scheduler_name)
        if self.scheduler is None:
            self.scheduler_type = None
        self.scheduler_step_on_batch = self.scheduler_type in {'onecycle', 'warmup_cosine'}
        self.global_step = 0

        # Threshold tuning constraints.
        self.threshold_min_precision = float(self.config.get('threshold_min_precision', 0.0)) if self.config else 0.0
        self.threshold_min_specificity = float(self.config.get('threshold_min_specificity', 0.0)) if self.config else 0.0
        self.threshold_min_recall = float(self.config.get('threshold_min_recall', 0.0)) if self.config else 0.0

        # Stage-wise training configuration.
        self.structure_warmup_epochs = int(self.config.get('structure_warmup_epochs', 0)) if self.config else 0
        full_epoch = self.config.get('full_finetune_epoch') if self.config else None
        try:
            self.full_finetune_epoch = int(full_epoch) if full_epoch is not None else None
        except (TypeError, ValueError):
            self.full_finetune_epoch = None
        self._current_stage = None
        
        # Adaptive weight scheduler.
        self.adaptive_weight_scheduler = None
    
    def _setup_logger(self):
        """Create a logger using a format aligned with the original script."""
        logger = logging.getLogger("train_advanced")
        logger.setLevel(logging.INFO)
        
        # Clear existing handlers.
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # Create log directory.
        log_dir = os.path.join(self.output_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        # File handler.
        file_handler = logging.FileHandler(os.path.join(log_dir, 'training.log'))
        file_formatter = logging.Formatter('%(asctime)s - train_advanced - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # Console handler.
        console_handler = logging.StreamHandler()
        console_formatter = logging.Formatter('%(message)s')  # Simplified console formatter
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
        
        return logger
    
    def _setup_tensorboard(self):
        """Set up TensorBoard."""
        # Try importing TensorBoard.
        if tensor_range_observer._try_import_tensorboard():
            tb_log_dir = os.path.join(self.output_dir, 'tensorboard', 'version_0')
            os.makedirs(tb_log_dir, exist_ok=True)
            return tensor_range_observer.SummaryWriter(log_dir=tb_log_dir)
        else:
            self.logger.warning("TensorBoardUnavailable,SkipTensorBoard ")
            return None
    
    def _setup_loss_config(self):
        """Set up loss configuration."""
        self.loss_config = {
            'use_focal_loss': self.config.get('use_focal_loss', True),
            'use_label_smoothing': self.config.get('use_label_smoothing', True),
            'loss_combination_weight': self.config.get('loss_combination_weight', 0.7),
            'focal_alpha': self.config.get('focal_alpha', 0.25),
            'focal_gamma': self.config.get('focal_gamma', 1.5),
            'label_smoothing': self.config.get('label_smoothing', 0.05),
            'use_class_weights': self.config.get('use_class_weights', True),
            'use_mcc_loss': self.config.get('use_mcc_loss', False),
            'mcc_loss_weight': self.config.get('mcc_loss_weight', 0.5),
            'use_contrastive_loss': self.config.get('use_contrastive_loss', False),
            'contrastive_loss_weight': self.config.get('contrastive_loss_weight', 0.1),
            'use_adaptive_weighting': self.config.get('use_adaptive_weighting', False)
        }

        # Initialize EnhancedLoss
        self.enhanced_loss = EnhancedLoss(
            alpha=self.loss_config['focal_alpha'], 
            gamma=self.loss_config['focal_gamma']
        )
        
        # Initialize AdaptiveWeightScheduler
        if self.loss_config['use_adaptive_weighting']:
            # Assume 2 classes for now, or get from config
            # Using simple [1.0, 1.0] initialization, logic will normalize it
            self.adaptive_weight_scheduler = AdaptiveWeightScheduler(
                initial_weights=[1.0, 1.0],
                adaptation_rate=self.config.get('adaptive_weight_rate', 0.01)
            )

        self.pos_weight = None
        if self.loss_config['use_class_weights']:
            pos_weight_value = self.config.get('pos_weight', 1.0)
            try:
                self.pos_weight = torch.tensor(float(pos_weight_value), dtype=torch.float32, device=self.device)
            except (TypeError, ValueError):
                self.logger.warning(f"pos_weight {pos_weight_value}, ")
                self.pos_weight = None
        self.loss_config['pos_weight'] = self.pos_weight

        # Log final loss-related configuration for debugging parameter wiring.
        pos_weight_display = None
        if isinstance(self.pos_weight, torch.Tensor):
            pos_weight_display = float(self.pos_weight.detach().cpu().item())
        elif self.pos_weight is not None:
            try:
                pos_weight_display = float(self.pos_weight)
            except (TypeError, ValueError):
                pos_weight_display = str(self.pos_weight)

        self.logger.info(
            " Config: "
            f"focal_loss={self.loss_config['use_focal_loss']} (alpha={self.loss_config['focal_alpha']}, gamma={self.loss_config['focal_gamma']}), "
            f"label_smoothing={self.loss_config['use_label_smoothing']} (ε={self.loss_config['label_smoothing']}), "
            f"mcc_loss={self.loss_config['use_mcc_loss']} (weight={self.loss_config['mcc_loss_weight']}), "
            f"loss_mix_weight={self.loss_config['loss_combination_weight']}, "
            f"pos_weight={pos_weight_display if pos_weight_display is not None else 'None'}"
        )
    
    def _setup_early_stopping(self):
        """Set up early stopping configuration."""
        self.early_stopping = {
            'use_early_stopping': self.config.get('use_early_stopping', True),  # Enabled by default
            'patience': self.config.get('early_stopping_patience', 10),  # Patience
            'min_delta': self.config.get('early_stopping_min_delta', 0.001),
            'monitor_metric': self.config.get('early_stopping_monitor', 'val_loss'),  # Metric to monitor
            'mode': self.config.get('early_stopping_mode', 'min'),  # "min" means lower is better
            'best_score': float('inf') if self.config.get('early_stopping_mode', 'min') == 'min' else float('-inf'),
            'counter': 0,
            'restore_best_weights': self.config.get('restore_best_weights', True),  # Restore best weights
            'verbose': self.config.get('early_stopping_verbose', True)
        }
        self.monitor_metric = self.early_stopping['monitor_metric']
    
    def _ensure_micro_env_precomputed(self, loader, name):
        """Ensure micro-environment features are precomputed for a dataset."""
        if not loader or not hasattr(loader, 'dataset'):
            return
            
        dataset = loader.dataset
        # Handle Subset if split was used
        if isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
            
        if hasattr(dataset, 'protein_store') and hasattr(dataset.protein_store, 'precompute_micro_environment'):
            if hasattr(dataset, 'data_frame') and 'uniprot_id' in dataset.data_frame.columns:
                self.logger.info(f" {name}.")
                try:
                    pids = dataset.data_frame['uniprot_id'].unique().tolist()
                    # Trigger pre-computation (it handles skipping if already done/cached)
                    dataset.protein_store.precompute_micro_environment(pids)
                except Exception as e:
                    self.logger.warning(f" {name}: {e}")

    def _cache_dropout_layers(self):
        """Cache standard Dropout layers for stage-wise tuning."""
        try:
            for module in self.model.modules():
                if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                    if module not in self._dropout_layers and hasattr(module, 'p'):
                        self._dropout_layers.append(module)
                        self._dropout_base_rates[module] = float(module.p)
            if self._dropout_layers:
                self.logger.info(f"Detected {len(self._dropout_layers)} Dropout layers for stage-wise tuning.")
        except Exception as exc:
            self.logger.warning(f"Failed to cache Dropout layers: {exc}")
