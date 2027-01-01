import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from utils.training_utils_enhanced import EnhancedTrainingManager
from utils.rl_training_manager import RLEnhancedTrainingManager
from models.cnn_model import CNNDualStreamPredictor
from typing import Any, Dict, List
from utils.optimizer_utils import create_optimizer, create_scheduler
from models.acetylation_predictor import AcetylationPredictor, DualBranchFusionPredictor
# Import visualization manager only when needed to avoid dependency issues
try:
    from utils.visualization_utils_enhanced import EnhancedVisualizationManager
    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    EnhancedVisualizationManager = None


class TrainingModelMixin:
    """Model construction, training and prediction mixin for :class:`EnhancedPTMsTrainer`."""

    def _move_batch_to_device(self, batch):
        if batch is None:
            return None

        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)

        if isinstance(batch, dict):
            return {key: self._move_batch_to_device(value) for key, value in batch.items()}

        if isinstance(batch, list):
            return [self._move_batch_to_device(item) for item in batch]

        if isinstance(batch, tuple):
            return tuple(self._move_batch_to_device(item) for item in batch)

        return batch

    def _extract_logits(self, outputs):
        if isinstance(outputs, torch.Tensor):
            return outputs

        if isinstance(outputs, dict):
            if 'logits' in outputs and isinstance(outputs['logits'], torch.Tensor):
                return outputs['logits']
            if 'predicted_outcome' in outputs and isinstance(outputs['predicted_outcome'], torch.Tensor):
                return outputs['predicted_outcome']
            if 'class_logits' in outputs and isinstance(outputs['class_logits'], torch.Tensor):
                return outputs['class_logits']
            for value in outputs.values():
                if isinstance(value, torch.Tensor):
                    return value
            raise ValueError("ModelOutput logits ")

        if isinstance(outputs, (list, tuple)):
            tensor_items = [item for item in outputs if isinstance(item, torch.Tensor)]
            if tensor_items:
                primary = tensor_items[0]
                # Special handling for multi-task outputs (class_logits, strength_logits)
                if (
                    len(tensor_items) >= 2
                    and primary.dim() == 2
                    and primary.size(-1) == 2
                    and tensor_items[1].dim() in (1, 2)
                ):
                    return primary
                return primary

            # If the tuple contains dicts, extract recursively
            dict_items = [item for item in outputs if isinstance(item, dict)]
            for item in dict_items:
                try:
                    return self._extract_logits(item)
                except ValueError:
                    continue

        raise ValueError(f" ModelOutput {type(outputs)} logits")

    def _collect_predictions(self, data_loader, apply_calibration=True, desc=None, collect_metadata=False):
        """Collect logits, probabilities, labels, and optional sample metadata for a given DataLoader."""
        self.model.eval()
        all_logits = []
        all_labels = []
        
        # Auxiliary-branch collection
        all_aux_seq_logits = []
        all_aux_struct_logits = []
        metadata_records = [] if collect_metadata else None

        iterator = data_loader
        if desc is not None:
            iterator = tqdm(data_loader, desc=desc)

        with torch.no_grad():
            for batch in iterator:
                batch = self._move_batch_to_device(batch)

                outputs = self.model(batch)
                logits = self._extract_logits(outputs)

                # Multi-task / two-class output [batch_size, 2]: select the
                # POSITIVE-class logit (index 1). The models producing a [B, 2]
                # head are trained with ``F.cross_entropy`` (class 1 = positive),
                # so index 1 is the positive class. Taking index 0 (the previous
                # behaviour) selected the negative class and inverted the
                # probability under the sigmoid/Platt calibration below.
                if logits.dim() == 2 and logits.size(-1) == 2:
                    logits = logits[:, 1]

                logits = logits.detach().cpu().numpy()
                label_tensor = batch['label'].detach().cpu()
                labels = label_tensor.numpy()
                batch_size = label_tensor.shape[0]

                all_logits.extend(logits.flatten())
                all_labels.extend(labels.flatten())
                if collect_metadata:
                    batch_metadata = self._extract_batch_metadata(batch, batch_size)
                    metadata_records.extend(batch_metadata)
                
                # Collect auxiliary-branch logits
                if isinstance(outputs, dict):
                    if 'aux_seq_logits' in outputs and outputs['aux_seq_logits'] is not None:
                        aux_seq = outputs['aux_seq_logits'].squeeze(-1).detach().cpu().numpy()
                        all_aux_seq_logits.extend(aux_seq.flatten())
                    
                    if 'aux_struct_logits' in outputs and outputs['aux_struct_logits'] is not None:
                        aux_struct = outputs['aux_struct_logits'].squeeze(-1).detach().cpu().numpy()
                        all_aux_struct_logits.extend(aux_struct.flatten())

        all_logits = np.array(all_logits)
        all_labels = np.array(all_labels)
        all_probabilities = self._apply_calibration(all_logits, apply_calibration)
        
        # Convert to NumPy arrays
        aux_results = {}
        if all_aux_seq_logits:
            aux_seq_logits = np.array(all_aux_seq_logits)
            aux_results['aux_seq_logits'] = aux_seq_logits
            aux_results['aux_seq_probs'] = self._sigmoid(aux_seq_logits)
            
        if all_aux_struct_logits:
            aux_struct_logits = np.array(all_aux_struct_logits)
            aux_results['aux_struct_logits'] = aux_struct_logits
            aux_results['aux_struct_probs'] = self._sigmoid(aux_struct_logits)

        return all_logits, all_probabilities, all_labels, aux_results, metadata_records

    def _extract_batch_metadata(self, batch: Dict[str, Any], batch_size: int) -> List[Dict[str, Any]]:
        """Extract required sample metadata from a batch for error reporting."""
        metadata = []
        uniprot_ids = self._coerce_batch_value(batch.get('uniprot_ids') or batch.get('uniprot_id'), batch_size)
        positions = self._coerce_batch_value(batch.get('positions') or batch.get('position'), batch_size)
        residues = self._coerce_batch_value(batch.get('residues') or batch.get('residue'), batch_size)
        ptm_types = self._coerce_batch_value(batch.get('ptm_types') or batch.get('ptm_type'), batch_size)

        for idx in range(batch_size):
            metadata.append({
                'uniprot_id': uniprot_ids[idx],
                'position': self._safe_cast_to_int(positions[idx]),
                'residue': residues[idx],
                'ptm_type': ptm_types[idx],
            })

        return metadata

    @staticmethod
    def _coerce_batch_value(value, batch_size: int) -> List[Any]:
        if value is None:
            return [None] * batch_size

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            if value.ndim == 0:
                value = value.view(1)
            else:
                value = value.view(value.shape[0], -1) if value.ndim > 1 else value
            flat = value.view(-1).tolist()
        elif isinstance(value, np.ndarray):
            flat = value.reshape(-1).tolist()
        elif isinstance(value, (list, tuple)):
            flat = list(value)
        else:
            flat = [value] * batch_size

        if len(flat) < batch_size:
            flat.extend([None] * (batch_size - len(flat)))
        elif len(flat) > batch_size:
            flat = flat[:batch_size]

        return flat

    @staticmethod
    def _safe_cast_to_int(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return value

    def create_model(self):
        """Create the model."""
        self.logger.info("="*80)
        self.logger.info("StartModelCreate ")
        self.logger.info("="*80)

        # Read advanced-module options from config
        rl_config = self.config.get('reinforcement_learning', {})
        moe_config = self.config.get('mixture_of_experts', {})

        # Debug: print core_model_type from config
        core_model_type = self.config.get('core_model_type', 'bert_bilstm')
        self.logger.info(f"[DEBUG] Config core_model_type: {core_model_type}")
        self.logger.info(f"[DEBUG] Config: {self.config}")

        if core_model_type == 'dual_branch_fusion':
            self.model = DualBranchFusionPredictor(config=self.config)
        elif core_model_type == 'cnn_dual_stream':
            self.model = CNNDualStreamPredictor(config=self.config)
        else:
            # Create model using AcetylationPredictor (which uses models from core_models.py).
            # Use precomputed features and skip ESM encoder loading.
            self.model = AcetylationPredictor(
                config=self.config,
                seq_encoder_type=self.config.get('seq_encoder_type', 'esm2_t33_650M_UR50D'),
                struct_encoder_type=self.config.get('struct_encoder_type', 'esm_if1_gvp4_t16_142M_UR50'),
                core_model_type=core_model_type,
                use_moe=self.config.get('use_moe', False),
                use_reinforcement=self.config.get('use_reinforcement', False),
                use_interpretability=self.config.get('use_interpretability', True),
                use_precomputed_features=True  # Use precomputed features and skip encoder loading
            )

        use_data_parallel = self.device.type == 'cuda' and len(self.parallel_gpu_ids) > 1
        if use_data_parallel:
            gpu_list_str = ', '.join(f"cuda:{idx}" for idx in self.parallel_gpu_ids)
            self.logger.info(f"EnableData,GPU: {gpu_list_str}")
            self.model = nn.DataParallel(
                self.model,
                device_ids=self.parallel_gpu_ids,
                output_device=self.parallel_gpu_ids[0],
            )

        # Move model to device
        self.model = self.model.to(self.device)

        # Log model summary
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        self.logger.info(f"ModelCreateCompleted:")
        self.logger.info(f" Parameters: {total_params:,}")
        self.logger.info(f" TrainingParameters: {trainable_params:,}")
        self.logger.info(f"  Device: {self.device}")

        # Log advanced-module configuration
        self.logger.info(f" Config:")

        self.logger.info(f": {self.config.get('use_reinforcement', False)}")
        if self.config.get('use_reinforcement', False):
            self.logger.info(f" -: {rl_config.get('reward_type', 'performance_based')}")
            self.logger.info(f" - Probabilities: {rl_config.get('exploration_epsilon', 0.1)}")
            self.logger.info(f" -: {rl_config.get('policy_learning_rate', 1e-5)}")
            self.logger.info(f" -: {rl_config.get('discount_factor', 0.95)}")

        self.logger.info(f": {self.config.get('use_moe', False)}")
        if self.config.get('use_moe', False):
            self.logger.info(f" -: {moe_config.get('num_experts', 8)}")
            self.logger.info(f"    - Top-K: {moe_config.get('top_k', 2)}")
            self.logger.info(f" -: {moe_config.get('routing_method', 'top_k')}")

        self.logger.info(f": {self.config.get('integration_method', 'serial')}")

        return True
    

    def setup_training(self):
        """Set up training components."""
        self.logger.info("="*80)
        self.logger.info(" Training ")
        self.logger.info("="*80)
        
        # Create optimizer
        optimizer = create_optimizer(self.model, self.config)

        # Create learning-rate scheduler
        scheduler, scheduler_type = create_scheduler(
            optimizer,
            self.config,
            train_loader=self.train_loader,
            grad_accum_steps=self.config.get('grad_accum_steps', 1)
        )

        if scheduler_type and scheduler is not None:
            self.logger.info(f"Use: {scheduler_type}")
        elif scheduler_type:
            self.logger.info(f" Config {scheduler_type}, Create ")
        else:
            self.logger.info(" Config Use ")
        self.config['scheduler_normalized'] = scheduler_type
        
        # --- MODIFIED: Use RLEnhancedTrainingManager if enabled ---
        if self.config.get('enable_rl_controller', False):
            self.logger.info("Enable Parameters (RL Controller Enabled)")
            self.training_manager = RLEnhancedTrainingManager(
                model=self.model,
                config=self.config,
                train_loader=self.train_loader,
                val_loader=self.val_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                output_dir=str(self.output_dir)
            )
        else:
            # Create training manager
            self.training_manager = EnhancedTrainingManager(
                model=self.model,
                config=self.config,
                train_loader=self.train_loader,
                val_loader=self.val_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                output_dir=str(self.output_dir)
            )
        # ----------------------------------------------------------
        
        # Create visualization manager
        if HAS_VISUALIZATION:
            self.viz_manager = EnhancedVisualizationManager(str(self.output_dir))
        else:
            self.viz_manager = None
            self.logger.warning(" Unavailable,Skip Create")
        
        loader_cfg = self._get_current_loader_config()
        self.logger.info(
            "TrainingDataLoad: batch_size=%s, num_workers=%s, pin_memory=%s, prefetch_factor=%s, persistent_workers=%s",
            self._loader_base_kwargs.get('batch_size'),
            loader_cfg.get('num_workers'),
            loader_cfg.get('pin_memory'),
            loader_cfg.get('prefetch_factor', 'None'),
            loader_cfg.get('persistent_workers', False),
        )

        self.logger.info("Training Completed")
        return True

    def train(self):
        """Run the training loop."""
        self.logger.info("="*80)
        self.logger.info("StartTraining ")
        self.logger.info("="*80)

        fallback_attempts = 0
        max_fallbacks = max(0, len(self._loader_configs) - 1)

        while True:
            try:
                # Train
                training_results = self.training_manager.train()

                # Update training history
                if 'history' in training_results:
                    self.training_history.update(training_results['history'])
                else:
                    # If no history field exists, use the returned results directly
                    self.training_history.update(training_results)

                # Generate visualizations
                if self.viz_manager is not None:
                    self.viz_manager.create_training_plots(self.training_history)
                else:
                    self.logger.info("Skip (Unavailable)")

                # Save training history
                self._save_training_history()

                return True

            except (RuntimeError, OSError) as e:
                if (
                    fallback_attempts < max_fallbacks
                    and self._should_retry_dataloader_error(e)
                    and self._advance_dataloader_config_for_retry()
                ):
                    fallback_attempts += 1
                    self.logger.warning(
                        " DataLoader, Use Config (%d/%d )",
                        fallback_attempts,
                        max_fallbacks,
                    )

                    self._cleanup_training_manager()

                    if not self.setup_training():
                        self.logger.error("DataLoader Training Failed")
                        break

                    continue

                self.logger.error(f"Training Error: {str(e)}")
                import traceback
                self.logger.error(traceback.format_exc())
                return False

            except Exception as e:
                self.logger.error(f"Training Error: {str(e)}")
                import traceback
                self.logger.error(traceback.format_exc())
                return False

            break

        self.logger.error(" DataLoader Config,TrainingFailed")
        return False
