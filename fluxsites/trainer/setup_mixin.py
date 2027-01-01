import json
import logging
import torch
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrainingSetupMixin:
    """Setup-related mixin for :class:`EnhancedPTMsTrainer`."""

    def __init__(self, config, args):
        self.config = config
        self.args = args
        self._device_warnings: List[str] = []

        raw_gpu_request = self.config.get('gpu_ids', getattr(args, 'gpu_ids', None))
        try:
            self.requested_gpu_selection = self._normalize_gpu_selection(raw_gpu_request)
        except ValueError as exc:
            self._device_warnings.append(f" gpu_ids='{raw_gpu_request}': {exc}")
            self.requested_gpu_selection = None

        self.parallel_gpu_ids: List[int] = []
        self.primary_device_index: Optional[int] = None
        self.device = torch.device('cpu')  # Placeholder initialization
        self._apply_device_selection()

        self.target_ptm_type = str(self.config.get('target_ptm_type', 'phosphorylation')).strip().lower()
        self.config['target_ptm_type'] = self.target_ptm_type
        
        # Set output directory
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up logging
        self.logger = self._setup_logger()

        for message in self._device_warnings:
            self.logger.warning(message)
        self._device_warnings.clear()
        self._log_device_configuration()
        
        # Initialize components
        self.data_manager = None
        self.model_manager = None
        self.training_manager = None
        self.viz_manager = None
        self.full_train_dataset = None
        self.feature_normalizer = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # Training history
        self.training_history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [], 'train_precision': [], 'train_recall': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_precision': [], 'val_recall': [],
            'val_auc': [], 'val_mcc': [], 'val_auprc': []
        }

        self.residue_info = None

        # Threshold and calibration
        self.optimize_threshold = self.config.get('optimize_threshold', True)
        self.threshold_metric = self.config.get('threshold_metric', 'f1')
        self.calibration_method = self.config.get('calibration_method', 'none')
        self.decision_threshold = 0.5
        self.temperature = 1.0
        self.platt_model = None
        self.last_test_metrics = None

        self.enable_feature_normalization = self._parse_bool(
            self.config.get('enable_feature_normalization'), True
        )
        self.config['enable_feature_normalization'] = self.enable_feature_normalization

        # DataLoader management state (supports automatic fallback when workers fail)
        self._loader_base_kwargs: Dict[str, object] = {}
        self._loader_configs: List[Dict[str, object]] = []
        self._current_loader_config_index: int = 0
        

    @staticmethod
    def _parse_bool(value, default: bool = True) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
            return default
        return bool(value)

    @staticmethod
    def _parse_int(value, default: Optional[int] = None, minimum: Optional[int] = None) -> Optional[int]:
        if value is None:
            return default
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
        if minimum is not None and parsed < minimum:
            return minimum
        return parsed

    @staticmethod
    def _normalize_gpu_selection(value: Optional[Any]) -> Optional[Any]:
        if value is None:
            return None

        if isinstance(value, str):
            normalized = value.strip()
            if not normalized:
                return None

            lowered = normalized.lower()
            if lowered in {"cpu", "none", "off"}:
                return []
            if lowered in {"auto", "all"}:
                return "auto"

            tokens = normalized.replace(';', ',').split(',')
            gpu_ids: List[int] = []
            for token in tokens:
                cleaned = token.strip()
                if not cleaned:
                    continue
                if cleaned.lower().startswith("cuda:"):
                    cleaned = cleaned.split(':', 1)[1].strip()
                gpu_ids.append(int(cleaned))

            if not gpu_ids:
                return None
            return gpu_ids

        if isinstance(value, (list, tuple)):
            gpu_ids: List[int] = []
            for entry in value:
                if entry is None:
                    continue
                gpu_ids.append(int(str(entry).strip()))
            return gpu_ids

        if isinstance(value, int):
            return [value]

        return None

    def _apply_device_selection(self) -> None:
        cuda_available = torch.cuda.is_available()

        if self.requested_gpu_selection == []:
            self.device = torch.device('cpu')
            self.parallel_gpu_ids = []
            self.primary_device_index = None
        elif not cuda_available:
            self.device = torch.device('cpu')
            self.parallel_gpu_ids = []
            self.primary_device_index = None
            if self.requested_gpu_selection not in (None, []):
                self._device_warnings.append(" UseGPU, CUDADevice,Falling back toCPU.")
        else:
            if self.requested_gpu_selection == 'auto':
                gpu_count = torch.cuda.device_count()
                if gpu_count <= 0:
                    self.device = torch.device('cpu')
                    self.parallel_gpu_ids = []
                    self.primary_device_index = None
                    self._device_warnings.append(" Use GPU, CUDADevice,Falling back toCPU.")
                else:
                    self.parallel_gpu_ids = list(range(gpu_count))
                    self.primary_device_index = self.parallel_gpu_ids[0]
                    self.device = torch.device(f'cuda:{self.primary_device_index}')
                    try:
                        torch.cuda.set_device(self.primary_device_index)
                    except Exception as exc:
                        self._device_warnings.append(f" GPUFailed: {exc}")
            elif isinstance(self.requested_gpu_selection, list) and self.requested_gpu_selection:
                available = torch.cuda.device_count()
                if available <= 0:
                    self.device = torch.device('cpu')
                    self.parallel_gpu_ids = []
                    self.primary_device_index = None
                    self._device_warnings.append(" GPUDevice,Falling back toCPU.")
                else:
                    valid_ids: List[int] = []
                    for raw_idx in self.requested_gpu_selection:
                        try:
                            idx = int(raw_idx)
                        except (TypeError, ValueError):
                            self._device_warnings.append(f" GPU '{raw_idx}'")
                            continue

                        if idx < 0:
                            self._device_warnings.append(f" GPU {idx}")
                            continue
                        if idx >= available:
                            self._device_warnings.append(
                                f"GPU {idx} [0, {max(available - 1, 0)}]"  # noqa: E501
                            )
                            continue
                        if idx not in valid_ids:
                            valid_ids.append(idx)

                    if not valid_ids:
                        self.parallel_gpu_ids = []
                        self.primary_device_index = torch.cuda.current_device()
                        self.device = torch.device(f'cuda:{self.primary_device_index}')
                        self._device_warnings.append(" gpu_ids,Falling back to GPU.")
                    else:
                        self.parallel_gpu_ids = valid_ids
                        self.primary_device_index = valid_ids[0]
                        self.device = torch.device(f'cuda:{self.primary_device_index}')
                        try:
                            torch.cuda.set_device(self.primary_device_index)
                        except Exception as exc:
                            self._device_warnings.append(f" GPUFailed: {exc}")
            else:
                self.primary_device_index = torch.cuda.current_device()
                self.parallel_gpu_ids = [int(self.primary_device_index)]
                self.device = torch.device(f'cuda:{self.primary_device_index}')

            if self.device.type == 'cuda' and not self.parallel_gpu_ids:
                index = self.device.index if self.device.index is not None else torch.cuda.current_device()
                self.parallel_gpu_ids = [int(index)]
                self.primary_device_index = int(index)

        if self.device.type != 'cuda':
            self.parallel_gpu_ids = []
            self.primary_device_index = None

        if self.requested_gpu_selection is not None:
            self.config['gpu_ids_normalized'] = self.requested_gpu_selection

        self.config['effective_device'] = str(self.device)
        self.config['effective_gpu_ids'] = list(self.parallel_gpu_ids)
        self.config['primary_gpu_index'] = self.primary_device_index

    def _log_device_configuration(self) -> None:
        if self.logger is None:
            return

        if self.requested_gpu_selection == []:
            self.logger.info("GPU: cpu, UseCPUTraining")
        elif self.requested_gpu_selection == 'auto':
            self.logger.info("GPU: auto (Use GPU)")
        elif isinstance(self.requested_gpu_selection, list) and self.requested_gpu_selection:
            self.logger.info(
                " UseGPU: %s",
                ', '.join(str(idx) for idx in self.requested_gpu_selection),
            )

        if self.device.type == 'cuda':
            device_entries: List[str] = []
            unique_ids = []
            for idx in self.parallel_gpu_ids:
                if idx not in unique_ids:
                    unique_ids.append(idx)
            for idx in unique_ids:
                try:
                    name = torch.cuda.get_device_name(idx)
                except Exception:
                    name = ' CUDADevice'
                device_entries.append(f"cuda:{idx} ({name})")

            if len(unique_ids) > 1:
                self.logger.info(
                    "Use GPUTraining (Device %s): %s",
                    self.device,
                    ', '.join(device_entries),
                )
            else:
                label = device_entries[0] if device_entries else str(self.device)
                self.logger.info("UseDevice %s (%s)", self.device, label)
        else:
            self.logger.info("UseDevice %s", self.device)

    def _setup_logger(self):
        """Set up the logger."""
        logger = logging.getLogger('enhanced_ptms_trainer')
        logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # Create file handler
        log_file = self.output_dir / 'training.log'
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Set formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    

    def _save_training_history(self):
        """Save training history to the output directory."""
        history_path = self.output_dir / 'training_history.json'
        serializable_history = {}

        for key, value in self.training_history.items():
            if isinstance(value, list):
                serializable_history[key] = [
                    float(v.item()) if hasattr(v, 'item') else float(v) if isinstance(v, (np.floating, np.integer)) else v
                    for v in value
                ]
            else:
                if hasattr(value, 'item'):
                    serializable_history[key] = float(value.item())
                elif isinstance(value, (np.floating, np.integer)):
                    serializable_history[key] = float(value)
                else:
                    serializable_history[key] = value

        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)

        self.logger.info(f"Training Save: {history_path}")
