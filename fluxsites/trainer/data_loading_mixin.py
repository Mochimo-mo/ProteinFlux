import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from typing import Dict, List
from utils.common_utils import custom_collate_fn
from utils.data_loading_optimizer import StratifiedBatchSampler


class TrainingDataLoadingMixin:
    """DataLoader management mixin for :class:`EnhancedPTMsTrainer`."""

    def _build_loader_base_kwargs(self) -> Dict[str, object]:
        batch_size_cfg = self.config.get('batch_size', getattr(self.args, 'batch_size', 16))
        try:
            batch_size = int(batch_size_cfg)
        except (TypeError, ValueError):
            batch_size = 16
        batch_size = max(1, batch_size)

        base_kwargs: Dict[str, object] = {
            'batch_size': batch_size,
            'collate_fn': custom_collate_fn,
        }

        drop_last = self.config.get('protein_batch_drop_last')
        if drop_last is not None:
            base_kwargs['drop_last'] = bool(drop_last)

        persistent_workers = self.config.get('dataloader_persistent_workers')
        if persistent_workers:
            base_kwargs['persistent_workers'] = True

        return base_kwargs

    def _resolve_initial_num_workers(self) -> int:
        workers_cfg = self.config.get('dataloader_num_workers', getattr(self.args, 'num_workers', 0))
        try:
            workers = int(workers_cfg)
        except (TypeError, ValueError):
            workers = 0
        return max(0, workers)

    def _build_dataloader_configs(self) -> List[Dict[str, object]]:
        configs: List[Dict[str, object]] = []

        initial_workers = self._resolve_initial_num_workers()
        self.args.num_workers = initial_workers

        device_is_cuda = self.device.type == 'cuda'
        pin_memory_cfg = self.config.get('pin_memory')
        if pin_memory_cfg is None:
            pin_memory_default = device_is_cuda
        else:
            pin_memory_default = bool(pin_memory_cfg) and device_is_cuda

        prefetch_cfg = self.config.get('dataloader_prefetch_factor')
        try:
            base_prefetch = max(1, int(prefetch_cfg)) if prefetch_cfg is not None else None
        except (TypeError, ValueError):
            base_prefetch = None

        def make_config(num_workers: int, pin_memory: bool) -> Dict[str, object]:
            num_workers = max(0, int(num_workers))
            pin_enabled = bool(pin_memory) and device_is_cuda

            cfg: Dict[str, object] = {
                'num_workers': num_workers,
                'pin_memory': pin_enabled,
            }

            if num_workers > 0:
                prefetch_val = base_prefetch
                if prefetch_val is None:
                    prefetch_val = 2 if num_workers > 1 else 1
                else:
                    prefetch_val = max(1, int(prefetch_val))
                    if num_workers == 1 and prefetch_val > 2:
                        prefetch_val = 2
                cfg['prefetch_factor'] = prefetch_val

                if self.config.get('dataloader_persistent_workers'):
                    cfg['persistent_workers'] = True

            return cfg

        seen_keys = set()

        def register_config(num_workers: int, pin_memory: bool) -> None:
            key = (max(0, int(num_workers)), bool(pin_memory) and device_is_cuda)
            if key in seen_keys:
                return
            configs.append(make_config(*key))
            seen_keys.add(key)

        register_config(initial_workers, pin_memory_default)

        for workers in range(initial_workers - 1, -1, -1):
            register_config(workers, pin_memory_default)

        if pin_memory_default:
            register_config(0, False)

        if not configs:
            register_config(0, pin_memory_default)

        return configs

    def _get_current_loader_config(self) -> Dict[str, object]:
        if not self._loader_configs:
            return {'num_workers': 0, 'pin_memory': self.device.type == 'cuda'}
        index = min(self._current_loader_config_index, len(self._loader_configs) - 1)
        return self._loader_configs[index]

    def _apply_current_loader_config_metadata(self) -> None:
        cfg = self._get_current_loader_config()
        self.args.num_workers = int(cfg.get('num_workers', 0))
        self.config['effective_num_workers'] = int(cfg.get('num_workers', 0))
        self.config['effective_pin_memory'] = bool(cfg.get('pin_memory', False))
        self.config['effective_prefetch_factor'] = cfg.get('prefetch_factor')

    def _log_loader_config(self, prefix: str = "DataLoad ") -> None:
        cfg = self._get_current_loader_config()
        prefetch_val = cfg.get('prefetch_factor', 'None')
        persistent_workers = cfg.get('persistent_workers', False)
        self.logger.info(
            "%sConfig: batch_size=%s, num_workers=%s, pin_memory=%s, prefetch_factor=%s, persistent_workers=%s",
            prefix,
            self._loader_base_kwargs.get('batch_size'),
            cfg.get('num_workers'),
            cfg.get('pin_memory'),
            prefetch_val,
            persistent_workers,
        )

    def _get_dataset_labels(self, dataset):
        """Recursively obtain dataset labels, supporting nested Subset objects."""
        try:
            current_dataset = dataset
            indices_chain = []
            
            while isinstance(current_dataset, Subset):
                indices_chain.append(current_dataset.indices)
                current_dataset = current_dataset.dataset
            
            if hasattr(current_dataset, 'data_frame'):
                # Ensure labels are numeric
                all_labels = pd.to_numeric(current_dataset.data_frame['label'], errors='coerce').fillna(0).values
                
                if not indices_chain:
                    return all_labels
                
                # Map indices from the outermost Subset down to the base dataset
                # indices_chain = [subset_n.indices, ..., subset_1.indices]
                # Goal: evaluate subset_1[subset_2[...[subset_n]...]]
                
                mapped_indices = np.array(indices_chain[0])
                for parent_indices in indices_chain[1:]:
                    parent_indices = np.array(parent_indices)
                    mapped_indices = parent_indices[mapped_indices]
                
                return all_labels[mapped_indices]
                
        except Exception as e:
            self.logger.warning(f" DatasetLabelsFailed: {e}")
            return None
        return None

    @staticmethod
    def _resolve_base_indices(dataset):
        """Map a (possibly nested) Subset to the absolute indices of its base dataset.

        Mirrors ``_get_dataset_labels`` index mapping but returns indices instead
        of labels, so callers can address the base dataset directly.
        """
        chain = []
        current = dataset
        while isinstance(current, Subset):
            chain.append(np.asarray(current.indices))
            current = current.dataset

        if not chain:
            return np.arange(len(current))

        mapped = chain[0]
        for parent_indices in chain[1:]:
            mapped = parent_indices[mapped]
        return mapped

    def _create_data_loader(self, dataset, *, shuffle: bool, pos_ratio: float = None) -> DataLoader:
        cfg = self._get_current_loader_config()
        kwargs: Dict[str, object] = dict(self._loader_base_kwargs)
        
        # If pos_ratio is provided and shuffling is needed (typically training), use stratified sampling
        if pos_ratio is not None and shuffle:
            try:
                # Get labels
                labels = self._get_dataset_labels(dataset)
                
                if labels is not None:
                    batch_size = int(kwargs.get('batch_size', 16))
                    
                    if self.config.get('use_deepmvp_sampling', False):
                        from utils.data_loading_optimizer import RotatingBalancedSampler
                        self.logger.info(f"Enable DeepMVP: Samples ={pos_ratio:.4f}")
                        sampler = RotatingBalancedSampler(labels, batch_size, pos_ratio=pos_ratio, shuffle=True)
                    else:
                        from utils.data_loading_optimizer import StratifiedBatchSampler
                        self.logger.info(f"Enable: Samples ={pos_ratio:.4f}")
                        sampler = StratifiedBatchSampler(labels, batch_size, pos_ratio=pos_ratio, shuffle=True)

                    kwargs['batch_sampler'] = sampler
                    
                    # batch_sampler is mutually exclusive with batch_size, shuffle, and drop_last
                    kwargs.pop('batch_size', None)
                    kwargs.pop('shuffle', None)
                    kwargs.pop('drop_last', None)
                else:
                    self.logger.warning(" DatasetLabels,Skip, Shuffle")
                    kwargs['shuffle'] = bool(shuffle)
            except Exception as e:
                self.logger.error(f"Create Failed: {e}, Shuffle")
                kwargs['shuffle'] = bool(shuffle)
        else:
            kwargs['shuffle'] = bool(shuffle)

        num_workers = int(cfg.get('num_workers', 0))
        kwargs['num_workers'] = num_workers
        kwargs['pin_memory'] = bool(cfg.get('pin_memory', False))

        prefetch_val = cfg.get('prefetch_factor')
        if num_workers > 0 and prefetch_val is not None:
            kwargs['prefetch_factor'] = int(prefetch_val)
        else:
            kwargs.pop('prefetch_factor', None)

        persistent_workers = cfg.get('persistent_workers')
        if persistent_workers and num_workers > 0:
            kwargs['persistent_workers'] = True
        else:
            kwargs.pop('persistent_workers', None)

        return DataLoader(dataset, **kwargs)

    def _initialize_loader_management(self) -> None:
        self._loader_base_kwargs = self._build_loader_base_kwargs()
        self._loader_configs = self._build_dataloader_configs()
        self._current_loader_config_index = 0
        self._apply_current_loader_config_metadata()

    def _build_all_data_loaders(self, train_subset, val_subset, test_dataset) -> None:
        self.train_dataset = train_subset
        self.val_dataset = val_subset
        self.test_dataset = test_dataset

        # Resolve the positive ratio used for training-set stratified sampling.
        # It is derived ONLY from the training split (see below) to avoid
        # leaking the held-out label distribution into training.
        target_pos_ratio = None
        
        # Prefer manual override from config
        manual_pos_ratio = self.config.get('train_pos_ratio')
        if manual_pos_ratio is not None:
            try:
                target_pos_ratio = float(manual_pos_ratio)
                self.logger.info(f"UseConfig Training Samples: {target_pos_ratio:.4f}")
                if not (0.0 < target_pos_ratio < 1.0):
                    self.logger.warning(f" Samples {target_pos_ratio} (0, 1), ")
                    target_pos_ratio = None
            except (TypeError, ValueError):
                self.logger.warning(f" train_pos_ratio='{manual_pos_ratio}'")
                target_pos_ratio = None

        # Default to stratified sampling (or read from config)
        if target_pos_ratio is None and self.config.get('stratified_batch_sampling', True):
            try:
                # IMPORTANT (leakage fix): the sampling ratio must be derived
                # ONLY from the training split. Using the test-set label
                # distribution here leaks information about the held-out set
                # into the training batches and invalidates the evaluation.
                train_labels = self._get_dataset_labels(train_subset)

                if train_labels is not None and train_labels.size > 0:
                    target_pos_ratio = float(train_labels.mean())
                    self.logger.info(f" Training Samples: {target_pos_ratio:.4f}")

                    # Avoid extreme ratios that make sampling impossible
                    if target_pos_ratio < 0.01:
                        self.logger.warning(f"Training Samples ({target_pos_ratio:.4f}), 0.01")
                        target_pos_ratio = 0.01
                    elif target_pos_ratio > 0.99:
                        self.logger.warning(f"Training Samples ({target_pos_ratio:.4f}), 0.99")
                        target_pos_ratio = 0.99
                else:
                    self.logger.warning("Could not compute training-set positive ratio; stratified sampling disabled")
                    target_pos_ratio = None
            except Exception as e:
                self.logger.warning(f" Training pos ratio computation failed: {e}")
                target_pos_ratio = None

        # Persist the resolved ratio so that a later DataLoader rebuild (retry
        # path) uses the exact same sampling distribution.
        self._target_pos_ratio = target_pos_ratio

        self.train_loader = self._create_data_loader(train_subset, shuffle=True, pos_ratio=target_pos_ratio)
        self.val_loader = self._create_data_loader(val_subset, shuffle=False)
        self.test_loader = self._create_data_loader(test_dataset, shuffle=False)

        self._log_loader_config("InitializeDataLoad ")

    def _rebuild_data_loaders(self) -> bool:
        if self.train_dataset is None or self.val_dataset is None or self.test_dataset is None:
            return False

        # Reuse the ratio resolved in _build_all_data_loaders so retries keep
        # the same stratified sampling behaviour.
        self.train_loader = self._create_data_loader(
            self.train_dataset, shuffle=True, pos_ratio=getattr(self, '_target_pos_ratio', None)
        )
        self.val_loader = self._create_data_loader(self.val_dataset, shuffle=False)
        self.test_loader = self._create_data_loader(self.test_dataset, shuffle=False)

        return True

    def _advance_dataloader_config_for_retry(self) -> bool:
        if not self._loader_configs:
            return False

        if self._current_loader_config_index >= len(self._loader_configs) - 1:
            return False

        self._current_loader_config_index += 1
        self._apply_current_loader_config_metadata()

        if not self._rebuild_data_loaders():
            return False

        cfg = self._get_current_loader_config()
        self.logger.warning(
            "DataLoader: Use num_workers=%s, pin_memory=%s, prefetch_factor=%s",
            cfg.get('num_workers'),
            cfg.get('pin_memory'),
            cfg.get('prefetch_factor', 'None'),
        )

        return True

    @staticmethod
    def _should_retry_dataloader_error(exc: Exception) -> bool:
        if not isinstance(exc, (RuntimeError, OSError)):
            return False

        message = str(exc)
        keywords = (
            'DataLoader worker',
            'dataloader worker',
            'worker exited unexpectedly',
            'killed by signal',
            'Broken pipe',
            'shared memory',
            'bus error',
            'Cannot allocate memory',
            'Errno 12',
            'can\'t synchronously read data',
        )
        return any(keyword in message for keyword in keywords)

    def _cleanup_training_manager(self) -> None:
        if not hasattr(self, 'training_manager') or self.training_manager is None:
            self.training_manager = None
            return

        writer = getattr(self.training_manager, 'tb_writer', None)
        if writer is not None:
            try:
                writer.flush()
                writer.close()
            except Exception:
                pass

        observer = getattr(self.training_manager, 'nan_observer', None)
        if observer is not None:
            try:
                observer.close()
            except Exception:
                pass

        self.training_manager = None
