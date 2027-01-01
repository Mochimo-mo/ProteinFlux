"""KFoldSplitMixin implementation for the K-fold validation workflow."""

from __future__ import annotations

import logging
import os

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)

from utils.data_utils import DataManager

LOGGER = logging.getLogger(__name__)


class KFoldSplitMixin:
    def __init__(self, config: Dict[str, Any], device: torch.device, output_dir: str):
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.logger = LOGGER
        self.kfold_dir = os.path.join(output_dir, "kfold_results")
        os.makedirs(self.kfold_dir, exist_ok=True)

        # K-fold settings
        self.k_splits = int(config.get("kfold_splits", 5))
        self.stratified = bool(config.get("kfold_stratified", True))
        self.shuffle = bool(config.get("kfold_shuffle", True))
        self.random_state = int(config.get("kfold_random_state", 42))
        self.save_models = bool(config.get("kfold_save_models", True))
        self.ensemble_method = config.get("kfold_ensemble_method", "average")
        self.save_predictions = bool(config.get("kfold_save_predictions", True))
        self.detailed_metrics = bool(config.get("kfold_detailed_metrics", True))

        # Runtime state
        self.fold_results: List[Dict[str, Any]] = []
        self.fold_models: List[Dict[str, torch.Tensor]] = []
        self.fold_predictions: List[Dict[str, Any]] = []
        self.fold_calibration_params: List[Dict[str, Any]] = []
        self.kfold_curve_path: Optional[str] = None
        self.kfold_curve_exports: Dict[str, Dict[str, str]] = {}

        LOGGER.info(
            "Initialize K-Fold Validation: k=%s, stratified=%s, shuffle=%s, seed=%s",
            self.k_splits,
            self.stratified,
            self.shuffle,
            self.random_state,
        )

        if self.k_splits < 2:
            LOGGER.warning("K %s, 5", self.k_splits)
            self.k_splits = 5
        elif self.k_splits > 20:
            LOGGER.warning("K %s, 10", self.k_splits)
            self.k_splits = 10
    def prepare_kfold_splits(self, data_manager: DataManager) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Create cross-validation splits, preferring stratified protein-group splits when available."""
        print(f" {self.k_splits}-fold Data.")

        dataset_info = data_manager.get_full_dataset_for_kfold()
        if not isinstance(dataset_info, (tuple, list)) or len(dataset_info) < 2:
            raise ValueError("get_full_dataset_for_kfold (X, y)")

        X = dataset_info[0]
        y = dataset_info[1]
        groups_raw: Optional[Iterable[Any]] = dataset_info[2] if len(dataset_info) >= 3 else None

        y = np.asarray(y, dtype=np.float32)
        num_samples = int(len(y))

        if X is None or (hasattr(X, "__len__") and len(X) != num_samples):
            X = np.arange(num_samples)
        else:
            X = np.asarray(X)

        groups = self._ensure_group_array(groups_raw, data_manager, num_samples)
        if groups is not None and len(groups) != num_samples:
            LOGGER.warning(" Info Samples, Samples ")
            groups = None

        print(f" Samples: {num_samples}")
        pos_count = float(np.sum(y))
        neg_count = float(num_samples - pos_count)
        pos_ratio = float(pos_count / num_samples) if num_samples else 0.0
        print(f" Samples: {pos_count}, Samples: {neg_count}")
        print(f" Samples: {pos_ratio:.4f}")

        if groups is not None:
            unique_groups = np.unique(groups)
            print(f"Protein: {len(unique_groups)}")
        else:
            print(" Protein Info, Samples ")

        y_binary = y.astype(int)
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        use_groups = groups is not None

        # Check whether a custom validation split ratio is configured
        custom_val_ratio = self.config.get("val_ratio")
        use_shuffle_split = False
        if custom_val_ratio is not None:
            try:
                custom_val_ratio = float(custom_val_ratio)
                # If the custom ratio differs substantially from the default (1/K), use ShuffleSplit
                if 0 < custom_val_ratio < 1 and abs(custom_val_ratio - 1.0 / self.k_splits) > 0.01:
                    use_shuffle_split = True
            except (ValueError, TypeError):
                pass

        if use_shuffle_split:
            from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, ShuffleSplit
            print(f"Use Validation {custom_val_ratio} {self.k_splits} (ShuffleSplit)")
            
            if use_groups:
                # GroupShuffleSplit does not support stratification, but it prevents group leakage
                splitter = GroupShuffleSplit(
                    n_splits=self.k_splits,
                    test_size=custom_val_ratio,
                    random_state=self.random_state
                )
                splits = list(splitter.split(X, y_binary, groups))
                print(f"Use Protein ShuffleSplit (test_size={custom_val_ratio})")
            elif self.stratified:
                splitter = StratifiedShuffleSplit(
                    n_splits=self.k_splits,
                    test_size=custom_val_ratio,
                    random_state=self.random_state
                )
                splits = list(splitter.split(X, y_binary))
                print(f"Use ShuffleSplit (test_size={custom_val_ratio})")
            else:
                splitter = ShuffleSplit(
                    n_splits=self.k_splits,
                    test_size=custom_val_ratio,
                    random_state=self.random_state
                )
                splits = list(splitter.split(X))
                print(f"Use ShuffleSplit (test_size={custom_val_ratio})")

        elif self.stratified and use_groups:
            try:
                splitter = StratifiedGroupKFold(
                    n_splits=self.k_splits,
                    shuffle=self.shuffle,
                    random_state=self.random_state,
                )
                splits = list(splitter.split(X, y_binary, groups))
                print(f"Use Protein {self.k_splits}-fold Cross-validation")
            except ValueError as exc:
                print(f"StratifiedGroupKFold Failed: {exc}, GroupKFold Protein ")
                try:
                    splitter = GroupKFold(n_splits=self.k_splits)
                    splits = list(splitter.split(X, y_binary, groups))
                    print(f"Use Protein {self.k_splits}-fold Cross-validation()")
                    use_groups = True
                except ValueError as group_exc:
                    print(f"GroupKFold Failed: {group_exc}, Samples ")
                    use_groups = False
                    splits = None

        if splits is None:
            if self.stratified:
                unique_labels, counts = np.unique(y_binary, return_counts=True)
                min_count = int(np.min(counts)) if counts.size > 0 else 0
                if min_count < self.k_splits:
                    print(
                        f"Warning: {min_count} Samples, k={self.k_splits},Use KFold"
                    )
                    splitter = KFold(
                        n_splits=self.k_splits,
                        shuffle=self.shuffle,
                        random_state=self.random_state,
                    )
                    splits = list(splitter.split(X))
                else:
                    splitter = StratifiedKFold(
                        n_splits=self.k_splits,
                        shuffle=self.shuffle,
                        random_state=self.random_state,
                    )
                    splits = list(splitter.split(X, y_binary))
                    print(f"UseSamples {self.k_splits}-fold Cross-validation")
            else:
                splitter = KFold(
                    n_splits=self.k_splits,
                    shuffle=self.shuffle,
                    random_state=self.random_state,
                )
                splits = list(splitter.split(X))
                print(f"Use {self.k_splits}-fold Cross-validation")

        for idx, (train_idx, val_idx) in enumerate(splits):
            train_total = len(train_idx)
            val_total = len(val_idx)
            train_pos = float(np.sum(y_binary[train_idx]))
            val_pos = float(np.sum(y_binary[val_idx]))
            train_ratio = train_pos / train_total if train_total else 0.0
            val_ratio = val_pos / val_total if val_total else 0.0
            info = (
                f"Fold {idx + 1}: Training ={train_total} (Samples={train_pos}, {train_ratio:.3f}), "
                f"Validation ={val_total} (Samples={val_pos}, {val_ratio:.3f})"
            )
            if use_groups and groups is not None:
                train_groups = np.unique(groups[train_idx])
                val_groups = np.unique(groups[val_idx])
                overlap = set(train_groups).intersection(set(val_groups))
                info += (
                    f", Training ={len(train_groups)}, Validation ={len(val_groups)}"
                    + (f",Warning: {len(overlap)} Protein " if overlap else "")
                )
            print(info)

        return splits
    def _ensure_group_array(
        self,
        groups: Optional[Iterable[Any]],
        data_manager: DataManager,
        expected_length: int,
    ) -> Optional[np.ndarray]:
        if groups is not None:
            groups_array = np.asarray(list(groups))
            if groups_array.ndim > 1 and groups_array.shape[1] == 1:
                groups_array = groups_array.reshape(-1)
            return groups_array.astype(str)

        dataset = getattr(data_manager, "full_dataset", None)
        if dataset is None:
            return None

        derived_groups: List[str] = []
        n_missing_group = 0
        for idx in range(expected_length):
            try:
                sample = dataset[idx]
            except Exception:  # pylint: disable=broad-except
                n_missing_group += 1
                derived_groups.append(f"sample_{idx}")
                continue

            protein_id = self._extract_uniprot_id(sample)
            if protein_id is None:
                # No protein id: fall back to a per-sample group. Counted and
                # reported because this silently disables protein-level
                # anti-leakage for the affected samples.
                n_missing_group += 1
                protein_id = f"sample_{idx}"
            derived_groups.append(str(protein_id))

        if n_missing_group:
            LOGGER.warning(
                "_ensure_group_array: %d/%d samples have no protein id and were assigned "
                "unique per-sample groups; protein-level anti-leakage is NOT guaranteed "
                "for these samples.",
                n_missing_group, expected_length,
            )

        return np.asarray(derived_groups, dtype=str)
    @staticmethod
    def _extract_uniprot_id(sample: Any) -> Optional[str]:
        if isinstance(sample, dict):
            return sample.get("uniprot_id") or sample.get("protein_id")
        if isinstance(sample, tuple) and sample:
            first = sample[0]
            if isinstance(first, dict):
                return first.get("uniprot_id") or first.get("protein_id")
        return None
