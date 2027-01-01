import logging
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from typing import List
from utils.common_utils import custom_collate_fn


class TrainerKFoldDataManager:
    """Data manager adapter providing the interface required by KFoldValidator."""

    def __init__(self, dataset, config, args):
        self.dataset = dataset
        self.config = config
        self.args = args

    def get_full_dataset_for_kfold(self):
        """Return indices, labels, and protein grouping information for K-fold splitting."""
        if hasattr(self.dataset, 'data_frame'):
            df = getattr(self.dataset, 'data_frame')
            indices = np.arange(len(df))
            label_series = pd.to_numeric(df.get('label', pd.Series([0] * len(df))), errors='coerce').fillna(0.0)
            groups_raw = df.get('uniprot_id', pd.Series([None] * len(df), dtype=object))
            groups = []
            n_missing_group = 0
            for idx, value in enumerate(groups_raw):
                value_str = "" if value is None else str(value).strip()
                if value_str:
                    groups.append(value_str)
                else:
                    # No protein id available: fall back to a per-sample group.
                    # This is counted and reported because per-sample grouping
                    # silently disables protein-level anti-leakage for those
                    # samples (the same protein could land in both folds).
                    n_missing_group += 1
                    groups.append(f"sample_{idx}")
            if n_missing_group:
                logging.getLogger(__name__).warning(
                    "get_full_dataset_for_kfold: %d/%d samples have no uniprot_id and were "
                    "assigned unique per-sample groups; protein-level anti-leakage is NOT "
                    "guaranteed for these samples.",
                    n_missing_group, len(df),
                )

            labels_array = label_series.astype(np.float32).to_numpy()
            groups_array = np.asarray(groups, dtype=object)
            return indices, labels_array, groups_array

        labels: List[float] = []
        groups: List[str] = []
        n_missing_group = 0

        for idx in range(len(self.dataset)):
            sample = self.dataset[idx]

            # Extract label
            if isinstance(sample, dict):
                label_value = sample.get('label', sample.get('labels'))
                if label_value is None:
                    label_value = sample.get('is_target_ptm', sample.get('is_phosphorylated', 0))
            elif isinstance(sample, (list, tuple)) and len(sample) > 1:
                label_value = sample[1]
            else:
                label_value = 0.0

            if isinstance(label_value, torch.Tensor):
                labels.append(float(label_value.item()))
            else:
                labels.append(float(label_value))

            # Extract protein grouping information
            group_id = None
            if isinstance(sample, dict):
                for key in ['uniprot_id', 'protein_id', 'protein_accession', 'entry']:
                    value = sample.get(key)
                    if value not in (None, ''):
                        group_id = str(value)
                        break
            elif isinstance(sample, (list, tuple)) and len(sample) > 2 and isinstance(sample[2], dict):
                meta = sample[2]
                for key in ['uniprot_id', 'protein_id', 'protein_accession', 'entry']:
                    value = meta.get(key) if isinstance(meta, dict) else None
                    if value not in (None, ''):
                        group_id = str(value)
                        break

            if not group_id:
                n_missing_group += 1
                group_id = f"sample_{idx}"
            groups.append(group_id)

        if n_missing_group:
            logging.getLogger(__name__).warning(
                "get_full_dataset_for_kfold: %d/%d samples have no protein id and were "
                "assigned unique per-sample groups; protein-level anti-leakage is NOT "
                "guaranteed for these samples.",
                n_missing_group, len(self.dataset),
            )

        indices = np.arange(len(self.dataset))
        labels_array = np.array(labels, dtype=np.float32)
        groups_array = np.asarray(groups, dtype=object)
        return indices, labels_array, groups_array

    def create_kfold_loaders(self, train_indices, val_indices):
        """Create K-fold training and validation data loaders."""
        train_subset = Subset(self.dataset, list(train_indices))
        val_subset = Subset(self.dataset, list(val_indices))

        loader_kwargs = {
            'batch_size': self.config.get('batch_size', 16),
            'num_workers': self.args.num_workers,
            'pin_memory': torch.cuda.is_available(),
            'collate_fn': custom_collate_fn
        }

        train_loader = DataLoader(train_subset, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)

        return train_loader, val_loader
