import logging
from typing import Any, Dict, Iterator, List, Optional, Set

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.ptm_residue_info import resolve_ptm_residue_info
from utils.data_loading.id_utils import _sanitize_ptm_type
from utils.data_loading.structure_utils import (
    _compute_micro_env_from_coords,
    _compute_single_protein_micro_env,
)
from utils.data_loading.lazy_entry import LazyProteinEntry
from utils.data_loading.optimizer import DataLoadingOptimizer
from utils.data_loading.protein_store import LazyProteinFeatureStore

logger = logging.getLogger(__name__)


class OnDemandPTMDataset(Dataset):
    """On-demand PTM dataset that extracts window features from an HDF5 feature file."""

    def __init__(
        self,
        data_frame: pd.DataFrame,
        protein_store: LazyProteinFeatureStore,
        *,
        window_size: int = 61,
        local_window_size: int = 31,
        target_ptm_type: str = "phosphorylation",
        residue_info: Optional[Dict[str, Any]] = None,
        feature_reducer: Optional[Any] = None,
        use_structure: bool = True,
    ) -> None:
        self.data_frame = data_frame.reset_index(drop=True)
        self.protein_store = protein_store
        self.fixed_window_size = int(window_size)
        self.fixed_local_size = int(local_window_size)
        self.center_index = self.fixed_window_size // 2
        self.half_window = self.fixed_window_size // 2
        self.local_half_window = self.fixed_local_size // 2
        self.target_ptm_label = str(target_ptm_type).strip()
        self.target_ptm_type = self.target_ptm_label.lower()
        self._ptm_override_cache: Set[str] = set()
        self._normalization_stats: Dict[str, Dict[str, np.ndarray]] = {}
        self.feature_reducer = feature_reducer
        self.use_structure = use_structure

        if residue_info is None:
            observed_residues = {
                str(res).strip().upper()
                for res in self.data_frame.get("residue", [])
                if isinstance(res, str) and res.strip()
            }
            residue_info = resolve_ptm_residue_info(self.target_ptm_type, observed_residues)

        self.residue_info = residue_info
        self.residue_to_id = dict(residue_info['residue_to_id'])
        self.other_residue_id = int(residue_info['other_id'])
        self.residue_vocab_size = int(residue_info['vocab_size'])
        self.ptm_type_to_id = {self.target_ptm_label: 0}

    def _compute_micro_environment_features(self, coords: np.ndarray, center_idx: int) -> np.ndarray:
        """Compute micro-environment features (density + concavity + mean distance)."""
        return DataLoadingOptimizer._compute_single_residue_micro_env(coords, center_idx)

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self._build_raw_sample(idx)
        
        if self.feature_reducer:
            self.feature_reducer.transform([sample], inplace=True)
            
        if self._normalization_stats:
            self._apply_normalization(sample)
        return self._to_torch(sample)

    def set_normalization_stats(self, stats: Optional[Dict[str, Dict[str, np.ndarray]]]) -> None:
        if not stats:
            self._normalization_stats = {}
            return

        normalized_stats: Dict[str, Dict[str, np.ndarray]] = {}
        for key, value in stats.items():
            mean = np.array(value.get("mean"), dtype=np.float32, copy=True)
            std = np.array(value.get("std"), dtype=np.float32, copy=True)
            normalized_stats[key] = {"mean": mean, "std": std}
        self._normalization_stats = normalized_stats

    def iter_raw_samples(self) -> Iterator[Dict[str, Any]]:
        """Iterate over raw samples one by one to avoid loading the full dataset into memory.

        Warning: do not call list(iter_raw_samples()) on large datasets, as it can exhaust memory.
        Prefer streaming or batch-wise processing.
        """
        for idx in range(len(self.data_frame)):
            yield self._build_raw_sample(idx)
    
    def iter_raw_samples_batch(self, batch_size: int = 1000) -> Iterator[List[Dict[str, Any]]]:
        """Iterate over raw samples in batches to balance memory usage and throughput.

        Args:
            batch_size: Number of samples per batch.

        Yields:
            List[Dict]: A batch of raw samples.
        """
        total = len(self.data_frame)
        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            batch = []
            for idx in range(start_idx, end_idx):
                try:
                    sample = self._build_raw_sample(idx)
                    batch.append(sample)
                except Exception as e:
                    logger.warning(f"SkipSamples {idx}: {e}")
                    continue
            if batch:
                yield batch

    def _unpack_entry(self, entry: Any, uniprot_id: str):
        if isinstance(entry, LazyProteinEntry):
            seq_dataset = entry.sequence_dataset
            if seq_dataset is None:
                raise RuntimeError(f"Protein {uniprot_id} Unavailable (Load )")
            seq_len = entry.sequence_length
            structure_dataset = entry.structure_dataset

            struct_mean_raw = entry.structure_mean
            structure_mean = None if struct_mean_raw is None else np.asarray(struct_mean_raw, dtype=np.float32).copy()

            struct_cls_raw = entry.structure_cls
            structure_cls = None if struct_cls_raw is None else np.asarray(struct_cls_raw, dtype=np.float32).copy()

            structure_coords = entry.structure_coords

            seq_mean_raw = entry.sequence_mean
            if seq_mean_raw is None:
                feature_dim = int(seq_dataset.shape[1]) if seq_dataset.ndim == 2 else 0
                if feature_dim == 0:
                    logger.warning("Protein %s sequence_mean,Use ", uniprot_id)
                    sequence_mean = np.zeros((0,), dtype=np.float32)
                else:
                    logger.debug("Protein %s,Use ", uniprot_id)
                    sequence_mean = np.zeros((feature_dim,), dtype=np.float32)
            else:
                sequence_mean = np.asarray(seq_mean_raw, dtype=np.float32).copy()
            sequence_str = entry.sequence
        else:
            seq_dataset = entry['sequence_features']
            seq_len = seq_dataset.shape[0]
            structure_dataset = entry.get('structure_features')
            structure_mean = entry.get('structure_mean')
            if structure_mean is not None:
                structure_mean = np.array(structure_mean, copy=True)
            structure_cls = entry.get('structure_cls')
            if structure_cls is not None:
                structure_cls = np.array(structure_cls, copy=True)
            structure_coords = entry.get('structure_coords')
            sequence_mean = np.array(entry['sequence_mean'], copy=True)
            sequence_str = entry.get('sequence_str')
            
        return seq_dataset, seq_len, structure_dataset, structure_mean, structure_cls, structure_coords, sequence_mean, sequence_str

    def _build_raw_sample(self, idx: int) -> Dict[str, Any]:
        row = self.data_frame.iloc[idx]
        uniprot_id = row['uniprot_id']
        if not isinstance(uniprot_id, str):
            uniprot_id = str(uniprot_id)

        entry = self.protein_store.get_entry(uniprot_id)
        if entry is None:
            raise KeyError(f"Protein {uniprot_id} ")

        # Initial unpack
        (seq_dataset, seq_len, structure_dataset, structure_mean, 
         structure_cls, structure_coords, sequence_mean, sequence_str) = self._unpack_entry(entry, uniprot_id)

        position_value = row['position']
        try:
            position = int(position_value)
        except (TypeError, ValueError):
            raise ValueError(f"Samples {uniprot_id} position='{position_value}' ")

        pos_idx = position - 1
        if pos_idx < 0 or pos_idx >= seq_len:
            raise IndexError(f" {position} Protein {uniprot_id} ({seq_len})")

        # Calculate micro-environment features
        micro_env_features = None
        if isinstance(entry, LazyProteinEntry):
            if entry.micro_env_features is not None:
                all_micro_env = entry.micro_env_features
                if hasattr(all_micro_env, '__len__') and pos_idx < len(all_micro_env):
                    micro_env_features = all_micro_env[pos_idx]
        elif isinstance(entry, dict):
            # Eager mode
            all_micro_env = entry.get('micro_env_features')
            if all_micro_env is not None and pos_idx < len(all_micro_env):
                micro_env_features = all_micro_env[pos_idx]
        
        if micro_env_features is None:
            # Fallback logic
            reloaded = False
            
            if self.protein_store.pdb_dir:
                try:
                    _, full_features = _compute_single_protein_micro_env(uniprot_id, self.protein_store.pdb_dir)
                    if full_features is not None:
                        self.protein_store.save_micro_environment_features({uniprot_id: full_features})
                        if pos_idx < len(full_features):
                            micro_env_features = full_features[pos_idx]
                        reloaded = True
                except Exception as e:
                    logger.warning(f"Failed to compute full micro-env features for {uniprot_id}: {e}")

            if micro_env_features is None:
                if structure_coords is not None and len(structure_coords) > 0:
                    try:
                        full_features = _compute_micro_env_from_coords(structure_coords)
                        if full_features is not None:
                            self.protein_store.save_micro_environment_features({uniprot_id: full_features})
                            if pos_idx < len(full_features):
                                micro_env_features = full_features[pos_idx]
                            reloaded = True
                    except Exception as e:
                         logger.debug(f"Failed to compute full micro-env features from coords for {uniprot_id}: {e}")

            if micro_env_features is None:
                 logger.debug(f"Protein {uniprot_id} missing micro-env features, computing on-demand (slow)...")
                 micro_env_features = self._compute_micro_environment_features(structure_coords, pos_idx)
            
            if reloaded:
                # Reload entry and datasets because file handle might have changed
                entry = self.protein_store.get_entry(uniprot_id)
                if entry is None:
                     raise KeyError(f"Protein {uniprot_id} Load ")
                (seq_dataset, seq_len, structure_dataset, structure_mean, 
                 structure_cls, structure_coords, sequence_mean, sequence_str) = self._unpack_entry(entry, uniprot_id)

        seq_window = DataLoadingOptimizer._extract_window_features(seq_dataset, pos_idx, self.fixed_window_size, self.half_window)
        seq_local = DataLoadingOptimizer._extract_window_features(seq_dataset, pos_idx, self.fixed_local_size, self.local_half_window)

        struct_window = None
        struct_local = None
        if self.use_structure and structure_dataset is not None:
            struct_window = DataLoadingOptimizer._extract_window_features(structure_dataset, pos_idx, self.fixed_window_size, self.half_window)
            struct_local = DataLoadingOptimizer._extract_window_features(structure_dataset, pos_idx, self.fixed_local_size, self.local_half_window)

        ptm_type_raw = row['ptm_type'] if 'ptm_type' in row else self.target_ptm_label
        if pd.isna(ptm_type_raw):
            ptm_type_raw = self.target_ptm_label
        ptm_type = _sanitize_ptm_type(ptm_type_raw, self.target_ptm_label, self._ptm_override_cache, "OnDemandPTMDataset")

        label_raw = row['label'] if 'label' in row else None
        has_label = label_raw is not None and not pd.isna(label_raw)
        if has_label:
            try:
                target_label = int(label_raw)
            except (TypeError, ValueError):
                target_label = int(float(label_raw))
        else:
            target_label = 0

        residue_value = row['residue'] if 'residue' in row else None

        return {
            'uniprot_id': uniprot_id,
            'position': position,
            'residue': residue_value,
            'ptm_type': ptm_type,
            'ptm_type_raw': ptm_type_raw,
            'target_ptm_type': self.target_ptm_label,
            'sequence_features': np.array(seq_window, copy=False),
            'local_features': np.array(seq_local, copy=False),
            'global_features': np.array(sequence_mean, copy=True),
            'structure_features': None if struct_window is None else np.array(struct_window, copy=False),
            'structure_local': None if struct_local is None else np.array(struct_local, copy=False),
            'structure_global': None if structure_mean is None else np.array(structure_mean, copy=True),
            'structure_cls_vector': None if structure_cls is None else np.array(structure_cls, copy=True),
            'micro_env_features': micro_env_features,
            'is_target_ptm': target_label,
            'is_phosphorylated': target_label,
            'has_label': has_label,
            'label': target_label if has_label else None,
            'sequence_length': seq_len,
            'sequence': sequence_str,
        }

    def _apply_normalization(self, sample: Dict[str, Any]) -> None:
        for key, stat in self._normalization_stats.items():
            value = sample.get(key)
            if value is None:
                continue
            array = np.array(value, dtype=np.float32, copy=True)
            mean = stat['mean']
            std = stat['std']
            normalized = (array - mean) / std
            sample[key] = normalized.astype(np.float32, copy=False)

    def _to_torch(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        seq_features = torch.from_numpy(np.asarray(sample['sequence_features'], dtype=np.float32))
        local_features = torch.from_numpy(np.asarray(sample['local_features'], dtype=np.float32))
        global_features = torch.from_numpy(np.asarray(sample['global_features'], dtype=np.float32))
        
        micro_env = sample.get('micro_env_features')
        if micro_env is not None:
             micro_env_arr = np.asarray(micro_env, dtype=np.float32)
             # Ensure dimension is 3
             if micro_env_arr.shape[0] > 3:
                 micro_env_arr = micro_env_arr[:3]
             elif micro_env_arr.shape[0] < 3:
                 micro_env_arr = np.pad(micro_env_arr, (0, 3 - micro_env_arr.shape[0]), 'constant')
             micro_env_tensor = torch.from_numpy(micro_env_arr)
        else:
             micro_env_tensor = torch.zeros(3, dtype=torch.float32)

        struct_tensor = None
        if sample['structure_features'] is not None:
            struct_tensor = torch.from_numpy(np.asarray(sample['structure_features'], dtype=np.float32))

        residue_value = sample.get('residue')
        if residue_value is None or (isinstance(residue_value, float) and np.isnan(residue_value)):
            residue_key = None
        else:
            residue_key = str(residue_value).strip().upper()
        residue_type_id = self.residue_to_id.get(residue_key, self.other_residue_id)

        residue_types = torch.full((self.fixed_window_size,), self.other_residue_id, dtype=torch.long)
        
        sequence_str = sample.get('sequence')
        position = int(sample['position'])
        pos_idx = position - 1
        
        if sequence_str:
            seq_len = len(sequence_str)
            start = pos_idx - self.half_window
            end = pos_idx + self.half_window + 1
            
            for i, seq_i in enumerate(range(start, end)):
                if 0 <= seq_i < seq_len:
                    res = sequence_str[seq_i].upper()
                    residue_types[i] = self.residue_to_id.get(res, self.other_residue_id)
        else:
            residue_types[self.center_index] = residue_type_id

        position_ids = torch.arange(self.fixed_window_size, dtype=torch.long) - self.center_index
        relative_offsets = position_ids.clone()

        site_indicator = torch.zeros(self.fixed_window_size, dtype=torch.float32)
        site_indicator[self.center_index] = 1.0

        label_tensor = torch.tensor(float(sample['is_target_ptm']), dtype=torch.float32)

        ptm_type_value = sample['ptm_type']
        ptm_type_id = self.ptm_type_to_id.get(ptm_type_value, 0)

        return {
            'uniprot_id': sample['uniprot_id'],
            'position': sample['position'],
            'residue': residue_value,
            'residue_type_id': residue_type_id,
            'residue_types': residue_types,
            'position_ids': position_ids,
            'relative_position_offsets': relative_offsets,
            'site_indicator': site_indicator,
            'sequence': {
                'window_features': seq_features,
                'local_features': local_features,
                'global_features': global_features,
                'position_ids': position_ids,
                'relative_position_offsets': relative_offsets,
                'site_indicator': site_indicator,
                'residue_types': residue_types,
            },
            'structure': struct_tensor,
            'micro_env_features': micro_env_tensor,
            'label': label_tensor,
            'ptm_type': ptm_type_value,
            'ptm_type_id': ptm_type_id,
        }
