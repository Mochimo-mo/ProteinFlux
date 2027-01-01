import os
import numpy as np
import pandas as pd
from pathlib import Path
from utils.ptm_residue_info import resolve_ptm_residue_info
from utils.feature_normalization import FeatureNormalizer
from utils.feature_reduction import FeatureReducer
from torch.utils.data import Subset
from sklearn.model_selection import GroupShuffleSplit
from typing import Dict, Optional, Set
from data.unified_data_processor import UnifiedDataProcessor, UnifiedPTMDataset
from utils.data_loading_optimizer import DataLoadingOptimizer, LazyProteinFeatureStore, OnDemandPTMDataset, normalize_uniprot_id


class TrainingDataPrepMixin:
    """Data preparation mixin for :class:`EnhancedPTMsTrainer`."""

    def _filter_missing_feature_samples(
        self,
        df: pd.DataFrame,
        protein_store: LazyProteinFeatureStore,
        dataset_name: str,
    ) -> pd.DataFrame:
        """Remove samples missing precomputed features to prevent downstream dataset construction errors."""
        if df.empty:
            return df

        unique_ids: Set[str] = set()
        for uniprot_id in df['uniprot_id'].values:
            normalized = "" if uniprot_id is None else str(uniprot_id).strip()
            if normalized:
                unique_ids.add(normalized)

        missing_proteins: Set[str] = set()
        for protein_id in unique_ids:
            entry = protein_store.get_entry(protein_id)
            if entry is None:
                missing_proteins.add(protein_id)

        if not missing_proteins:
            return df

        drop_mask = df['uniprot_id'].isin(missing_proteins)
        removed_samples = int(drop_mask.sum())
        filtered_df = df.loc[~drop_mask].reset_index(drop=True)

        examples = sorted(missing_proteins)
        preview = ', '.join(examples[:5])
        if len(examples) > 5:
            preview += ' ...'

        self.logger.warning(
            "%s %d Samples, %d Protein: %s",
            dataset_name,
            removed_samples,
            len(missing_proteins),
            preview if preview else ' ',
        )

        if filtered_df.empty:
            raise RuntimeError(f"{dataset_name}, Training")

        return filtered_df

    def _filter_position_out_of_range_samples(
        self,
        df: pd.DataFrame,
        protein_store: LazyProteinFeatureStore,
        dataset_name: str,
    ) -> pd.DataFrame:
        """Filter samples with out-of-range or invalid positions to avoid window-construction errors."""
        if df.empty:
            return df

        # Normalize UniProt IDs and convert positions to numeric values
        normalized_ids = df['uniprot_id'].astype(str).str.strip()
        positions_numeric = pd.to_numeric(df['position'], errors='coerce')

        # Cache protein sequence lengths to avoid repeated HDF5 access
        seq_length_map: Dict[str, Optional[int]] = {}
        for protein_id in normalized_ids.unique():
            if not protein_id:
                seq_length_map[protein_id] = None
                continue
            try:
                seq_length_map[protein_id] = protein_store.get_sequence_length(protein_id)
            except Exception as exc:
                self.logger.warning(" Protein %s Failed: %s", protein_id, exc)
                seq_length_map[protein_id] = None

        seq_lengths = normalized_ids.map(seq_length_map)

        # Flag non-integer or invalid positions
        fractional_mask = (~positions_numeric.isna()) & (np.floor(positions_numeric) != positions_numeric)
        invalid_mask = positions_numeric.isna() | fractional_mask | (positions_numeric < 1)
        invalid_mask |= seq_lengths.isna()
        invalid_mask |= positions_numeric > seq_lengths

        invalid_count = int(invalid_mask.sum())
        if invalid_count:
            sample_entries = []
            for uid, pos_val, len_val in zip(
                normalized_ids[invalid_mask],
                positions_numeric[invalid_mask],
                seq_lengths[invalid_mask],
            ):
                if len(sample_entries) >= 5:
                    break
                if pd.isna(pos_val):
                    pos_display = 'NaN'
                elif float(pos_val).is_integer():
                    pos_display = f"{int(pos_val)}"
                else:
                    pos_display = f"{pos_val:.3f}"

                len_display = 'NaN' if pd.isna(len_val) else f"{int(len_val)}"
                sample_entries.append(f"{uid}:{pos_display}>{len_display}")

            preview = ', '.join(sample_entries)
            self.logger.warning(
                "%s %d Samples: %s",
                dataset_name,
                invalid_count,
                preview if preview else ' ',
            )

        filtered_df = df.loc[~invalid_mask].copy()
        if filtered_df.empty:
            raise RuntimeError(f"{dataset_name} Samples, Training")

        valid_positions = positions_numeric.loc[~invalid_mask].round().astype(int)
        filtered_df.loc[:, 'uniprot_id'] = normalized_ids.loc[~invalid_mask].values
        filtered_df.loc[:, 'position'] = valid_positions.values
        filtered_df.reset_index(drop=True, inplace=True)

        return filtered_df

    def _filter_samples_with_structure(self, samples, dataset_name, return_indices: bool = False):
        """Filter samples missing structure features."""
        # Skip when structure features are disabled in config
        if not self.config.use_structure:
            if return_indices:
                return samples, list(range(len(samples)))
            return samples

        if not samples:
            return (samples, list(range(len(samples)))) if return_indices else samples

        filtered = []
        indices = []
        for idx, sample in enumerate(samples):
            struct_value = sample.get('structure_features')
            if struct_value is None:
                continue
            if np.asarray(struct_value).size == 0:
                continue
            filtered.append(sample)
            indices.append(idx)
        dropped = len(samples) - len(filtered)

        if dropped > 0:
            self.logger.info(f"{dataset_name} {dropped} Samples ({dropped/len(samples)*100:.1f}%)" if len(samples) > 0 else f"{dataset_name} {dropped} Samples")

        if not filtered:
            self.logger.warning(f"{dataset_name} Samples, Use Data")
            return (samples, list(range(len(samples)))) if return_indices else samples

        if return_indices:
            return filtered, indices
        return filtered

    def _apply_feature_normalization(self, train_samples, extra_datasets=None):
        """Apply feature normalization and reuse the same parameters for additional datasets."""
        if not self.enable_feature_normalization:
            self.logger.info(" Disable,Skip ")
            self.feature_normalizer = None
            return

        if not train_samples:
            self.logger.warning("TrainingSamples,Skip ")
            return

        extra_datasets = extra_datasets or {}
        self.feature_normalizer = FeatureNormalizer()
        self.feature_normalizer.fit(train_samples)
        self.feature_normalizer.transform(train_samples)

        for name, dataset in extra_datasets.items():
            if not dataset:
                self.logger.info(f"{name} Dataset,Skip ")
                continue
            self.feature_normalizer.transform(dataset)
            self.logger.info(f" {name} Dataset (Samples: {len(dataset)})")

        stats_path = self.output_dir / 'normalization_stats.npz'
        self.feature_normalizer.save(stats_path)
        self.logger.info(f" Parameters Save: {stats_path}")

    def _filter_structure_by_index(self, dataset, dataset_name):
        """Streaming filter: only check structure availability and return valid indices without materializing samples."""
        valid_indices = []
        dropped_count = 0
        total_count = len(dataset)
        
        self.logger.info(f"Start {dataset_name}.")
        
        # Batch checks for efficiency
        batch_size = 1000
        for batch_start in range(0, total_count, batch_size):
            batch_end = min(batch_start + batch_size, total_count)
            
            for idx in range(batch_start, batch_end):
                # Read only required metadata; do not load full samples
                row = dataset.data_frame.iloc[idx]
                uniprot_id = str(row['uniprot_id'])
                
                # Check whether the protein has structure features
                has_structure = dataset.protein_store.has_structure(uniprot_id)
                
                if has_structure:
                    valid_indices.append(idx)
                else:
                    dropped_count += 1
            
            # Periodic progress report
            if (batch_end % 10000) == 0 or batch_end == total_count:
                self.logger.info(f" {batch_end}/{total_count} Samples")
        
        if dropped_count > 0:
            self.logger.info(
                f"{dataset_name} {dropped_count} Samples "
                f"({dropped_count/total_count*100:.1f}%)"
            )
        
        if not valid_indices:
            self.logger.warning(f"{dataset_name} Samples, Use Samples")
            return list(range(total_count))
        
        self.logger.info(f"{dataset_name} {len(valid_indices)}/{total_count} Samples")
        return valid_indices

    def _apply_feature_normalization_lazy(self, dataset, valid_indices):
        """Stream computation of normalization statistics over valid samples without loading everything into memory."""
        if not self.enable_feature_normalization:
            self.logger.info(" Disable,Skip ")
            self.feature_normalizer = None
            return

        self.feature_normalizer = FeatureNormalizer()

        total_samples = len(valid_indices)
        if total_samples == 0:
            self.logger.warning(" TrainingSamples,Skip ")
            return

        self.logger.info(f" {total_samples} TrainingSamples Parameters.")

        visited = 0
        processed = 0
        skipped = 0
        log_interval = max(1000, total_samples // 20) if total_samples > 0 else 1000

        def sample_iterator():
            nonlocal visited, processed, skipped
            for idx in valid_indices:
                visited += 1
                try:
                    sample = dataset._build_raw_sample(idx)
                except Exception as exc:
                    skipped += 1
                    if skipped <= 5 or skipped % 500 == 0:
                        self.logger.warning("Skip Samples %d: %s", idx, exc)
                    continue
                processed += 1
                if visited % log_interval == 0 or visited == total_samples:
                    self.logger.info(": %d/%d", visited, total_samples)
                yield sample

        self.feature_normalizer.fit_incremental(sample_iterator())

        # Finalize statistics
        self.feature_normalizer.finalize_stats()

        stats_path = self.output_dir / 'normalization_stats.npz'
        self.feature_normalizer.save(stats_path)
        self.logger.info(
            " Parameters Save: %s (Samples: %d, Skip: %d)",
            stats_path,
            processed,
            skipped,
        )

    def _split_train_val_by_protein_lazy(self, dataset, base_dataset, valid_indices, val_ratio, seed):
        """Split train/val by protein groups (lazy version) to avoid materializing the full dataset."""
        if not 0 < val_ratio < 0.5:
            self.logger.warning(f"Validation {val_ratio} (0, 0.5), 0.2")
            val_ratio = 0.2

        # Stream extraction of group information and labels
        groups = []
        labels = []
        
        self.logger.info(" Protein Info.")
        batch_size = 1000
        total_samples = len(valid_indices)
        
        for batch_start in range(0, total_samples, batch_size):
            batch_end = min(batch_start + batch_size, total_samples)
            batch_indices = valid_indices[batch_start:batch_end]
            
            for idx in batch_indices:
                row = base_dataset.data_frame.iloc[idx]
                uniprot_id = str(row.get('uniprot_id', f'sample_{idx}'))
                groups.append(uniprot_id)
                
                # Extract labels
                label_value = row.get('label')
                if label_value is None or pd.isna(label_value):
                    label_value = 0
                labels.append(int(label_value))
            
            if (batch_end % 10000) == 0 or batch_end == total_samples:
                self.logger.info(f" {batch_end}/{total_samples} Samples Info")
        
        groups = np.array(groups)
        labels = np.array(labels)
        indices = np.array(valid_indices)

        # Split by protein groups
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(splitter.split(indices, groups=groups))

        train_subset = Subset(dataset, list(train_idx))
        val_subset = Subset(dataset, list(val_idx))

        train_proteins = np.unique(groups[train_idx])
        val_proteins = np.unique(groups[val_idx])
        overlap = np.intersect1d(train_proteins, val_proteins)

        train_labels = labels[train_idx]
        val_labels = labels[val_idx]

        stats = {
            'train_proteins': len(train_proteins),
            'val_proteins': len(val_proteins),
            'overlap_proteins': len(overlap),
            'train_pos': int(train_labels.sum()),
            'train_neg': int(len(train_labels) - train_labels.sum()),
            'val_pos': int(val_labels.sum()),
            'val_neg': int(len(val_labels) - val_labels.sum())
        }

        return train_subset, val_subset, stats

    def _update_config_with_dataset_metadata(self, dataset):
        """Update model config from dataset metadata to keep explicit-embedding dimensions consistent."""
        if dataset is None:
            return

        if hasattr(dataset, 'ptm_type_to_id'):
            ptm_mapping = dict(dataset.ptm_type_to_id)
            num_ptm_types = max(1, len(ptm_mapping))
            self.config['ptm_type_to_id'] = ptm_mapping
            self.config['num_ptm_types'] = num_ptm_types

        if hasattr(dataset, 'residue_vocab_size'):
            self.config['num_residue_types'] = int(dataset.residue_vocab_size)
        elif hasattr(dataset, 'residue_to_id'):
            self.config['num_residue_types'] = len(getattr(dataset, 'residue_to_id', {}))
        else:
            self.config.setdefault('num_residue_types', 4)

        if hasattr(dataset, 'residue_to_id'):
            self.config['residue_to_id'] = dict(dataset.residue_to_id)

        if hasattr(dataset, 'fixed_window_size'):
            max_positions = int(dataset.fixed_window_size * 2)
            current_max = int(self.config.get('max_position_embeddings', 0) or 0)
            self.config['max_position_embeddings'] = max(current_max, max_positions, dataset.fixed_window_size)

    # ------------------------------------------------------------------
    # DataLoader management helpers
    # ------------------------------------------------------------------

    def prepare_data(self):
        """Prepare data."""
        self.logger.info("="*80)
        self.logger.info("StartData ")
        self.logger.info("="*80)
        self.logger.info(f" PTM: {self.target_ptm_type}")

        # Check whether to use the optimized data loader
        use_optimized_loading = self.config.get('use_optimized_loading', True)

        if use_optimized_loading:
            return self.prepare_data_optimized()
        else:
            return self.prepare_data_original()

    def prepare_data_original(self):
        """Original data loading method using UnifiedDataProcessor as fallback."""
        self.logger.info("Using original data loading method (UnifiedDataProcessor)...")
        
        train_path = self.config.get('train_data_path')
        test_path = self.config.get('test_data_path')
        features_path = self.config.get('features_path')
        
        processor = UnifiedDataProcessor(
            train_path=train_path,
            test_path=test_path,
            esm_features_path=features_path,
            window_size=self.config.get('window_size', 61),
            local_window_size=self.config.get('local_window_size', 31),
            target_ptm_type=self.target_ptm_type
        )
        
        train_data = processor.prepare_train_dataset()
        test_data = processor.prepare_test_dataset()
        
        train_dataset = UnifiedPTMDataset(
            train_data, 
            fixed_window_size=self.config.get('window_size', 61),
            target_ptm_type=self.target_ptm_type
        )
        test_dataset = UnifiedPTMDataset(
            test_data, 
            fixed_window_size=self.config.get('window_size', 61),
            target_ptm_type=self.target_ptm_type
        )
        
        # Split train/val
        val_ratio = self.config.get('val_ratio', 0.2)
        seed = self.config.get('seed', 42)
        
        # Use simple split for fallback (or reuse the protein split logic if possible, but keep it simple here)
        # To reuse _split_train_val_by_protein, we need to adapt inputs.
        # But _split_train_val_by_protein expects dataset and processed_data (list of dicts).
        # train_dataset.data is processed_data.
        
        train_subset, val_subset, split_stats = self._split_train_val_by_protein(
            train_dataset,
            train_data,
            val_ratio,
            seed
        )
        
        self.logger.info("Dataset split (Original):")
        self.logger.info(f"  Train: {len(train_subset)}, Val: {len(val_subset)}")
        
        self._build_all_data_loaders(train_subset, val_subset, test_dataset)
        return True

    def prepare_data_optimized(self):
        """Prepare data using the optimized data loader."""
        self.logger.info("Use DataLoad.")


        # Resolve paths from config
        train_data_path = self.config.get('train_data_path')
        test_data_path = self.config.get('test_data_path')
        features_path = self.config.get('features_path')
        fasta_dir = self.config.get('fasta_dir')
        pdb_dir = self.config.get('pdb_dir')

        # Validate required paths
        if not train_data_path:
            raise ValueError("Config 'train_data_path'")
        if not test_data_path:
            raise ValueError("Config 'test_data_path'")
        if not features_path:
            raise ValueError("Config 'features_path'")
        
        if pdb_dir:
            self.logger.info(f"PDB Directory: {pdb_dir}")
        else:
            self.logger.warning("Config 'pdb_dir', ")

        # Configure cache directory (supports shared cache)
        cache_dir_config = self.config.get('protein_cache_dir') or getattr(self.args, 'protein_cache_dir', None)
        if cache_dir_config:
            cache_dir = Path(cache_dir_config)
        else:
            cache_dir = self.output_dir / 'protein_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"TrainingData Path: {train_data_path}")
        self.logger.info(f"TestData Path: {test_data_path}")
        self.logger.info(f" Path: {features_path}")
        self.logger.info(f" Directory: {cache_dir}")

        optimizer: Optional[DataLoadingOptimizer] = None
        try:
            window_size = self.config.get('window_size', 61)
            local_window_size = self.config.get('local_window_size', 31)

            lazy_loading_flag = self._parse_bool(self.config.get('lazy_loading'), True)
            self.config['lazy_loading'] = lazy_loading_flag

            lazy_cache_size_cfg = self._parse_int(self.config.get('lazy_cache_size'), default=None, minimum=32)
            if lazy_cache_size_cfg is not None:
                self.logger.info(" Load %d Protein", lazy_cache_size_cfg)
                self.config['lazy_cache_size'] = lazy_cache_size_cfg
            else:
                self.logger.info(" Load Use PTM_LAZY_CACHE_MAX_ENTRIES ")

            optimizer = DataLoadingOptimizer(
                features_path,
                num_workers=self.args.num_workers,
                lazy_loading=lazy_loading_flag,
                fasta_dir=fasta_dir,
                pdb_dir=pdb_dir,
            )

            def _clean_dataframe(df: pd.DataFrame, source: str) -> pd.DataFrame:
                raw_count = len(df)
                df = df.copy()
                df['uniprot_id'] = df['uniprot_id'].apply(normalize_uniprot_id)
                invalid_mask = df['uniprot_id'].isna()
                invalid_count = int(invalid_mask.sum())
                if invalid_count > 0:
                    self.logger.warning(
                        f"{source} {invalid_count} UniProt ID ({invalid_count / max(raw_count, 1) * 100:.2f}% ), "
                    )
                    df = df.loc[~invalid_mask].copy()
                try:
                    df['uniprot_id'] = df['uniprot_id'].astype(str)
                except Exception:
                    pass
                df.reset_index(drop=True, inplace=True)
                return df

            train_df = pd.read_csv(train_data_path)
            test_df = pd.read_csv(test_data_path)

            train_df = _clean_dataframe(train_df, "TrainingData")
            test_df = _clean_dataframe(test_df, "TestData")

            def _apply_sample_limit(df: pd.DataFrame, limit: int | None, source: str) -> pd.DataFrame:
                if limit is None:
                    return df
                try:
                    limit_value = int(limit)
                except (TypeError, ValueError):
                    return df
                if limit_value <= 0 or len(df) <= limit_value:
                    return df
                seed_value = int(getattr(self.args, 'seed', 42))
                self.logger.info(f"{source}: subsampling {limit_value} / {len(df)} samples for a smoke run")
                return df.sample(n=limit_value, random_state=seed_value).reset_index(drop=True)

            train_df = _apply_sample_limit(train_df, getattr(self.args, 'max_train_samples', None), "TrainingData")
            test_df = _apply_sample_limit(test_df, getattr(self.args, 'max_test_samples', None), "TestData")

            self.logger.info(f"LoadTrainingData: {len(train_df)} Samples")
            self.logger.info(f"LoadTestData: {len(test_df)} Samples")

            # 1. Precompute micro-environment features for all relevant proteins. This is important for 50k+ samples and
            #    significantly reduces DataLoader overhead.
            all_initial_pids = sorted(list(set(train_df['uniprot_id'].unique()) | set(test_df['uniprot_id'].unique())))
            self.logger.info(f" {len(all_initial_pids)} Protein.")
            
            # In lazy mode, only return the micro-environment feature dict and avoid keeping HDF5 handles open.
            micro_env_cache = optimizer.preload_protein_features(all_initial_pids, cache_dir=cache_dir)
            
            # 2. Initialize the actual feature store and inject the precomputed micro-environment features
            store_settings = optimizer.h5_cache_settings
            protein_store = LazyProteinFeatureStore(
                features_path,
                lazy_loading=optimizer.lazy_loading,
                h5_cache_bytes=store_settings['rdcc_nbytes'],
                h5_cache_slots=store_settings['rdcc_nslots'],
                h5_cache_w0=store_settings['rdcc_w0'],
                max_lazy_cache_entries=lazy_cache_size_cfg,
                fasta_dir=fasta_dir,
                pdb_dir=pdb_dir,
                micro_env_cache=micro_env_cache,
            )

            train_df = self._filter_missing_feature_samples(train_df, protein_store, "TrainingData")
            test_df = self._filter_missing_feature_samples(test_df, protein_store, "TestData")

            train_df = self._filter_position_out_of_range_samples(train_df, protein_store, "TrainingData")
            test_df = self._filter_position_out_of_range_samples(test_df, protein_store, "TestData")

            self.logger.info(f" TrainingData: {len(train_df)} Samples")
            self.logger.info(f" TestData: {len(test_df)} Samples")

            all_protein_ids = sorted(list(set(train_df['uniprot_id'].unique()) | set(test_df['uniprot_id'].unique())))
            protein_store.register_known_proteins(all_protein_ids)
            
            if micro_env_cache:
                self.logger.info(f" {len(micro_env_cache)} Protein ")
            else:
                self.logger.warning(", ")

            train_residue_series = train_df['residue'].dropna().astype(str).str.strip()
            observed_residues = {res for res in train_residue_series if res}
            residue_info = resolve_ptm_residue_info(self.target_ptm_type, observed_residues)
            self.logger.info(
                " LoadUse Residue Training: %s",
                residue_info['residue_to_id'],
            )

            test_residue_series = test_df['residue'].dropna().astype(str).str.strip()
            unseen_test_residues = sorted({res for res in test_residue_series if res} - observed_residues)
            if unseen_test_residues:
                self.logger.info(
                    "Test Training Residue %s, Other",
                    unseen_test_residues,
                )

            optimizer.close()

            # ----------------------------------------------------------------
            # PCA dimensionality reduction (load model)
            # ----------------------------------------------------------------
            feature_reducer = None
            # Try multiple candidate locations for a PCA model
            possible_pca_paths = [
                os.path.join(os.path.dirname(self.args.train_data_path), "pca_models.joblib"),
                os.path.join(os.getcwd(), "sumoylation_data_2", "pca_models.joblib"),
                "sumoylation_data_2/pca_models.joblib"
            ]
            
            pca_model_path = None
            for path in possible_pca_paths:
                if os.path.exists(path):
                    pca_model_path = path
                    break
            
            if pca_model_path:
                self.logger.info(f"[PCA] PCA Model: {os.path.abspath(pca_model_path)}, Load.")
                try:
                    feature_reducer = FeatureReducer()
                    feature_reducer.load(pca_model_path)
                    self.logger.info("[PCA]ModelLoad, DataLoad ")
                    
                    # Update feature dimensions in config
                    if 'sequence_features' in feature_reducer.models:
                        seq_dim = feature_reducer.models['sequence_features'].n_components_
                        self.config['seq_feature_dim'] = int(seq_dim)
                        self.logger.info(f"[PCA]: {seq_dim}")
                        
                    if 'structure_features' in feature_reducer.models:
                        struct_dim = feature_reducer.models['structure_features'].n_components_
                        self.config['struct_feature_dim'] = int(struct_dim)
                        self.logger.info(f"[PCA]: {struct_dim}")
                        
                except Exception as e:
                    self.logger.error(f"[PCA]Load PCA ModelFailed: {e}")
                    feature_reducer = None
            else:
                self.logger.warning(f"[PCA] Path PCA Model: {possible_pca_paths}, Skip!")

            self.logger.info(" Load Dataset.")

            train_base_dataset = OnDemandPTMDataset(
                train_df,
                protein_store,
                window_size=window_size,
                local_window_size=local_window_size,
                target_ptm_type=self.target_ptm_type,
                residue_info=residue_info,
                feature_reducer=feature_reducer,
            )
            test_base_dataset = OnDemandPTMDataset(
                test_df,
                protein_store,
                window_size=window_size,
                local_window_size=local_window_size,
                target_ptm_type=self.target_ptm_type,
                residue_info=residue_info,
                feature_reducer=feature_reducer,
            )

            # Streaming filter: only check structure availability and return valid indices without materializing samples.
            # Skip structure filtering when structure features are disabled.
            use_structure = self.config.get('use_structure', True)
            filter_structure = self.config.get('filter_missing_structure', True) and use_structure
            if filter_structure:
                train_valid_indices = self._filter_structure_by_index(train_base_dataset, "Training")
                test_valid_indices = self._filter_structure_by_index(test_base_dataset, "Test")
            else:
                if not use_structure:
                    self.logger.info(" Disable,Skip,Use Samples")
                train_valid_indices = list(range(len(train_base_dataset)))
                test_valid_indices = list(range(len(test_base_dataset)))

            train_dataset = train_base_dataset if not filter_structure else Subset(train_base_dataset, train_valid_indices)
            test_dataset = test_base_dataset if not filter_structure else Subset(test_base_dataset, test_valid_indices)

            self.residue_info = residue_info
            self.full_train_dataset = train_dataset
            if self.residue_info:
                self.logger.info(f"Use Residue: {self.residue_info['residue_to_id']}")

            self._update_config_with_dataset_metadata(train_base_dataset)

            val_ratio = self.config.get('val_ratio', 0.2)
            seed = self.config.get('seed', 42)
            train_subset, val_subset, split_stats = self._split_train_val_by_protein_lazy(
                train_dataset,
                train_base_dataset,
                train_valid_indices,
                val_ratio,
                seed,
            )

            # ----------------------------------------------------------------
            # Feature normalization (leakage fix)
            # ----------------------------------------------------------------
            # The normalizer must be fit on the TRAINING split only, and only
            # AFTER the train/val protein split, so that no validation sample
            # ever influences the fitted statistics. Previously this ran over
            # the whole training pool before the split, leaking validation
            # features into the normalization parameters used at train time.
            normalization_stats = None
            if self.enable_feature_normalization:
                self.logger.info("Start Parameters.")
                train_base_indices = self._resolve_base_indices(train_subset)
                self._apply_feature_normalization_lazy(train_base_dataset, list(train_base_indices))
                normalization_stats = self.feature_normalizer.get_stats() if self.feature_normalizer else None
            else:
                self.logger.info(" ConfigDisable,Skip ")

            # Stats are fit on train only, then applied to every split.
            train_base_dataset.set_normalization_stats(normalization_stats)
            test_base_dataset.set_normalization_stats(normalization_stats)

            self.logger.info("Dataset Completed:")
            self.logger.info(f" Training: {len(train_subset)} Samples,Protein: {split_stats['train_proteins']}, Samples: {split_stats['train_pos']}, Samples: {split_stats['train_neg']}")
            self.logger.info(f" Validation: {len(val_subset)} Samples,Protein: {split_stats['val_proteins']}, Samples: {split_stats['val_pos']}, Samples: {split_stats['val_neg']}")
            self.logger.info(f" Protein: {split_stats['overlap_proteins']}")
            self.logger.info(f" Test: {len(test_dataset)} Samples")

            self._initialize_loader_management()
            self._build_all_data_loaders(train_subset, val_subset, test_dataset)

            self.logger.info(" DataLoad CreateCompleted")
            return True

        except Exception as e:
            self.logger.error(f" DataLoadFailed: {e}")
            self.logger.info(" DataLoad.")
            return self.prepare_data_original()
        finally:
            if optimizer is not None:
                optimizer.close()

   
    

    def _split_train_val_by_protein(self, dataset, processed_data, val_ratio, seed):
        """Split train/val by protein groups to reduce data leakage."""
        if not 0 < val_ratio < 0.5:
            self.logger.warning(f"Validation {val_ratio} (0, 0.5), 0.2")
            val_ratio = 0.2

        groups = np.array([sample.get('uniprot_id', '') for sample in processed_data])
        indices = np.arange(len(processed_data))

        splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(splitter.split(indices, groups=groups))

        train_subset = Subset(dataset, list(train_idx))
        val_subset = Subset(dataset, list(val_idx))

        train_proteins = np.unique(groups[train_idx])
        val_proteins = np.unique(groups[val_idx])
        overlap = np.intersect1d(train_proteins, val_proteins)

        train_labels = np.array([
            processed_data[i].get('is_target_ptm', processed_data[i].get('is_phosphorylated', 0))
            for i in train_idx
        ])
        val_labels = np.array([
            processed_data[i].get('is_target_ptm', processed_data[i].get('is_phosphorylated', 0))
            for i in val_idx
        ])

        stats = {
            'train_proteins': len(train_proteins),
            'val_proteins': len(val_proteins),
            'overlap_proteins': len(overlap),
            'train_pos': int(train_labels.sum()),
            'train_neg': int(len(train_labels) - train_labels.sum()),
            'val_pos': int(val_labels.sum()),
            'val_neg': int(len(val_labels) - val_labels.sum())
        }

        return train_subset, val_subset, stats
