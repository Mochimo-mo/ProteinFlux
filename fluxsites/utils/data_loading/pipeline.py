import logging
from typing import Dict, List, Tuple

import pandas as pd

from utils.ptm_residue_info import resolve_ptm_residue_info
from utils.data_loading.id_utils import _normalize_uniprot_id
from utils.data_loading.optimizer import DataLoadingOptimizer

logger = logging.getLogger(__name__)


def optimize_data_loading(
    train_data_path: str,
    test_data_path: str,
    esm_features_path: str,
    cache_dir: str = None,
    num_workers: int = None,
    target_ptm_type: str = 'phosphorylation',
    window_size: int = 61,
    local_window_size: int = 31,
) -> Tuple[List[Dict], List[Dict], Dict[str, object]]:
    """
    Optimized data loading function.
    
    Args:
        train_data_path: Training data path.
        test_data_path: Test data path.
        esm_features_path: ESM feature file path.
        cache_dir: Cache directory.
        num_workers: Number of worker processes.
        target_ptm_type: Target PTM type.
        window_size: Sequence window size.
        local_window_size: Local window size.
        
    Returns:
        Tuple: (training data, test data, residue mapping info)
    """
    logger.info("Start DataLoad.")

    # Create optimizer.
    optimizer = DataLoadingOptimizer(esm_features_path, num_workers)

    try:
        # Load data.
        train_data = pd.read_csv(train_data_path)
        test_data = pd.read_csv(test_data_path)

        def _clean_dataframe(df: pd.DataFrame, source: str) -> pd.DataFrame:
            raw_count = len(df)
            df = df.copy()
            df['uniprot_id'] = df['uniprot_id'].apply(_normalize_uniprot_id)
            invalid_mask = df['uniprot_id'].isna()
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                logger.warning(
                    f"{source} {invalid_count} UniProt ID ({invalid_count / max(raw_count, 1) * 100:.2f}% ), "
                )
                df = df.loc[~invalid_mask].copy()
            coerced_count = int((df['uniprot_id'].apply(lambda v: not isinstance(v, str))).sum())
            if coerced_count > 0:
                # Should not happen, but cast again for safety.
                df['uniprot_id'] = df['uniprot_id'].astype(str)
                logger.debug(f"{source} {coerced_count} UniProt ID ")
            return df

        train_data = _clean_dataframe(train_data, "TrainingData")
        test_data = _clean_dataframe(test_data, "TestData")

        logger.info(f"LoadTrainingData: {len(train_data)} Samples")
        logger.info(f"LoadTestData: {len(test_data)} Samples")

        # Collect all required protein IDs.
        all_protein_ids = set(train_data['uniprot_id'].unique()) | set(test_data['uniprot_id'].unique())
        logger.info(f" Load {len(all_protein_ids)} Protein ")

        train_residue_series = train_data['residue'].dropna().astype(str).str.strip()
        observed_residues = {res for res in train_residue_series if res}
        residue_info = resolve_ptm_residue_info(target_ptm_type, observed_residues)
        logger.info(
            " LoadUse Residue Training: %s",
            residue_info['residue_to_id'],
        )

        test_residue_series = test_data['residue'].dropna().astype(str).str.strip()
        unseen_test_residues = sorted({res for res in test_residue_series if res} - observed_residues)
        if unseen_test_residues:
            logger.info(
                "Test Training Residue %s, Other",
                unseen_test_residues,
            )

        # Preload protein features.
        protein_features = optimizer.preload_protein_features(list(all_protein_ids), cache_dir)

        # Batch extract features.
        train_processed = optimizer.batch_extract_features(
            train_data,
            protein_features,
            window_size=window_size,
            local_window_size=local_window_size,
            target_ptm_type=target_ptm_type,
        )
        test_processed = optimizer.batch_extract_features(
            test_data,
            protein_features,
            window_size=window_size,
            local_window_size=local_window_size,
            target_ptm_type=target_ptm_type,
        )

        logger.info(" DataLoadCompleted")

        return train_processed, test_processed, residue_info
    finally:
        optimizer.close()
