import logging

import numpy as np
from torch.utils.data import Sampler

logger = logging.getLogger(__name__)


class StratifiedBatchSampler(Sampler):
    """
    Stratified batch sampler.

    Ensures the positive/negative ratio in each batch matches the target ratio.
    """
    def __init__(self, labels: np.ndarray, batch_size: int, pos_ratio: float, shuffle: bool = True):
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.pos_ratio = pos_ratio
        self.shuffle = shuffle
        
        self.pos_indices = np.where(self.labels == 1)[0]
        self.neg_indices = np.where(self.labels == 0)[0]
        
        # Compute expected positive/negative counts per batch.
        self.n_pos = int(batch_size * pos_ratio)
        # Ensure at least one positive if positives exist.
        if self.n_pos == 0 and len(self.pos_indices) > 0:
            self.n_pos = 1
        
        self.n_neg = batch_size - self.n_pos
        # Ensure at least one negative if negatives exist.
        if self.n_neg == 0 and len(self.neg_indices) > 0:
            self.n_neg = 1
            self.n_pos = batch_size - self.n_neg
            
        # Fix: compute num_batches based on covering the majority class.
        # Old logic: self.num_batches = int(np.ceil(len(labels) / batch_size))
        # This could drop some negative samples when truncating negatives to satisfy pos_ratio.
        
        batches_needed_pos = 0
        if self.n_pos > 0:
            batches_needed_pos = int(np.ceil(len(self.pos_indices) / self.n_pos))
            
        batches_needed_neg = 0
        if self.n_neg > 0:
            batches_needed_neg = int(np.ceil(len(self.neg_indices) / self.n_neg))
            
        # Take the max so all samples (positive or negative) are covered at least once per epoch.
        self.num_batches = max(batches_needed_pos, batches_needed_neg)
        
        # Safety check: avoid empty datasets.
        if self.num_batches == 0:
             self.num_batches = int(np.ceil(len(labels) / batch_size)) if len(labels) > 0 else 0

        logger.info(f"Initialize: ={batch_size}, Samples ={pos_ratio:.4f}")
        logger.info(f": Samples={self.n_pos}, Samples={self.n_neg}")
        logger.info(f"Epoch: {self.num_batches} Batches Samples (: {int(np.ceil(len(labels) / batch_size))})")
        
    def __iter__(self):
        pos_indices = self.pos_indices.copy()
        neg_indices = self.neg_indices.copy()
        
        if self.shuffle:
            np.random.shuffle(pos_indices)
            np.random.shuffle(neg_indices)
            
        pos_ptr = 0
        neg_ptr = 0
        
        for _ in range(self.num_batches):
            batch_indices = []
            
            # Sample positives.
            for _ in range(self.n_pos):
                if len(pos_indices) > 0:
                    batch_indices.append(pos_indices[pos_ptr % len(pos_indices)])
                    pos_ptr += 1
                
            # Sample negatives.
            for _ in range(self.n_neg):
                if len(neg_indices) > 0:
                    batch_indices.append(neg_indices[neg_ptr % len(neg_indices)])
                    neg_ptr += 1
            
            # Shuffle within the batch.
            if self.shuffle:
                np.random.shuffle(batch_indices)
                
            yield batch_indices

    def __len__(self):
        return self.num_batches


class RotatingBalancedSampler(Sampler):
    """
    DeepMVP-style rotating balanced sampler.

    Properties:
    1. Uses only a subset of negatives per epoch to keep a balanced ratio (1:1 or a specified ratio).
    2. Rotates the negative subset across epochs to cover all negatives over time.
    3. Avoids excessive repetition of positives within an epoch, reducing overfitting risk.
    """
    def __init__(self, labels: np.ndarray, batch_size: int, pos_ratio: float = 0.5, shuffle: bool = True):
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.pos_ratio = pos_ratio
        self.shuffle = shuffle
        
        self.pos_indices = np.where(self.labels == 1)[0]
        self.neg_indices = np.where(self.labels == 0)[0]
        
        # Ensure both classes exist.
        if len(self.pos_indices) == 0 or len(self.neg_indices) == 0:
            raise ValueError(" Samples Samples 0, ")
            
        # Compute per-batch positive/negative counts.
        self.n_pos_per_batch = int(batch_size * pos_ratio)
        if self.n_pos_per_batch == 0: self.n_pos_per_batch = 1
        self.n_neg_per_batch = batch_size - self.n_pos_per_batch
        if self.n_neg_per_batch == 0: self.n_neg_per_batch = 1
        
        # Compute number of batches per epoch.
        # Strategy: use positives as the base so each epoch traverses all positives once,
        # and sample negatives proportionally.
        self.num_batches = int(np.ceil(len(self.pos_indices) / self.n_pos_per_batch))
        
        # Negative pointer used to rotate across epochs.
        self.neg_ptr = 0
        # Pre-shuffle negatives for randomness.
        if self.shuffle:
            np.random.shuffle(self.neg_indices)
            
        logger.info(f"Initialize (DeepMVP Strategy):")
        logger.info(f" Samples: {len(self.pos_indices)}, Samples: {len(self.neg_indices)}")
        logger.info(f": Samples={self.n_pos_per_batch}, Samples={self.n_neg_per_batch}")
        logger.info(f" Epoch Batch: {self.num_batches} ({len(self.pos_indices)} Samples, {self.num_batches * self.n_neg_per_batch} Samples)")
        
    def __iter__(self):
        # Positives: use all each epoch and shuffle.
        batch_pos_indices = self.pos_indices.copy()
        if self.shuffle:
            np.random.shuffle(batch_pos_indices)
            
        # Negatives: slice starting from where the previous epoch ended.
        batch_neg_indices = []
        needed_neg = self.num_batches * self.n_neg_per_batch
        
        current_ptr = self.neg_ptr
        for _ in range(needed_neg):
            batch_neg_indices.append(self.neg_indices[current_ptr % len(self.neg_indices)])
            current_ptr += 1
            
        # Update global pointer for the next epoch.
        self.neg_ptr = current_ptr % len(self.neg_indices)
        
        # Build batches.
        pos_ptr = 0
        neg_ptr_local = 0
        
        for _ in range(self.num_batches):
            batch = []
            
            # Add positives (wrap around if needed).
            for _ in range(self.n_pos_per_batch):
                batch.append(batch_pos_indices[pos_ptr % len(batch_pos_indices)])
                pos_ptr += 1
                
            # Add negatives.
            for _ in range(self.n_neg_per_batch):
                batch.append(batch_neg_indices[neg_ptr_local])
                neg_ptr_local += 1
                
            # Shuffle within the batch.
            if self.shuffle:
                np.random.shuffle(batch)
                
            yield batch
            
    def __len__(self):
        return self.num_batches
