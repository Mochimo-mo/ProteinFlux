"""
Enhanced loss module (focal loss + contrastive learning).

Extracted verbatim from ``utils.training_utils_enhanced``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnhancedLoss(nn.Module):
    """Enhanced loss: focal loss + contrastive learning."""
    def __init__(self, alpha=0.25, gamma=2.0, temperature=0.07):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.temperature = temperature
        
    def focal_loss(self, predictions, targets):
        """Focal loss for class imbalance."""
        # Ensure targets are float for BCE
        targets = targets.float()
        
        # Calculate BCE with logits
        ce_loss = F.binary_cross_entropy_with_logits(predictions, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        # Calculate alpha_t
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        focal_loss = alpha_t * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()
    
    def contrastive_loss(self, features, labels):
        """Contrastive loss to improve feature representations."""
        if features is None:
            return torch.tensor(0.0, device=labels.device)
            
        # Normalize features
        features = F.normalize(features, p=2, dim=1)
        
        # Feature similarity matrix.
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # Build positive/negative masks.
        labels = labels.float().view(-1, 1)
        positive_mask = (labels == labels.T).float()
        
        # Mask out self-similarity
        mask_diag = torch.eye(labels.shape[0], device=labels.device)
        positive_mask = positive_mask - mask_diag
        
        negative_mask = 1 - positive_mask - mask_diag
        
        # Contrastive loss.
        # Log-Sum-Exp trick for numerical stability could be used, but following report logic:
        exp_sim = torch.exp(similarity_matrix)
        
        # Mask out self-similarity from exp_sim
        exp_sim = exp_sim * (1 - mask_diag)
        
        positive_sum = (exp_sim * positive_mask).sum(dim=1)
        negative_sum = (exp_sim * negative_mask).sum(dim=1)
        
        # Avoid division by zero
        denominator = positive_sum + negative_sum + 1e-8
        
        # Only compute loss for samples that have positives (other than themselves)
        has_positives = positive_mask.sum(dim=1) > 0
        
        if has_positives.sum() == 0:
             return torch.tensor(0.0, device=features.device)

        loss = -torch.log((positive_sum[has_positives] + 1e-8) / denominator[has_positives])
        return loss.mean()
