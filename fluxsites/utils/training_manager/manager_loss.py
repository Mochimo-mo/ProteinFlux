"""
Loss mixin.

Holds the loss computation helpers (basic loss, OHEM, focal/MCC/label-smoothing
losses). Method bodies are moved verbatim from ``utils.training_utils_enhanced``.
"""

import torch
import torch.nn.functional as F


class LossMixin:
    """Loss computation helpers for the enhanced training manager."""

    def _compute_loss(self, logits, labels, features=None):
        """Compute loss."""
        if hasattr(self.model, 'compute_enhanced_loss'):
            # TODO: Update model interface to accept features if needed
            return self.model.compute_enhanced_loss(
                logits, labels, 
                use_focal=self.loss_config['use_focal_loss'],
                use_label_smooth=self.loss_config['use_label_smoothing']
            )
        else:
            return self._compute_basic_loss(logits, labels, features)
    
    def _compute_basic_loss(self, logits, labels, features=None):
        """Compute the base loss, with optional OHEM (hard negative mining)."""
        loss = None
        
        # Prepare reduction mode.
        # When hard negative mining is enabled, per-sample loss is required.
        use_ohem = self.loss_config.get('use_hard_negative_mining', False)
        reduction = 'none' if use_ohem else 'mean'
        
        # Focal loss.
        if self.loss_config.get('use_focal_loss', False):
            # Adaptive weighting path.
            if self.loss_config.get('use_adaptive_weighting', False) and self.adaptive_weight_scheduler:
                weights = self.adaptive_weight_scheduler.weights
                sample_weights = torch.where(labels == 1, weights[1], weights[0])
                
                alpha = self.loss_config.get('focal_alpha', 0.25)
                gamma = self.loss_config.get('focal_gamma', 2.0)
                bce_loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
                pt = torch.exp(-bce_loss)
                alpha_t = torch.where(labels == 1, alpha, 1 - alpha)
                focal_loss_per_sample = alpha_t * (1 - pt) ** gamma * bce_loss
                
                # Apply adaptive weights.
                per_sample_loss = focal_loss_per_sample * sample_weights
                
                if use_ohem:
                    loss = self._apply_ohem(per_sample_loss, labels)
                else:
                    loss = per_sample_loss.mean()
            else:
                # Standard focal loss.
                if use_ohem:
                    # EnhancedLoss.focal_loss returns a mean-reduced loss. For OHEM we need per-sample losses,
                    # so re-implement the focal loss here with reduction='none'.
                    alpha = self.loss_config.get('focal_alpha', 0.25)
                    gamma = self.loss_config.get('focal_gamma', 2.0)
                    bce_loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
                    pt = torch.exp(-bce_loss)
                    alpha_t = torch.where(labels == 1, alpha, 1 - alpha)
                    per_sample_loss = alpha_t * (1 - pt) ** gamma * bce_loss
                    loss = self._apply_ohem(per_sample_loss, labels)
                else:
                    loss = self.enhanced_loss.focal_loss(logits, labels)
                
            if self.loss_config.get('use_label_smoothing', False):
                smooth_loss = self._label_smooth_loss(logits, labels)
                weight = self.loss_config.get('loss_combination_weight', 0.5)
                loss = (weight * loss + (1 - weight) * smooth_loss)
        elif self.loss_config.get('use_label_smoothing', False):
            loss = self._label_smooth_loss(logits, labels)
        else:
            # Standard BCE.
            if self.pos_weight is not None:
                # ... (Adaptive weighting check)
                 if self.loss_config.get('use_adaptive_weighting', False) and self.adaptive_weight_scheduler:
                     weights = self.adaptive_weight_scheduler.weights
                     dynamic_pos_weight = weights[1] / (weights[0] + 1e-8)
                     per_sample_loss = F.binary_cross_entropy_with_logits(logits, labels.float(), pos_weight=dynamic_pos_weight, reduction='none')
                 else:
                    per_sample_loss = F.binary_cross_entropy_with_logits(logits, labels.float(), pos_weight=self.pos_weight, reduction='none')
            else:
                per_sample_loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
            
            if use_ohem:
                loss = self._apply_ohem(per_sample_loss, labels)
            else:
                loss = per_sample_loss.mean()
        
        # MCC loss (auxiliary; typically does not use OHEM).
        if self.loss_config.get('use_mcc_loss', False):
            mcc_loss = self._soft_mcc_loss(logits, labels)
            loss = loss + self.loss_config.get('mcc_loss_weight', 0.5) * mcc_loss
            
        # Contrastive loss.
        if self.loss_config.get('use_contrastive_loss', False) and features is not None:
            contrastive_loss = self.enhanced_loss.contrastive_loss(features, labels)
            loss = loss + self.loss_config.get('contrastive_loss_weight', 0.1) * contrastive_loss
            
        return loss

    def _apply_ohem(self, per_sample_loss, labels):
        """Apply online hard example mining (OHEM)."""
        # Keep the top ratio of samples by loss.
        ratio = self.loss_config.get('hard_negative_mining_ratio', 0.5)  # Default: keep 50%
        num_samples = per_sample_loss.size(0)
        num_keep = int(num_samples * ratio)
        
        if num_keep < 1:
            return per_sample_loss.mean()
            
        # Keep samples with the highest loss.
        top_k_loss, _ = torch.topk(per_sample_loss, num_keep)
        return top_k_loss.mean()
    
    def _focal_loss(self, inputs, targets):
        """
        Focal Loss implementation.
        Formula: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
        """
        alpha = self.loss_config.get('focal_alpha', 0.25)
        gamma = self.loss_config.get('focal_gamma', 2.0)
        
        # Calculate BCE with logits, no reduction to keep shape [batch_size, *]
        # We do NOT use pos_weight here because alpha handles class balancing in Focal Loss
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # Calculate pt
        # pt = exp(-bce_loss) is correct because bce_loss = -log(pt)
        pt = torch.exp(-bce_loss)
        
        # Calculate alpha_t
        # alpha for class 1, 1-alpha for class 0
        alpha_t = torch.where(targets == 1, alpha, 1 - alpha)
        
        # Calculate Focal Loss
        focal_loss = alpha_t * (1 - pt) ** gamma * bce_loss
        
        return focal_loss.mean()

    def _soft_mcc_loss(self, inputs, targets):
        """
        Soft Matthews Correlation Coefficient Loss
        Approximates MCC as a differentiable loss function.
        Loss = 1 - MCC
        """
        probs = torch.sigmoid(inputs)
        targets = targets.float()
        
        tp = torch.sum(probs * targets)
        tn = torch.sum((1 - probs) * (1 - targets))
        fp = torch.sum(probs * (1 - targets))
        fn = torch.sum((1 - probs) * targets)
        
        numerator = tp * tn - fp * fn
        denominator = torch.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        
        # Add epsilon to denominator to avoid division by zero
        mcc = numerator / (denominator + 1e-7)
        return 1 - mcc
    
    def _label_smooth_loss(self, inputs, targets):
        """Label smoothing loss."""
        smoothing = self.loss_config['label_smoothing']
        targets_smooth = targets * (1 - smoothing) + 0.5 * smoothing
        if self.pos_weight is not None:
            return F.binary_cross_entropy_with_logits(inputs, targets_smooth, pos_weight=self.pos_weight)
        return F.binary_cross_entropy_with_logits(inputs, targets_smooth)
