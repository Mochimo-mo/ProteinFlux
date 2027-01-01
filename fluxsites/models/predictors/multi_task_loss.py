import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MultiTaskLoss(nn.Module):
    """Multi-task loss supporting dynamic weight updates and focal loss."""

    def __init__(self, alpha: float = 0.7, class_weights=None, alpha_bounds: Optional[Tuple[float, float]] = None, use_focal_loss: bool = True):
        super().__init__()
        if class_weights is None:
            class_weights = torch.tensor([1.0, 3.0], dtype=torch.float32)
        else:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        self.register_buffer('class_weights', class_weights)
        self.alpha = float(alpha)
        self.alpha_min = float(alpha_bounds[0]) if alpha_bounds else float(alpha)
        self.alpha_max = float(alpha_bounds[1]) if alpha_bounds else float(alpha)

        self.use_focal_loss = use_focal_loss
        if self.use_focal_loss:
            # Focal Loss parameters can be tuned or passed via config if needed
            # Imported lazily to avoid the pre-existing circular import between
            # utils/__init__ -> utils.model_utils -> models.acetylation_predictor
            # and this module's dependency on utils.enhanced_loss.
            from utils.enhanced_loss import FocalLoss
            self.classification_loss = FocalLoss(alpha=0.25, gamma=2.0, reduction='mean')
        else:
            self.classification_loss = nn.CrossEntropyLoss(weight=class_weights)

        self.mse_loss = nn.MSELoss(reduction='mean')

    def set_alpha(self, new_alpha: float):
        self.alpha = float(new_alpha)

    def configure_alpha_schedule(self, min_alpha: float, max_alpha: float):
        self.alpha_min = float(min_alpha)
        self.alpha_max = float(max(self.alpha_min, max_alpha))

    def update_alpha_by_progress(self, progress: float):
        progress_tensor = torch.clamp(torch.tensor(progress, dtype=torch.float32), 0.0, 1.0)
        progress = float(progress_tensor.item())
        self.alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * progress

    def set_class_weights(self, class_weights):
        if not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=self.class_weights.dtype, device=self.class_weights.device)
        class_weights = class_weights.to(self.class_weights.device).to(self.class_weights.dtype)
        self.class_weights.copy_(class_weights)
        
        # Update CrossEntropyLoss weights if not using Focal Loss
        if not self.use_focal_loss:
             self.classification_loss.weight = self.class_weights

    def forward(self,
                predictions: Tuple[torch.Tensor, torch.Tensor],
                targets: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        class_pred, strength_pred = predictions
        class_target, strength_target = targets

        if self.use_focal_loss:
            # Focal Loss handles class imbalance internally via alpha parameter or we can pass weights if modified
            class_loss = self.classification_loss(class_pred, class_target.long())
        else:
            class_weights = self.class_weights.to(class_pred.device)
            class_loss = F.cross_entropy(class_pred, class_target.long(), weight=class_weights)

        mask = (class_target == 1).float()
        if mask.sum().item() > 0:
            strength_pred = strength_pred.squeeze(-1)
            reg_loss = self.mse_loss(strength_pred * mask, strength_target * mask)
        else:
            reg_loss = torch.zeros(1, device=class_pred.device, dtype=class_pred.dtype).squeeze()

        total_loss = self.alpha * class_loss + (1 - self.alpha) * reg_loss
        return total_loss, class_loss, reg_loss
