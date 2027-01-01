"""
Adaptive class-weight scheduler.

Extracted verbatim from ``utils.training_utils_enhanced``.
"""

import torch


class AdaptiveWeightScheduler:
    """Adaptive class-weight scheduler."""
    def __init__(self, initial_weights, adaptation_rate=0.01):
        self.weights = initial_weights if isinstance(initial_weights, torch.Tensor) else torch.tensor(initial_weights)
        self.adaptation_rate = adaptation_rate
        self.performance_history = []
    
    def update_weights(self, class_accuracies):
        """Adjust weights dynamically based on per-class accuracy."""
        # Ensure weights are on the same device as before or CPU
        device = self.weights.device
        
        for i, acc in enumerate(class_accuracies):
            if i >= len(self.weights):
                break
                
            if acc < 0.8:  # Increase weight for underperforming classes.
                self.weights[i] *= (1 + self.adaptation_rate)
            elif acc > 0.95:  # Decrease weight for overperforming classes.
                self.weights[i] *= (1 - self.adaptation_rate)
        
        # Normalize weights.
        self.weights = self.weights / self.weights.sum() * len(self.weights)
        self.weights = self.weights.to(device)
        return self.weights
