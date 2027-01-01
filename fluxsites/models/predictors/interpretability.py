import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpretabilityModule(nn.Module):
    """Interpretability module for analyzing why the model makes a prediction."""
    
    def __init__(self, input_dim, hidden_dim=128):
        """
        Initialize the interpretability module.

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden dimension.
        """
        super().__init__()
        
        self.importance_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x, return_importance=False):
        """
        Forward pass.

        Args:
            x: Input features [batch_size, seq_len, input_dim].
            return_importance (bool): Whether to return importance scores.

        Returns:
            torch.Tensor or tuple: Context vector, optionally with attention weights.
        """
        # Importance score per position
        importance = self.importance_network(x).squeeze(-1)  # [batch_size, seq_len]
        
        # Attention weights over residue positions
        attention_weights = F.softmax(importance, dim=1).unsqueeze(2)  # [batch_size, seq_len, 1]
        
        # Weighted sum to obtain context vector
        context = torch.sum(x * attention_weights, dim=1)  # [batch_size, input_dim]
        
        if return_importance:
            return context, attention_weights.squeeze(2)
        else:
            return context

