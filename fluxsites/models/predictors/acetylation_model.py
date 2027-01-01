import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple
import logging

try:
    from utils.adaptive_dropout import create_adaptive_dropout_layer
except ImportError:
    create_adaptive_dropout_layer = None
from models.dual_branch_modules import (
    SequenceContextEncoder,
    StructureContextEncoder,
    GatedFusionModule
)

logger = logging.getLogger("acetylation_predictor")


class AcetylationPredictionModel(nn.Module):
    """Full acetylation prediction model (legacy implementation)."""
    
    def __init__(self,
                 seq_feature_dim=1280,
                 struct_feature_dim=512,
                 hidden_dim=512,
                 context_window=15,
                 dropout=0.1,
                 config: Optional[Dict[str, Any]] = None):
        super().__init__()
        
        self.config = config or {}
        self.use_adaptive_dropout = bool(
            self.config.get("adaptive_dropout", False) and create_adaptive_dropout_layer is not None
        )

        self.seq_encoder = SequenceContextEncoder(
            input_dim=seq_feature_dim,
            hidden_dim=hidden_dim,
            context_window=context_window
        )

        self.struct_encoder = StructureContextEncoder(
            input_dim=struct_feature_dim,
            hidden_dim=hidden_dim // 2,
            context_window=context_window,
            adaptive_config=self.config if self.use_adaptive_dropout else None,
            use_adaptive_dropout=self.use_adaptive_dropout
        )

        seq_out_dim = self.seq_encoder.output_dim
        struct_out_dim = self.struct_encoder.output_dim

        self.fusion_module = GatedFusionModule(
            seq_dim=seq_out_dim,
            struct_dim=struct_out_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim // 2,
            dropout=self.config.get("fusion_dropout", 0.2),
            adaptive_config=self.config if self.use_adaptive_dropout else None,
            use_adaptive_dropout=self.use_adaptive_dropout
        )
        
        if self.use_adaptive_dropout and create_adaptive_dropout_layer is not None:
            classifier_dropout = create_adaptive_dropout_layer(self.config, 'output')
        else:
            classifier_dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, 128),
            nn.ReLU(),
            classifier_dropout,
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )
        self._warned_missing_structures = False
        
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self,
                sequences: torch.Tensor,
                structures: torch.Tensor,
                site_positions: torch.Tensor,
                distance_matrices: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        
        seq_site_feat, seq_context_feat, seq_padding_mask = self.seq_encoder(sequences, site_positions, mask=mask)

        if structures is None:
            if not self._warned_missing_structures:
                logger.warning("AcetylationPredictionModel:,Use Skip Info.")
                self._warned_missing_structures = True
            batch_size, seq_len, _ = sequences.shape
            structures = sequences.new_zeros(batch_size, seq_len, self.struct_encoder.input_dim)
            distance_matrices = None
        elif distance_matrices is None:
            with torch.no_grad():
                distance_matrices = torch.cdist(structures.detach(), structures.detach(), p=2)

        struct_site_feat, struct_context_feat, struct_padding_mask = self.struct_encoder(
            structures,
            site_positions,
            distance_matrices
        )

        fused_features = self.fusion_module(
            seq_site_feat, 
            struct_site_feat,
            seq_context=seq_context_feat,
            struct_context=struct_context_feat,
            seq_padding_mask=seq_padding_mask,
            struct_padding_mask=struct_padding_mask
        )

        acetylation_logits = self.classifier(fused_features)
        strength_logits = self.regression_head(fused_features)

        return acetylation_logits, strength_logits
