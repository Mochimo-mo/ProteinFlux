import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

from models.dual_branch_modules import (
    SequenceTower,
    StructureTower,
    CrossModalFusionLayer,
    AdaptiveGating,
    ProjectionHead,
    masked_mean
)
from models.enhanced_components import (
    EnhancedAttentionModule,
    MultiScaleFusionNetwork,
    DynamicFeatureSelector
)

logger = logging.getLogger("acetylation_predictor")


class DualBranchFusionPredictor(nn.Module):
    """Dual-branch PTM predictor with adaptive fusion between sequence and structure features."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or {}
        self.device = torch.device("cpu")

        # Core hyper-parameters
        self.seq_input_dim = int(self.config.get("seq_feature_dim", self.config.get("seq_dim", 1280)))
        self.local_input_dim = self.seq_input_dim  # Default to seq_input_dim
        self.global_input_dim = self.seq_input_dim # Default to seq_input_dim
        self.struct_input_dim = int(self.config.get("struct_feature_dim", self.config.get("struct_dim", 512)))
        self.branch_hidden_dim = int(self.config.get("branch_hidden_dim", 256))
        self.fusion_hidden_dim = int(self.config.get("fusion_hidden_dim", 384))
        self.dropout = float(self.config.get("dropout", 0.1))
        self.modality_dropout = float(self.config.get("modality_dropout", 0.1))  # Modality dropout probability
        self.use_structure = bool(self.config.get("use_structure", True))
        self.branch_warmup_use_branch_logits = bool(self.config.get("branch_warmup_use_branch_logits", False))
        self.branch_warmup_freeze_fusion = bool(self.config.get("branch_warmup_freeze_fusion", False))
        self.branch_warmup_aux_multiplier = float(self.config.get("branch_warmup_aux_multiplier", 1.0))
        self.use_legacy_fusion = bool(self.config.get("use_legacy_fusion", False))

        # [NEW] Explicit Feature Embeddings for Dual Branch
        self.use_explicit_features = bool(self.config.get("use_explicit_features", True))
        self.residue_embedding_dim = int(self.config.get("aa_embedding_dim", 64))
        self.position_embedding_dim = int(self.config.get("position_embedding_dim", 32))
        
        if self.use_explicit_features:
            # 25 for standard AA + special tokens
            self.residue_embedding = nn.Embedding(25, self.residue_embedding_dim)
            # 512 for relative position (0..window_size or similar)
            self.position_embedding = nn.Embedding(512, self.position_embedding_dim)
            self._residue_embedding_repaired = False
            self._position_embedding_repaired = False
            
            # Increase input dimension for sequence tower
            self.seq_input_dim += (self.residue_embedding_dim + self.position_embedding_dim)
            
            # Also increase structure input dimension for position embedding if structure is used
            if self.use_structure:
                # [Modified] Add residue embedding (64) + position embedding (32) + micro-env (6) to structure branch
                self.struct_input_dim += (self.residue_embedding_dim + self.position_embedding_dim + 6)
                
            logger.info(f"DualBranchFusionPredictor: Enabled explicit features. Seq dim increased to {self.seq_input_dim}, Struct dim increased to {self.struct_input_dim}")

        seq_layers = int(self.config.get("seq_transformer_layers", 2))
        struct_layers = int(self.config.get("struct_transformer_layers", 2))
        seq_heads = int(self.config.get("seq_attention_heads", 4))
        struct_heads = int(self.config.get("struct_attention_heads", 4))
        cross_heads = int(self.config.get("cross_attention_heads", 4))
        cross_bidirectional = bool(self.config.get("cross_attention_bidirectional", True))
        use_attention_pooling = bool(self.config.get("use_attention_pooling", True))
        window_radius = int(self.config.get("center_window_radius", 3))

        # [Enhanced Components - Attention]
        self.use_enhanced_attention = bool(self.config.get("use_enhanced_attention", False))
        seq_tower_input_dim = self.seq_input_dim
        struct_tower_input_dim = self.struct_input_dim
        
        if self.use_enhanced_attention:
            self.enhanced_dim = int(self.config.get("enhanced_dim", 256))
            logger.info(f"DualBranchFusionPredictor: Enabling Enhanced Attention Module (dim={self.enhanced_dim})")
            
            self.seq_enhanced_proj = nn.Linear(self.seq_input_dim, self.enhanced_dim)
            self.seq_enhanced_norm = nn.LayerNorm(self.enhanced_dim)
            
            self.enhanced_seq_attention = EnhancedAttentionModule(
                input_dim=self.enhanced_dim,
                num_heads=int(self.config.get("enhanced_attention_heads", 4)),
                num_layers=int(self.config.get("enhanced_attention_layers", 2)),
                dropout=self.dropout
            )
            seq_tower_input_dim = self.enhanced_dim
            
            if self.use_structure:
                self.struct_enhanced_proj = nn.Linear(self.struct_input_dim, self.enhanced_dim)
                self.struct_enhanced_norm = nn.LayerNorm(self.enhanced_dim)
                
                self.enhanced_struct_attention = EnhancedAttentionModule(
                    input_dim=self.enhanced_dim,
                    num_heads=int(self.config.get("enhanced_attention_heads", 4)),
                    num_layers=int(self.config.get("enhanced_attention_layers", 2)),
                    dropout=self.dropout
                )
                struct_tower_input_dim = self.enhanced_dim

        self.sequence_tower = SequenceTower(
            input_dim=seq_tower_input_dim,
            hidden_dim=self.branch_hidden_dim,
            num_layers=seq_layers,
            num_heads=seq_heads,
            dropout=self.dropout,
            use_attention_pooling=use_attention_pooling,
            window_radius=window_radius,
        )

        self.structure_tower = None
        if self.use_structure:
            self.structure_tower = StructureTower(
                input_dim=struct_tower_input_dim,
                hidden_dim=self.branch_hidden_dim,
                dropout=self.dropout,
                num_layers=struct_layers,
                num_heads=struct_heads,
                use_attention_pooling=use_attention_pooling,
                window_radius=window_radius,
            )

        self.cross_modal = None
        if self.structure_tower is not None:
            self.cross_modal = CrossModalFusionLayer(
                hidden_dim=self.branch_hidden_dim,
                num_heads=cross_heads,
                dropout=self.dropout,
                bidirectional=cross_bidirectional,
            )

        self.gating = AdaptiveGating(self.branch_hidden_dim)

        # Projections for auxiliary features
        self.local_projection = nn.Sequential(
            nn.Linear(self.local_input_dim, self.branch_hidden_dim),
            nn.LayerNorm(self.branch_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.global_projection = nn.Sequential(
            nn.Linear(self.global_input_dim, self.branch_hidden_dim),
            nn.LayerNorm(self.branch_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )

        if self.use_legacy_fusion:
            self.bilinear_interaction = nn.Bilinear(
                self.branch_hidden_dim,
                self.branch_hidden_dim,
                self.branch_hidden_dim,
            )
            fusion_input_dim = self.branch_hidden_dim * 7
        else:
            self.bilinear_interaction = nn.Bilinear(
                self.branch_hidden_dim,
                self.branch_hidden_dim,
                self.branch_hidden_dim,
            )
            # Enhanced: Added back abs_diff and interaction, plus micro_env
            fusion_input_dim = self.branch_hidden_dim * 7 + 6 # fused + seq + struct + diff + interaction + local + global + micro_env
            
        # [NEW] Residual-style fusion network to better preserve branch features and improve gradient flow
        self.fusion_proj = nn.Linear(fusion_input_dim, self.fusion_hidden_dim)
        self.fusion_residual_block = nn.Sequential(
            nn.Linear(self.fusion_hidden_dim, self.fusion_hidden_dim),
            nn.LayerNorm(self.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.fusion_hidden_dim, self.fusion_hidden_dim),
            nn.LayerNorm(self.fusion_hidden_dim),
        )
        self.fusion_bottleneck = nn.Sequential(
            nn.Linear(self.fusion_hidden_dim, self.fusion_hidden_dim // 2),
            nn.LayerNorm(self.fusion_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(self.dropout / 2.0),
        )
        self.classifier = nn.Linear(self.fusion_hidden_dim // 2, 1)

        # Auxiliary objectives
        self.alignment_weight = float(self.config.get("alignment_weight", 0.0))
        self.contrastive_weight = float(self.config.get("contrastive_weight", 0.0))
        self.similarity_weight = float(self.config.get("structure_similarity_weight", 0.0))
        self.aux_cls_weight = float(self.config.get("aux_cls_weight", 0.0))  # New: Auxiliary classification weight
        self.temperature = float(self.config.get("contrastive_temperature", 0.07))

        enable_branch_cls_default = self.aux_cls_weight > 0 or self.branch_warmup_use_branch_logits
        self.enable_branch_classifiers = bool(self.config.get("enable_branch_classifiers", enable_branch_cls_default))

        if self.enable_branch_classifiers:
            self.seq_classifier = nn.Linear(self.branch_hidden_dim, 1)
            if self.use_structure:
                self.struct_classifier = nn.Linear(self.branch_hidden_dim, 1)
            else:
                self.struct_classifier = None
        else:
            self.seq_classifier = None
            self.struct_classifier = None

        if self.contrastive_weight > 0:
            projection_dim = int(self.config.get("contrastive_projection_dim", 128))
            self.projection_head = ProjectionHead(
                input_dim=self.branch_hidden_dim,
                projection_dim=projection_dim,
                dropout=self.dropout,
            )
        else:
            self.projection_head = None

        # Learning rate scaling for stage-wise optimization
        self.seq_lr_scale = float(self.config.get("lr_scale_seq", 0.3))
        self.struct_lr_scale = float(self.config.get("lr_scale_struct", 1.0))
        self.fusion_lr_scale = float(self.config.get("lr_scale_fusion", 1.0))
        self.training_stage = "joint"
        self.branch_warmup_active = False
        self._structure_all_mask_warning_emitted = False

        self._init_center_regularization_dual()

        # [Enhanced Components Initialization]
        self.use_multiscale_fusion = bool(self.config.get("use_multiscale_fusion", False))
        self.use_dynamic_feature_selection = bool(self.config.get("use_dynamic_feature_selection", False))

        if self.use_multiscale_fusion:
            logger.info("DualBranchFusionPredictor: Enabling Multi-Scale Fusion Network")
            # MultiScaleFusionNetwork expects sequence inputs, so we use branch_hidden_dim (output of towers)
            self.multiscale_fusion_net = MultiScaleFusionNetwork(
                seq_dim=self.branch_hidden_dim,
                struct_dim=self.branch_hidden_dim,
                hidden_dims=[512, 256, 128], # Configurable?
                dropout=self.dropout
            )
            # Update fusion dimension because MultiScaleFusionNetwork returns hidden_dims[0] (512)
            # We will use this INSTEAD OF or IN ADDITION TO the standard gated fusion?
            # Let's add it to the fusion inputs.
            # fusion_input_dim calculation needs to be updated in forward or here.
            # But self.fusion_proj is already initialized above. We might need to adjust it.
            # To avoid breaking existing weights if not used, we'll handle dimension mismatch dynamically or re-init if needed.
            # Actually, better to re-init fusion_proj here if we change the input size.
            
            ms_out_dim = 512 # hidden_dims[0]
            # We will replace 'fused_global' (branch_hidden_dim) with ms_out_dim or append it?
            # Let's append it.
            # New fusion_input_dim = old_fusion_input_dim + ms_out_dim
            # But wait, fusion_proj is already created. 
            # I should re-create fusion_proj if this is enabled.
            
            # Recalculate fusion_input_dim
            # Standard: fused(256) + seq(256) + struct(256) + diff(256) + inter(256) + local(256) + global(256) + micro(6) = 1798
            # With MS Fusion: + 512 = 2310
            
            current_dim = self.fusion_proj.in_features
            new_dim = current_dim + ms_out_dim
            
            self.fusion_proj = nn.Linear(new_dim, self.fusion_hidden_dim)
            logger.info(f"DualBranchFusionPredictor: Re-initialized fusion_proj with dim {new_dim}")

        if self.use_dynamic_feature_selection:
            logger.info("DualBranchFusionPredictor: Enabling Dynamic Feature Selection")
            # We will select from: Seq, Struct, Local, Global, (optional MS Fusion)
            # Let's define the feature dims
            feature_dims = {
                'seq': self.branch_hidden_dim,
                'struct': self.branch_hidden_dim,
                'local': self.branch_hidden_dim,
                'global': self.branch_hidden_dim,
            }
            if self.use_multiscale_fusion:
                feature_dims['multiscale'] = 512 # ms_out_dim
            else:
                feature_dims['gated'] = self.branch_hidden_dim # standard gated fusion
                
            self.feature_selector = DynamicFeatureSelector(
                feature_dims=feature_dims,
                hidden_dim=256
            )
            
            # If using selector, the fusion_proj input dim becomes sum(feature_dims.values()) + others?
            # Or we replace the concatenation logic.
            # The selector returns fused features (concatenated weighted).
            # Then we pass this to fusion_proj.
            # So fusion_input_dim = sum(feature_dims.values()) + others (like diff, interaction, micro_env)
            
            # Let's assume we keep diff, interaction, micro_env outside of selection (or include them?)
            # Report says: "Dynamic Feature Selector" for "sequence, structure, local, global".
            # So we select these, and then concat with interaction terms.
            
            selector_out_dim = sum(feature_dims.values())
            # Interaction terms: diff(256) + inter(256) + micro(6) = 518
            # Total = selector_out_dim + 518
            
            new_dim_selector = selector_out_dim + self.branch_hidden_dim * 2 + 6
            if self.use_legacy_fusion:
                 # Legacy didn't have micro_env? 
                 pass
                 
            self.fusion_proj = nn.Linear(new_dim_selector, self.fusion_hidden_dim)
            logger.info(f"DualBranchFusionPredictor: Re-initialized fusion_proj for Feature Selector with dim {new_dim_selector}")

    def _init_center_regularization_dual(self) -> None:
        self.center_mask_prob = float(self.config.get("center_mask_prob", 0.0))
        self.center_mask_noise_std = float(self.config.get("center_mask_noise_std", 0.0))
        self.center_mask_token_seq = None
        self.center_mask_token_struct = None
        if self.center_mask_prob > 0.0:
            self.center_mask_token_seq = nn.Parameter(torch.zeros(self.seq_input_dim))
            nn.init.normal_(self.center_mask_token_seq, mean=0.0, std=0.02)
            if self.use_structure:
                self.center_mask_token_struct = nn.Parameter(torch.zeros(self.struct_input_dim))
                nn.init.normal_(self.center_mask_token_struct, mean=0.0, std=0.02)

        self.center_curriculum_cfg = self.config.get("center_curriculum", {}) or {}
        self.center_curriculum_enabled = bool(self.center_curriculum_cfg)
        default_alpha = float(
            self.center_curriculum_cfg.get(
                "initial_alpha",
                0.0 if self.center_curriculum_enabled else 1.0,
            )
        )
        self.center_curriculum_eval_alpha = float(self.center_curriculum_cfg.get("eval_alpha", 1.0))
        self._active_center_alpha = default_alpha if self.center_curriculum_enabled else 1.0

    def update_center_curriculum(self, epoch: float) -> None:
        if not self.center_curriculum_enabled:
            return
        self._active_center_alpha = self._compute_center_alpha_dual(float(epoch))

    def set_center_alpha(self, alpha: float) -> None:
        self._active_center_alpha = float(alpha)

    def _resolve_center_alpha(self, epoch_override=None, alpha_override=None) -> float:
        if alpha_override is not None:
            self.set_center_alpha(alpha_override)
        elif epoch_override is not None:
            self.update_center_curriculum(epoch_override)
        elif not self.training and self.center_curriculum_enabled:
            self._active_center_alpha = self.center_curriculum_eval_alpha
        return float(self._active_center_alpha)

    def _compute_center_alpha_dual(self, epoch_value: float) -> float:
        cfg = self.center_curriculum_cfg
        start_alpha = float(cfg.get("start_alpha", cfg.get("initial_alpha", 0.0)))
        target_alpha = float(cfg.get("target_alpha", cfg.get("alpha_target", 1.0)))
        warmup = max(0, int(cfg.get("warmup_epochs", 0)))
        ramp = max(1, int(cfg.get("ramp_epochs", 1)))
        if epoch_value < warmup:
            return start_alpha
        progress = min(1.0, (epoch_value - warmup) / float(ramp))
        return start_alpha + (target_alpha - start_alpha) * progress

    def _apply_center_mask_if_needed_dual(
        self,
        seq_tensor: torch.Tensor,
        local_tensor: Optional[torch.Tensor],
        struct_tensor: Optional[torch.Tensor],
    ):
        # [NaN Debug] Check inputs
        if torch.isnan(seq_tensor).any():
            logger.warning("NaN detected in seq_tensor BEFORE center mask application. Applying nan_to_num.")
            seq_tensor = torch.nan_to_num(seq_tensor)

        if (
            not self.training
            or self.center_mask_prob <= 0.0
            or seq_tensor is None
            or not isinstance(seq_tensor, torch.Tensor)
            or seq_tensor.dim() < 3
        ):
            return seq_tensor, local_tensor, struct_tensor

        # Ensure mask probability is valid
        prob = max(0.0, min(1.0, self.center_mask_prob))
        
        mask_flags = torch.rand(seq_tensor.size(0), device=seq_tensor.device) < prob
        if not mask_flags.any():
            return seq_tensor, local_tensor, struct_tensor

        seq_tensor = self._mask_center_tensor_dual(seq_tensor, mask_flags, self.center_mask_token_seq)
        if isinstance(local_tensor, torch.Tensor) and local_tensor.dim() >= 3:
            local_tensor = self._mask_center_tensor_dual(local_tensor, mask_flags, self.center_mask_token_seq)
        if (
            isinstance(struct_tensor, torch.Tensor)
            and struct_tensor.dim() >= 3
            and self.center_mask_token_struct is not None
        ):
            struct_tensor = self._mask_center_tensor_dual(struct_tensor, mask_flags, self.center_mask_token_struct)

        # [NaN Debug] Check outputs
        if torch.isnan(seq_tensor).any():
            logger.warning("NaN detected in seq_tensor AFTER center mask application.")
            
        return seq_tensor, local_tensor, struct_tensor

    @staticmethod
    def _mask_center_tensor_dual(
        tensor: torch.Tensor,
        mask_flags: torch.Tensor,
        mask_token: Optional[torch.nn.Parameter],
    ) -> torch.Tensor:
        if mask_token is None:
            return tensor
        center_idx = tensor.size(1) // 2
        masked = tensor.clone()
        token = mask_token.to(dtype=masked.dtype, device=masked.device)
        masked[mask_flags, center_idx, :] = token
        return masked

    def _extract_masks(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor.abs().sum(dim=-1) == 0)

    def forward(self, batch, return_importance=False):
        sequence_block = batch.get('sequence', {})
        if isinstance(sequence_block, dict):
            seq_window = sequence_block.get('window_features')
        else:
            seq_window = sequence_block
            sequence_block = {}

        if seq_window is None:
            seq_window = batch.get('sequence_window')
        if seq_window is None:
            seq_window = batch.get('sequence_features')

        # [Fix] Extract micro-environment features early
        micro_env = batch.get('micro_env_features')
        if micro_env is None:
            # Fallback if missing (should not happen with correct data processor)
            if seq_window is not None:
                 micro_env = torch.zeros(seq_window.size(0), 6, device=seq_window.device)
            else:
                 # Should fail later, but provide a safe fallback here
                 micro_env = None

        if seq_window is None:
            raise ValueError("Batch sequence['window_features'] ")

        if isinstance(seq_window, torch.Tensor):
            self.device = seq_window.device
        else:
            try:
                self.device = next(self.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

        labels = batch.get('label', None)

        center_epoch = batch.get('center_curriculum_epoch')
        center_alpha_override = batch.get('center_alpha')
        active_center_alpha = self._resolve_center_alpha(center_epoch, center_alpha_override)

        struct_tensor = batch.get('structure')
        if struct_tensor is None:
            struct_tensor = batch.get('structure_features')
        if not self.use_structure:
            struct_tensor = None

        # [Optimization] Extract distance matrix for structure branch
        distance_matrices = batch.get('distance_matrix')
        if distance_matrices is None:
             sequence_block = batch.get('sequence', {})
             if isinstance(sequence_block, dict):
                 distance_matrices = sequence_block.get('distance_matrix')
        
        # Ensure distance matrix is on correct device if present
        if distance_matrices is not None and isinstance(distance_matrices, torch.Tensor):
            distance_matrices = distance_matrices.to(self.device)

        # [Fix] Calculate masks BEFORE injecting explicit features (which make padding non-zero)
        seq_mask = self._extract_masks(seq_window)
        struct_mask = None
        if struct_tensor is not None:
            struct_mask = self._extract_masks(struct_tensor)

        # [NEW] Inject Explicit Features (Residue + Position)
        if self.use_explicit_features:
            # 1. Residue Embeddings
            residue_types = sequence_block.get('residue_types')
            if residue_types is None:
                residue_types = batch.get('residue_types')
            if residue_types is not None:
                if residue_types.device != seq_window.device:
                    residue_types = residue_types.to(seq_window.device)
                if residue_types.dtype not in (torch.int32, torch.int64):
                    residue_types = torch.nan_to_num(residue_types.float(), nan=0.0, posinf=0.0, neginf=0.0).long()
                # Ensure valid range [0, 24]
                residue_types = residue_types.clamp(0, 24)

                if not torch.isfinite(self.residue_embedding.weight).all():
                    if not self._residue_embedding_repaired:
                        logger.warning("Non-finite values detected in residue_embedding weights. Repairing with nan_to_num.")
                        self._residue_embedding_repaired = True
                    with torch.no_grad():
                        self.residue_embedding.weight.data = torch.nan_to_num(
                            self.residue_embedding.weight.data,
                            nan=0.0,
                            posinf=1.0,
                            neginf=-1.0,
                        )
                res_emb = self.residue_embedding(residue_types)
                # Check for NaNs in residue embedding
                if torch.isnan(res_emb).any():
                    logger.warning("NaN detected in res_emb. Applying nan_to_num.")
                    res_emb = torch.nan_to_num(res_emb)
            else:
                # Fallback: zeros
                res_emb = torch.zeros(
                    seq_window.size(0), seq_window.size(1), self.residue_embedding_dim,
                    device=seq_window.device, dtype=seq_window.dtype
                )
            
            # 2. Position Embeddings
            # Use simple 0..L-1 position encoding
            pos_ids = torch.arange(seq_window.size(1), device=seq_window.device).expand(seq_window.size(0), -1)
            # Clamp to embedding size limit
            pos_ids = pos_ids.clamp(0, 511)

            if not torch.isfinite(self.position_embedding.weight).all():
                if not self._position_embedding_repaired:
                    logger.warning("Non-finite values detected in position_embedding weights. Repairing with nan_to_num.")
                    self._position_embedding_repaired = True
                with torch.no_grad():
                    self.position_embedding.weight.data = torch.nan_to_num(
                        self.position_embedding.weight.data,
                        nan=0.0,
                        posinf=1.0,
                        neginf=-1.0,
                    )
            pos_emb = self.position_embedding(pos_ids)
            # Check for NaNs in position embedding
            if torch.isnan(pos_emb).any():
                logger.warning("NaN detected in pos_emb. Applying nan_to_num.")
                pos_emb = torch.nan_to_num(pos_emb)
            
            # 3. Concatenate
            # Check seq_window before concat
            if torch.isnan(seq_window).any():
                 logger.warning("NaN detected in seq_window BEFORE concat. Applying nan_to_num.")
                 seq_window = torch.nan_to_num(seq_window)
                 
            seq_window = torch.cat([seq_window, res_emb, pos_emb], dim=-1)

            # 4. Inject Position Embedding into Structure (Moved here to fix dimension check)
            if struct_tensor is not None:
                # Check struct_tensor before concat
                if torch.isnan(struct_tensor).any():
                     logger.warning("NaN detected in struct_tensor BEFORE concat. Applying nan_to_num.")
                     struct_tensor = torch.nan_to_num(struct_tensor)
                
                # [Modified] Add residue embedding (64) + position embedding (32) + micro-env (3) to structure branch
                # micro_env: [B, 3] -> expand to [B, L, 3]
                if micro_env is not None:
                    micro_env_expanded = micro_env.unsqueeze(1).expand(-1, struct_tensor.size(1), -1)
                    struct_tensor = torch.cat([struct_tensor, res_emb, pos_emb, micro_env_expanded], dim=-1)
                else:
                    # Fallback if micro_env is somehow missing
                    dummy_micro_env = torch.zeros(struct_tensor.size(0), struct_tensor.size(1), 6, device=struct_tensor.device, dtype=struct_tensor.dtype)
                    struct_tensor = torch.cat([struct_tensor, res_emb, pos_emb, dummy_micro_env], dim=-1)
                
                # [FIX] Zero out padding regions again because embeddings made them non-zero
                # struct_mask is True for padding (zeros). We want to keep valid data (False).
                if struct_mask is not None:
                    # struct_mask: [B, L] -> True for padding
                    # We want 1.0 for valid, 0.0 for padding
                    valid_mask = (~struct_mask).unsqueeze(-1).to(dtype=struct_tensor.dtype)
                    struct_tensor = struct_tensor * valid_mask

        # Dynamic dimension check
        struct_tensor_check = struct_tensor
        struct_dim = struct_tensor_check.shape[-1] if struct_tensor_check is not None else None
        
        local_features = sequence_block.get('local_features')
        if local_features is None:
            local_features = batch.get('local_features')
        local_dim = local_features.shape[-1] if local_features is not None else None
        
        global_features = sequence_block.get('global_features')
        if global_features is None:
            global_features = batch.get('global_features')
        global_dim = global_features.shape[-1] if global_features is not None else None
        
        self._check_and_fix_projection(seq_window.shape[-1], struct_dim, local_dim, global_dim)

        seq_window, local_features, struct_tensor = self._apply_center_mask_if_needed_dual(
            seq_window,
            local_features,
            struct_tensor,
        )

        # [Enhanced Components] Apply Enhanced Attention if enabled
        if getattr(self, 'use_enhanced_attention', False):
            # Project inputs first
            seq_window = self.seq_enhanced_norm(self.seq_enhanced_proj(seq_window))
            seq_window = self.enhanced_seq_attention(seq_window, mask=seq_mask)
            
            if struct_tensor is not None and getattr(self, 'use_structure', False):
                struct_tensor = self.struct_enhanced_norm(self.struct_enhanced_proj(struct_tensor))
                struct_tensor = self.enhanced_struct_attention(struct_tensor, mask=struct_mask)

        # seq_mask is already calculated
        seq_weights = None
        if return_importance:
            seq_context, seq_global, seq_weights = self.sequence_tower(seq_window, seq_mask, center_alpha=active_center_alpha, return_weights=True)
        else:
            seq_context, seq_global = self.sequence_tower(seq_window, seq_mask, center_alpha=active_center_alpha)

        labels_flat = None

        labels_column = None
        if isinstance(labels, torch.Tensor):
            labels_flat = labels.view(-1).to(seq_global.device)
            labels_column = labels_flat.view(-1, 1).float()

        struct_context = None
        struct_global = None
        struct_mask = None
        struct_all_masked = None
        seq_all_masked = None

        if seq_mask is not None and seq_mask.ndim == 2:
            seq_all_masked = seq_mask.all(dim=1)

        if self.structure_tower is not None and struct_tensor is not None:
            # struct_mask is already calculated
            if struct_mask is None:
                 # Fallback if something went wrong, though it shouldn't
                 struct_mask = self._extract_masks(struct_tensor)
            
            struct_all_masked = struct_mask.all(dim=1) if struct_mask.ndim == 2 else None

            if struct_all_masked is not None and struct_all_masked.any():
                if not self._structure_all_mask_warning_emitted:
                    logger.warning(
                        " %d Samples, Skip, Use, /NaN",
                        int(struct_all_masked.sum().item()),
                    )
                    self._structure_all_mask_warning_emitted = True
                # To avoid NaNs when the structure branch is fully masked, clear the mask first and then explicitly zero it.
                struct_mask = struct_mask.clone()
                struct_mask[struct_all_masked] = False

            if return_importance:
                struct_context, struct_global, struct_weights = self.structure_tower(
                    struct_tensor, 
                    struct_mask, 
                    center_alpha=active_center_alpha, 
                    return_weights=True,
                    distance_matrices=distance_matrices
                )
            else:
                struct_context, struct_global = self.structure_tower(
                    struct_tensor, 
                    struct_mask, 
                    center_alpha=active_center_alpha,
                    distance_matrices=distance_matrices
                )
            
            # Capture raw features for independent auxiliary classification
            seq_global_raw = seq_global
            struct_global_raw = struct_global

            if self.cross_modal is not None:
                # If all structure samples are masked, skip cross-modal interaction to reduce noise.
                if struct_all_masked is not None and struct_all_masked.all():
                    seq_context_fused, struct_context_fused = seq_context, struct_context
                else:
                    seq_context_fused, struct_context_fused = self.cross_modal(
                        seq_context,
                        struct_context,
                        seq_mask,
                        struct_mask,
                    )
                seq_context = seq_context_fused
                struct_context = struct_context_fused
                seq_global = masked_mean(seq_context, seq_mask)
                struct_global = masked_mean(struct_context, struct_mask)

            if struct_all_masked is not None and struct_all_masked.any():
                struct_context = struct_context.clone()
                struct_global = struct_global.clone()
                struct_global_raw = struct_global_raw.clone() # Also mask raw
                struct_context[struct_all_masked] = 0.0
                struct_global[struct_all_masked] = 0.0
                struct_global_raw[struct_all_masked] = 0.0
        else:
            seq_global_raw = seq_global
            struct_global_raw = None

        if struct_global is None:
            struct_global = seq_global.new_zeros(seq_global.shape)
            struct_global_raw = seq_global.new_zeros(seq_global.shape)

        # If the sequence branch is also fully masked, explicitly zero it to reduce noise.
        if seq_all_masked is not None and seq_all_masked.any():
            seq_context = seq_context.clone()
            seq_global = seq_global.clone()
            seq_global_raw = seq_global_raw.clone()
            seq_context[seq_all_masked] = 0.0
            seq_global[seq_all_masked] = 0.0
            seq_global_raw[seq_all_masked] = 0.0

        # Modality dropout: randomly drop one modality to improve robustness (training only)
        if self.training and self.modality_dropout > 0:
            # Randomly decide whether to drop a modality
            if torch.rand(1).item() < self.modality_dropout:
                # Choose which modality to drop: 0=sequence, 1=structure
                # Ensure at least one modality remains. If structure is absent, do not drop sequence.
                if struct_tensor is not None and torch.rand(1).item() < 0.5:
                    # Drop sequence
                    seq_global = torch.zeros_like(seq_global)
                else:
                    # Drop structure
                    struct_global = torch.zeros_like(struct_global)

        fused_global, gate_weights = self.gating(seq_global, struct_global)

        if local_features is not None:
            # [Modified] Use average pooling over the local window instead of just center pixel
            # This captures the local motif context better than a single residue
            local_repr = self.local_projection(local_features.mean(dim=1))
        else:
            local_repr = seq_global.new_zeros(seq_global.shape)

        if global_features is not None:
            global_repr = self.global_projection(global_features)
        else:
            global_repr = seq_global.new_zeros(seq_global.shape)

        # [Enhanced Components] Multi-Scale Fusion
        ms_fused = None
        if getattr(self, 'use_multiscale_fusion', False):
             ms_fused = self.multiscale_fusion_net(
                 seq_context,
                 struct_context,
                 seq_mask=seq_mask,
                 struct_mask=struct_mask
             )

        if self.use_legacy_fusion:
            interaction = self.bilinear_interaction(seq_global, struct_global)
            abs_diff = torch.abs(seq_global - struct_global)
            
            fusion_inputs = torch.cat(
                [
                    fused_global,  # Gated combination of Seq and Struct
                    seq_global,    # Sequence features
                    struct_global, # Structure features
                    abs_diff,      # Difference
                    interaction,   # Interaction
                    local_repr,    # Local sequence context
                    global_repr,   # Global protein context
                ],
                dim=-1,
            )
        elif getattr(self, 'use_dynamic_feature_selection', False):
            # [Enhanced Components] Dynamic Feature Selection
            features_to_select = {
                 'seq': seq_global,
                 'struct': struct_global,
                 'local': local_repr,
                 'global': global_repr
            }
            if ms_fused is not None:
                 features_to_select['multiscale'] = ms_fused
            else:
                 features_to_select['gated'] = fused_global
            
            fused_selected, selection_weights = self.feature_selector(features_to_select)
            
            # Recalculate interaction terms
            struct_confidence = 1.0 - gate_weights
            interaction = self.bilinear_interaction(seq_global, struct_global) * struct_confidence
            abs_diff = torch.abs(seq_global - struct_global) * struct_confidence
            
            fusion_inputs = torch.cat(
                [
                    fused_selected,
                    abs_diff,
                    interaction,
                    micro_env
                ],
                dim=-1
            )
        else:
            # Enhanced: Added explicit interaction and difference to modern fusion path
            # [Fix] Apply gating to interaction and difference to suppress noise from missing/unreliable structure
            # gate_weights: [B, H], higher means more focus on sequence (less on structure)
            struct_confidence = 1.0 - gate_weights
            interaction = self.bilinear_interaction(seq_global, struct_global) * struct_confidence
            abs_diff = torch.abs(seq_global - struct_global) * struct_confidence
            
            fusion_list = [
                    fused_global,  # Gated combination of Seq and Struct
                    seq_global,    # Sequence features (enhanced by structure attention)
                    struct_global, # Structure features
                    abs_diff,      # Explicit difference (weighted)
                    interaction,   # Explicit bilinear interaction (weighted)
                    local_repr,    # Local sequence context
                    global_repr,   # Global protein context
                    micro_env,     # [NEW] Micro-environment geometric features
            ]
            
            if ms_fused is not None:
                fusion_list.append(ms_fused)

            fusion_inputs = torch.cat(fusion_list, dim=-1)

        # [NEW] Residual-style fusion forward pass
        x = self.fusion_proj(fusion_inputs)
        residual = x
        x = self.fusion_residual_block(x)
        x = x + residual # Residual connection
        fused_representation = self.fusion_bottleneck(x)
        
        logits = self.classifier(fused_representation).squeeze(-1)

        auxiliary_losses = {}
        auxiliary_logs = {}

        if self.alignment_weight > 0 and struct_tensor is not None:
            alignment_raw = F.mse_loss(seq_global, struct_global, reduction='none').mean(dim=-1)
            # Use average of gate_weights (which is feature-wise weight for sequence branch)
            # 1 - gate_weights is the weight for the structure branch.
            # If structure is deemed unreliable (low weight), we reduce the alignment constraint.
            struct_gate_weight = (1.0 - gate_weights).mean(dim=-1)
            alignment_loss = (alignment_raw * struct_gate_weight).mean()
            
            auxiliary_losses['alignment'] = alignment_loss * self.alignment_weight
            auxiliary_logs['alignment'] = alignment_loss.detach()

        if self.similarity_weight > 0 and struct_tensor is not None:
            # [Fix] Avoid NaN in cosine similarity when structure is fully masked (zero vector)
            if struct_all_masked is not None and struct_all_masked.any():
                valid_mask = ~struct_all_masked
                if valid_mask.sum() > 0:
                    cosine_sim = F.cosine_similarity(seq_global[valid_mask], struct_global[valid_mask], dim=-1)
                    similarity_loss = (1.0 - cosine_sim).mean()
                else:
                    similarity_loss = torch.tensor(0.0, device=seq_global.device)
            else:
                cosine_sim = F.cosine_similarity(seq_global, struct_global, dim=-1)
                similarity_loss = (1.0 - cosine_sim).mean()
                
            auxiliary_losses['structure_similarity'] = similarity_loss * self.similarity_weight
            auxiliary_logs['structure_similarity'] = similarity_loss.detach()

        if self.contrastive_weight > 0 and self.projection_head is not None and labels_flat is not None:
            if torch.unique(labels_flat).numel() > 1:
                # 1. Sequence Contrastive
                seq_projected = self.projection_head(seq_global)
                seq_con_loss = self._supervised_contrastive(seq_projected, labels_flat)
                
                # 2. Structure Contrastive
                struct_con_loss = None
                if struct_global is not None:
                    # [Fix] Exclude masked structures from contrastive learning to avoid noise
                    if struct_all_masked is not None and struct_all_masked.any():
                        valid_mask = ~struct_all_masked
                        if valid_mask.sum() > 1: # Need at least 2 samples for contrastive
                            struct_projected_valid = self.projection_head(struct_global[valid_mask])
                            struct_con_loss = self._supervised_contrastive(struct_projected_valid, labels_flat[valid_mask])
                    else:
                        struct_projected = self.projection_head(struct_global)
                        struct_con_loss = self._supervised_contrastive(struct_projected, labels_flat)
                
                # Combine losses
                total_con_loss = 0.0
                if seq_con_loss is not None:
                    total_con_loss += seq_con_loss
                if struct_con_loss is not None:
                    total_con_loss += struct_con_loss
                    # Average if both present
                    if seq_con_loss is not None:
                        total_con_loss /= 2.0
                        
                if total_con_loss is not None and (isinstance(total_con_loss, float) and total_con_loss > 0 or isinstance(total_con_loss, torch.Tensor)):
                     auxiliary_losses['contrastive'] = total_con_loss * self.contrastive_weight
                     auxiliary_logs['contrastive'] = total_con_loss.detach()

        aux_seq_logits = None
        aux_struct_logits = None

        if self.seq_classifier is not None:
            aux_seq_logits = self.seq_classifier(seq_global_raw)
            if labels_column is not None and self.aux_cls_weight > 0:
                aux_seq_loss = F.binary_cross_entropy_with_logits(
                    aux_seq_logits,
                    labels_column.to(aux_seq_logits.device),
                )
                auxiliary_losses['aux_seq'] = aux_seq_loss * self.aux_cls_weight
                auxiliary_logs['aux_seq'] = auxiliary_losses['aux_seq'].detach()

        if self.struct_classifier is not None and struct_global_raw is not None:
            aux_struct_logits = self.struct_classifier(struct_global_raw)
            if labels_column is not None and self.aux_cls_weight > 0:
                aux_struct_loss = F.binary_cross_entropy_with_logits(
                    aux_struct_logits,
                    labels_column.to(aux_struct_logits.device),
                )
                auxiliary_losses['aux_struct'] = aux_struct_loss * self.aux_cls_weight
                auxiliary_logs['aux_struct'] = auxiliary_losses['aux_struct'].detach()

        if self.branch_warmup_active and self.branch_warmup_aux_multiplier > 1.0:
            for aux_key in ('aux_seq', 'aux_struct'):
                if aux_key in auxiliary_losses:
                    auxiliary_losses[aux_key] = auxiliary_losses[aux_key] * self.branch_warmup_aux_multiplier
                    auxiliary_logs[aux_key] = auxiliary_losses[aux_key].detach()

        if self.branch_warmup_active and self.branch_warmup_use_branch_logits:
            branch_logits = []
            if aux_seq_logits is not None:
                branch_logits.append(aux_seq_logits.squeeze(-1))
            if aux_struct_logits is not None:
                branch_logits.append(aux_struct_logits.squeeze(-1))
            if branch_logits:
                logits = torch.stack(branch_logits, dim=0).mean(dim=0)

        outputs = {
            'logits': logits,
            'fusion_weights': gate_weights,
            'sequence_global': seq_global,
            'structure_global': struct_global,
            'auxiliary_losses': auxiliary_losses,
            'auxiliary_logs': auxiliary_logs,
            'aux_seq_logits': aux_seq_logits,
            'aux_struct_logits': aux_struct_logits,
            'struct_masked_count': struct_all_masked.sum().detach() if struct_all_masked is not None else torch.tensor(0.0).to(logits.device),
        }
        
        if return_importance:
            return logits, {
                'window_importance': seq_weights if seq_weights is not None else torch.zeros(logits.shape[0], seq_window.shape[1]),
                'structure_importance': struct_weights if 'struct_weights' in locals() and struct_weights is not None else None,
                'gate_weights': gate_weights
            }
            
        return outputs

    def _supervised_contrastive(self, features: torch.Tensor, labels: torch.Tensor) -> Optional[torch.Tensor]:
        labels = labels.contiguous().view(-1)
        if labels.numel() < 2:
            return None

        device = features.device
        temperature = max(self.temperature, 1e-6)

        sim_matrix = torch.div(torch.matmul(features, features.t()), temperature)
        logits_max = torch.max(sim_matrix, dim=1, keepdim=True).values.detach()
        logits = sim_matrix - logits_max

        labels = labels.unsqueeze(1)
        mask = torch.eq(labels, labels.t()).float().to(device)
        logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=device)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        positives = mask.sum(dim=1)
        valid_mask = positives > 0
        if valid_mask.sum() == 0:
            return None

        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / torch.clamp(positives, min=1.0)
        loss = -mean_log_prob_pos[valid_mask].mean()
        return loss

    def _set_requires_grad(self, module: Optional[nn.Module], requires_grad: bool) -> None:
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = requires_grad

    def _apply_branch_warmup_freeze(self) -> None:
        freeze_targets = [
            self.cross_modal,
            self.gating,
            self.fusion_network,
            self.classifier,
            self.local_projection,
            self.global_projection,
            self.projection_head,
        ]
        if self.use_legacy_fusion:
            freeze_targets.append(self.bilinear_interaction)
            
        for module in freeze_targets:
            self._set_requires_grad(module, False)

    def get_grouped_parameters(self, base_lr, weight_decay):
        param_groups = []
        
        # Sequence tower
        param_groups.append({
            'params': list(self.sequence_tower.parameters()),
            'lr': base_lr * self.seq_lr_scale,
            'weight_decay': weight_decay,
        })

        # Structure tower
        if self.structure_tower is not None:
            param_groups.append({
                'params': list(self.structure_tower.parameters()),
                'lr': base_lr * self.struct_lr_scale,
                'weight_decay': weight_decay,
            })

        fusion_modules = [
            self.cross_modal,
            self.gating,
            self.fusion_network,
            self.classifier,
            self.local_projection,
            self.global_projection,
            self.projection_head,
            self.seq_classifier,
            self.struct_classifier,
        ]
        fusion_params = []
        for module in fusion_modules:
            if module is None:
                continue
            fusion_params.extend(list(module.parameters()))

        if fusion_params:
            param_groups.append({
                'params': fusion_params,
                'lr': base_lr * self.fusion_lr_scale,
                'weight_decay': weight_decay,
            })

        return param_groups if param_groups else [{'params': self.parameters(), 'lr': base_lr, 'weight_decay': weight_decay}]

    def set_training_stage(self, stage: str):
        """
        Set the training stage and freeze/unfreeze parameters accordingly.
        Supported stages: 'structure_warmup', 'joint', 'full_finetune'
        """
        self.training_stage = stage
        self.branch_warmup_active = stage == 'structure_warmup'
        logger.info(f"Setting training stage to: {stage}")

        # Always unfreeze everything first to ensure clean state
        for param in self.parameters():
            param.requires_grad = True

        if self.branch_warmup_active and self.branch_warmup_freeze_fusion:
            logger.info("Stage 'structure_warmup': Freezing fusion/gating modules for branch warmup")
            self._apply_branch_warmup_freeze()

        if stage == 'structure_warmup':
            # Branch warmup lets towers specialize before joint fusion updates.
            return

        elif stage == 'joint':
            # In joint stage, check config for freezing
            freeze_struct = self.config.get('joint_freeze_structure', False)
            freeze_seq = self.config.get('joint_freeze_sequence', False)
            
            if freeze_struct and self.structure_tower is not None:
                logger.info("Stage 'joint': Freezing structure tower")
                for param in self.structure_tower.parameters():
                    param.requires_grad = False
            
            if freeze_seq:
                logger.info("Stage 'joint': Freezing sequence tower")
                for param in self.sequence_tower.parameters():
                    param.requires_grad = False
                    
        elif stage == 'full_finetune':
            # Unfreeze everything (already done)
            logger.info("Stage 'full_finetune': Unfreezing all parameters")
    
    def _check_and_fix_projection(self, seq_dim, struct_dim, local_dim=None, global_dim=None):
        # Check sequence dimension
        if seq_dim != self.seq_input_dim:
            logger.warning(f"DualBranchFusionPredictor: Input sequence dim {seq_dim} != config dim {self.seq_input_dim}. Re-initializing sequence layers.")
            self.seq_input_dim = seq_dim
            
            # Re-initialize Sequence Tower
            seq_layers = int(self.config.get("seq_transformer_layers", 2))
            seq_heads = int(self.config.get("seq_attention_heads", 4))
            use_attention_pooling = bool(self.config.get("use_attention_pooling", True))
            
            self.sequence_tower = SequenceTower(
                input_dim=self.seq_input_dim,
                hidden_dim=self.branch_hidden_dim,
                num_layers=seq_layers,
                num_heads=seq_heads,
                dropout=self.dropout,
                use_attention_pooling=use_attention_pooling,
            ).to(self.device)
            
        # Check local dimension
        if local_dim is not None and local_dim != self.local_input_dim:
            logger.warning(f"DualBranchFusionPredictor: Input local dim {local_dim} != config dim {self.local_input_dim}. Re-initializing local projection.")
            self.local_input_dim = local_dim
            self.local_projection = nn.Sequential(
                nn.Linear(self.local_input_dim, self.branch_hidden_dim),
                nn.LayerNorm(self.branch_hidden_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            ).to(self.device)
            
        # Check global dimension
        if global_dim is not None and global_dim != self.global_input_dim:
            logger.warning(f"DualBranchFusionPredictor: Input global dim {global_dim} != config dim {self.global_input_dim}. Re-initializing global projection.")
            self.global_input_dim = global_dim
            self.global_projection = nn.Sequential(
                nn.Linear(self.global_input_dim, self.branch_hidden_dim),
                nn.LayerNorm(self.branch_hidden_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            ).to(self.device)

        # Check structure dimension
        if self.use_structure and struct_dim is not None and struct_dim != self.struct_input_dim:
            logger.warning(f"DualBranchFusionPredictor: Input structure dim {struct_dim} != config dim {self.struct_input_dim}. Re-initializing structure layers.")
            self.struct_input_dim = struct_dim
            
            struct_layers = int(self.config.get("struct_transformer_layers", 2))
            struct_heads = int(self.config.get("struct_attention_heads", 4))
            use_attention_pooling = bool(self.config.get("use_attention_pooling", True))
            
            self.structure_tower = StructureTower(
                input_dim=self.struct_input_dim,
                hidden_dim=self.branch_hidden_dim,
                dropout=self.dropout,
                num_layers=struct_layers,
                num_heads=struct_heads,
                use_attention_pooling=use_attention_pooling,
            ).to(self.device)
