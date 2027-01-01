"""
Regularization mixin.

Holds stage-wise dropout/weight-decay adjustments, random masking and mixup.
Method bodies are moved verbatim from ``utils.training_utils_enhanced``.
"""

import numpy as np
import torch


class RegularizationMixin:
    """Stage-wise and batch-level regularization helpers."""

    def _apply_stage_regularization(self, stage: str) -> None:
        """Adjust dropout and weight decay based on the training stage."""
        if not isinstance(stage, str):
            return

        stage_key = stage.lower().strip()
        dropout_multiplier = float(self.config.get(f"{stage_key}_dropout_multiplier", 1.0) or 1.0)
        weight_decay_multiplier = float(self.config.get(f"{stage_key}_weight_decay_multiplier", 1.0) or 1.0)

        self._set_dropout_multiplier(dropout_multiplier)
        self._set_weight_decay_multiplier(weight_decay_multiplier)

        self.logger.info(
            ": stage=%s, dropout_multiplier=%.3f, weight_decay_multiplier=%.3f",
            stage_key,
            dropout_multiplier,
            weight_decay_multiplier,
        )

    def _set_dropout_multiplier(self, multiplier: float) -> None:
        if not self._dropout_layers:
            return

        try:
            multiplier = float(multiplier)
        except (TypeError, ValueError):
            multiplier = 1.0

        multiplier = max(0.0, multiplier)
        for module in self._dropout_layers:
            base_rate = self._dropout_base_rates.get(module, getattr(module, 'p', 0.0))
            new_rate = max(0.0, min(0.95, base_rate * multiplier))
            module.p = new_rate

    def _set_weight_decay_multiplier(self, multiplier: float) -> None:
        if not self.optimizer or not self.optimizer.param_groups:
            return

        try:
            multiplier = float(multiplier)
        except (TypeError, ValueError):
            multiplier = 1.0

        multiplier = max(0.0, multiplier)

        if not hasattr(self, '_base_target_weight_decays'):
            self._base_target_weight_decays = [group.get('weight_decay', 0.0) for group in self.optimizer.param_groups]

        for idx, group in enumerate(self.optimizer.param_groups):
            base_value = self._base_target_weight_decays[idx] if idx < len(self._base_target_weight_decays) else self.config.get('weight_decay', 0.0)
            target = float(base_value) * multiplier
            if idx < len(self._target_weight_decays):
                self._target_weight_decays[idx] = target
            else:
                self._target_weight_decays.append(target)

        if hasattr(self, '_base_weight_decay_final'):
            self.weight_decay_warmup_final = self._base_weight_decay_final * multiplier

        if self.weight_decay_warmup_steps > 0:
            ratio = 0.0
            if self.weight_decay_warmup_steps > 0:
                ratio = min(1.0, max(0.0, self.global_step / float(self.weight_decay_warmup_steps)))
            for idx, group in enumerate(self.optimizer.param_groups):
                target = self._target_weight_decays[idx] if idx < len(self._target_weight_decays) else self.weight_decay_warmup_final
                adjusted = self.weight_decay_warmup_init + (target - self.weight_decay_warmup_init) * ratio
                group['weight_decay'] = adjusted
        else:
            for idx, group in enumerate(self.optimizer.param_groups):
                target = self._target_weight_decays[idx] if idx < len(self._target_weight_decays) else group.get('weight_decay', 0.0)
                group['weight_decay'] = target

    def _apply_random_mask(self, batch):
        """Apply random masking to input features."""
        seq_features = batch.get('sequence_features')
        if not isinstance(seq_features, torch.Tensor):
            return

        if self.random_mask_prob <= 0:
            return

        batch_size, window_len = seq_features.shape[0], seq_features.shape[1]
        mask = torch.rand(batch_size, window_len, device=seq_features.device) < self.random_mask_prob
        if mask.any():
            seq_features = seq_features.masked_fill(mask.unsqueeze(-1), 0.0)
            if self.random_mask_scale > 0:
                noise = torch.randn_like(seq_features) * self.random_mask_scale
                seq_features = seq_features + noise * mask.unsqueeze(-1).float()
            batch['sequence_features'] = seq_features

        if self.random_mask_apply_to_local and isinstance(batch.get('local_features'), torch.Tensor):
            local_features = batch['local_features']
            local_mask = torch.rand(local_features.shape[0], local_features.shape[1], device=local_features.device) < self.random_mask_prob
            if local_mask.any():
                batch['local_features'] = local_features.masked_fill(local_mask.unsqueeze(-1), 0.0)

        if isinstance(batch.get('global_features'), torch.Tensor):
            global_features = batch['global_features']
            global_mask = (torch.rand(global_features.shape[0], 1, device=global_features.device) < self.random_mask_prob).float()
            if global_mask.any():
                batch['global_features'] = global_features * (1 - global_mask)

        if self.random_mask_apply_to_structure and isinstance(batch.get('structure_features'), torch.Tensor):
            structure_features = batch['structure_features']
            if structure_features.shape[:2] == mask.shape:
                structure_features = structure_features.masked_fill(mask.unsqueeze(-1), 0.0)
            else:
                struct_mask = torch.rand(structure_features.shape[0], structure_features.shape[1], device=structure_features.device) < self.random_mask_prob
                structure_features = structure_features.masked_fill(struct_mask.unsqueeze(-1), 0.0)
            batch['structure_features'] = structure_features

    def _apply_mixup(self, batch):
        """Apply Mixup augmentation on a batch."""
        seq_features = batch.get('sequence_features')
        if not isinstance(seq_features, torch.Tensor) or seq_features.size(0) < 2:
            return

        lam = self._sample_mixup_lambda()
        perm = torch.randperm(seq_features.size(0), device=seq_features.device)

        batch['sequence_features'] = lam * seq_features + (1 - lam) * seq_features[perm]

        if isinstance(batch.get('local_features'), torch.Tensor):
            local_features = batch['local_features']
            batch['local_features'] = lam * local_features + (1 - lam) * local_features[perm]

        if isinstance(batch.get('global_features'), torch.Tensor):
            global_features = batch['global_features']
            batch['global_features'] = lam * global_features + (1 - lam) * global_features[perm]

        if isinstance(batch.get('structure_features'), torch.Tensor):
            structure_features = batch['structure_features']
            batch['structure_features'] = lam * structure_features + (1 - lam) * structure_features[perm]

        if isinstance(batch.get('structure_mask'), torch.Tensor):
            structure_mask = batch['structure_mask']
            batch['structure_mask'] = lam * structure_mask + (1 - lam) * structure_mask[perm]

        labels = batch.get('label')
        if isinstance(labels, torch.Tensor):
            batch['label'] = lam * labels + (1 - lam) * labels[perm]

    def _sample_mixup_lambda(self):
        alpha = max(self.mixup_alpha, 1e-3)
        lam = float(np.random.beta(alpha, alpha))
        return max(lam, 1.0 - lam)

    def _update_weight_decay(self):
        """Update weight decay using the warmup schedule."""
        if self.weight_decay_warmup_steps <= 0:
            return

        step = min(self.global_step, self.weight_decay_warmup_steps)
        if step <= 0:
            return

        ratio = step / float(self.weight_decay_warmup_steps)
        for idx, group in enumerate(self.optimizer.param_groups):
            target = self._target_weight_decays[idx] if idx < len(self._target_weight_decays) else self.weight_decay_warmup_final
            group['weight_decay'] = self.weight_decay_warmup_init + (target - self.weight_decay_warmup_init) * ratio
