"""
Training loop mixin.

Holds the main ``train`` orchestration, stage updates, one-epoch training and
batch-regularization dispatch. Method bodies are moved verbatim from
``utils.training_utils_enhanced``.
"""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score
)

from utils.training_manager.tensor_range_observer import check_gpu_memory


class TrainingLoopMixin:
    """Main training loop and per-epoch training logic."""

    def train(self):
        """Run the full training workflow."""
        self.logger.info("=== Start Enhanced Training ===")
        
        # Ensure micro-environment features are pre-computed
        self._ensure_micro_env_precomputed(self.train_loader, "Training")
        self._ensure_micro_env_precomputed(self.val_loader, "Validation")
        
        # Track best metrics.
        best_val_loss = float('inf')
        best_val_acc = 0.0
        best_val_f1 = 0.0
        best_val_mcc = 0.0
        best_val_auprc = 0.0
        best_epoch = 0
        
        early_stopping_counter = 0
        early_stopping_patience = self.early_stopping['patience']
        use_early_stopping = self.early_stopping['use_early_stopping']
        
        # Check initial GPU status.
        if torch.cuda.is_available():
            self.logger.info("TrainingStart GPU:")
            self.logger.info(check_gpu_memory())
        
        self.logger.info(f": {self.grad_accum_steps}")
        if self.gradient_clip_val is not None:
            self.logger.info(f" Threshold: {self.gradient_clip_val}")
        else:
            self.logger.info(": Enable")
        if self.scheduler_type:
            self.logger.info(f": {self.scheduler_type}")
        else:
            self.logger.info(": Use")

        num_epochs = self.config.get('epochs', 50)
        
        for epoch in range(num_epochs):
            # Epoch header.
            self.logger.info("="*80)
            self.logger.info(f"StartTraining Epoch {epoch+1}/{num_epochs}")
            self.logger.info("="*80)
            
            # GPU memory at epoch start.
            if torch.cuda.is_available():
                self.logger.info(f"Epoch {epoch+1} Start GPU:")
                self.logger.info(check_gpu_memory())
            
            # Stage-wise training schedule.
            self._update_training_stage(epoch)

            # Update center curriculum (if supported by the model).
            if hasattr(self.model, 'update_center_curriculum'):
                self.model.update_center_curriculum(epoch)

            # Train one epoch.
            train_metrics = self._train_epoch(epoch)

            # Validate.
            val_metrics = self._validate_epoch(epoch)

            # Update adaptive weights.
            if self.adaptive_weight_scheduler is not None:
                # Use validation metrics as a proxy for per-class accuracies:
                # - pos_acc: recall
                # - neg_acc: specificity when available; otherwise a fallback heuristic.
                if 'val_specificity' in val_metrics: # check if I added it or if it exists
                     neg_acc = val_metrics['val_specificity']
                else:
                     # Fallback heuristic when specificity is not available.
                     pos_acc = val_metrics.get('val_recall', 0.5)
                     neg_acc = 0.8  # Assume negatives are typically easier
                     
                class_accuracies = [neg_acc, val_metrics.get('val_recall', 0.5)]
                
                new_weights = self.adaptive_weight_scheduler.update_weights(class_accuracies)
                
                # Note: the weights are consumed directly in _compute_basic_loss, so there is no need to
                # additionally update self.pos_weight here unless used for logging.
                self.logger.info(f"Epoch {epoch+1}: {new_weights.tolist()}")

            # Update adaptive dropout schedule.
            if self.dropout_scheduler is not None:
                self.dropout_scheduler.step(epoch, val_metrics['val_loss'])

                # Log dropout rates every 10 epochs.
                if epoch % 10 == 0:
                    dropout_rates = self.dropout_scheduler.get_all_dropout_rates()
                    if dropout_rates:
                        self.logger.info("Current dropout rates:")
                        for layer_name, rate in dropout_rates.items():
                            self.logger.info(f"  {layer_name}: {rate:.4f}")

            # Call model-level dropout scheduling hook when available.
            if hasattr(self.model, 'update_dropout_schedule'):
                self.model.update_dropout_schedule(epoch, val_metrics['val_loss'])

            # Update training history.
            self._update_history(train_metrics, val_metrics)
            
            # Log to TensorBoard.
            self._log_to_tensorboard(epoch, train_metrics, val_metrics)

            # Step epoch-based scheduler.
            self._step_scheduler_epoch(epoch, val_metrics)
            
            # Check early stopping / best model.
            improvement_flag = ""
            should_stop, improvement_flag = self._check_early_stopping(
                val_metrics, epoch, best_val_loss, best_val_acc, best_val_f1,
                best_val_mcc, best_val_auprc, best_epoch
            )

            # Update best metrics (when improved).
            if "New best model" in improvement_flag:
                best_val_loss = val_metrics['val_loss']
                best_val_acc = val_metrics['val_acc']
                best_val_f1 = val_metrics.get('val_f1', 0.0)
                best_val_mcc = val_metrics.get('val_mcc', 0.0)
                best_val_auprc = val_metrics.get('val_auprc', 0.0)
                best_epoch = epoch

            # Stop if early stopping triggers.
            if should_stop:
                self.logger.info("="*80)
                self.logger.info(f", {epoch+1} Training")
                self.logger.info(f"BestModel {best_epoch+1} ")
                self.logger.info("="*80)
                break
            
            # Epoch summary.
            self.logger.info("="*60)
            self.logger.info(f"Epoch {epoch+1} {improvement_flag}")
            self.logger.info(f"Training: Loss={train_metrics.get('loss', 0):.4f}, Acc={train_metrics.get('accuracy', 0):.4f}")
            self.logger.info(f"Validation: Loss={val_metrics['val_loss']:.4f}, Acc={val_metrics['val_acc']:.4f}, "
                           f"F1={val_metrics.get('val_f1', 0):.4f}")
            self.logger.info(f" Best: Epoch {best_epoch+1}, Loss={best_val_loss:.4f}, "
                           f"Acc={best_val_acc:.4f}, F1={best_val_f1:.4f}")
            self.logger.info("="*60)
        
        # Save final model.
        final_model_path = os.path.join(self.output_dir, 'final_model.pt')
        torch.save(self.model.state_dict(), final_model_path)
        
        # Close TensorBoard writer.
        if self.tb_writer is not None:
            self.tb_writer.close()
        
        # Return best metrics.
        return {
            'best_val_loss': best_val_loss,
            'best_val_acc': best_val_acc,
            'best_val_f1': best_val_f1,
            'best_val_mcc': best_val_mcc,
            'best_val_auprc': best_val_auprc,
            'best_epoch': best_epoch,
            'history': self.training_history
        }
    
    def _update_training_stage(self, epoch: int) -> None:
        if not hasattr(self.model, 'set_training_stage'):
            return

        if self.structure_warmup_epochs > 0 and epoch < self.structure_warmup_epochs:
            stage = 'structure_warmup'
        elif self.full_finetune_epoch is not None and epoch >= self.full_finetune_epoch:
            stage = 'full_finetune'
        else:
            stage = 'joint'

        if stage == self._current_stage:
            return

        stage_changed = False
        if hasattr(self.model, 'set_training_stage'):
            try:
                self.model.set_training_stage(stage)
                self.logger.info(f" Training -> {stage}")
                stage_changed = True
            except Exception as exc:
                self.logger.warning(f" Training {stage} Failed: {exc}")

        self._apply_stage_regularization(stage)
        if not stage_changed:
            self.logger.info(f" -> {stage}")
        self._current_stage = stage

    def _train_epoch(self, epoch):
        """Train one epoch (verbose logging variant)."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        all_train_preds = []
        all_train_labels = []
        all_train_probs = []
        
        # Track time.
        epoch_start_time = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        observer = getattr(self, 'nan_observer', None)
        observer_enabled = bool(observer and getattr(observer, 'enabled', False))

        for batch_idx, batch in enumerate(self.train_loader):
            batch_start_time = time.time()
            
            # Ensure tensors are on the correct device.
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(self.device)
                elif isinstance(batch[key], dict):
                    for subkey in batch[key]:
                        if isinstance(batch[key][subkey], torch.Tensor):
                            batch[key][subkey] = batch[key][subkey].to(self.device)

            # Training-time regularization (random masking, mixup, etc.).
            self._apply_batch_regularization(batch)
            
            # Inject fractional epoch index for center-curriculum scheduling.
            batch['center_curriculum_epoch'] = epoch + (batch_idx / max(1, len(self.train_loader)))
            
            if observer_enabled:
                observer.inspect_batch(
                    batch,
                    phase='train',
                    epoch=epoch,
                    batch_idx=batch_idx,
                    global_step=self.global_step,
                )

            context_pushed = False
            if observer_enabled:
                observer.push_context(
                    phase='train',
                    epoch=epoch,
                    batch_idx=batch_idx,
                    global_step=self.global_step,
                )
                context_pushed = True

            # Forward pass.
            try:
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(batch)
                    
                    # Extract auxiliary losses (if provided by the model).
                    batch_aux_loss = 0.0
                    aux_loss_dict = {}
                    if isinstance(outputs, dict) and 'auxiliary_losses' in outputs:
                        for k, v in outputs['auxiliary_losses'].items():
                            if isinstance(v, torch.Tensor):
                                batch_aux_loss += v
                                aux_loss_dict[k] = v.item()
                            else:
                                batch_aux_loss += v
                                aux_loss_dict[k] = v

                    labels = batch['label']

                    # Normalize output formats.
                    importance_scores = None
                    is_multitask = False
                    features = None

                    if isinstance(outputs, tuple):
                        # Multi-task output: (class_logits, strength_logits)
                        # Interpretability output: (predictions, importance_scores)
                        if len(outputs) == 2 and isinstance(outputs[0], torch.Tensor) and isinstance(outputs[1], torch.Tensor):
                            # Detect multi-task format.
                            if outputs[0].dim() == 2 and outputs[0].size(-1) == 2 and outputs[1].dim() in [1, 2]:
                                # Multi-task output.
                                is_multitask = True
                                class_logits, strength_logits = outputs
                                logits = class_logits  # Use class logits as the primary output
                            else:
                                # Interpretability output.
                                logits = outputs[0]
                                importance_scores = outputs[1] if len(outputs) > 1 else None
                        elif len(outputs) == 3:
                             # May contain (logits, features, other) or (logits, strength, aux).
                             logits = outputs[0]
                             if isinstance(outputs[1], torch.Tensor) and outputs[1].dim() > 1:
                                 features = outputs[1] # Assume second element is features if it looks like embeddings
                        else:
                            # Other tuple formats.
                            logits = outputs[0]
                            importance_scores = outputs[1] if len(outputs) > 1 else None
                    elif isinstance(outputs, dict):
                        if 'logits' in outputs:
                            logits = outputs['logits']
                        elif 'predicted_outcome' in outputs:
                            logits = outputs['predicted_outcome']
                        else:
                            logits = outputs[list(outputs.keys())[0]]
                        
                        # Try to extract features.
                        if 'features' in outputs:
                            features = outputs['features']
                        elif 'embedding' in outputs:
                            features = outputs['embedding']
                        elif 'projection' in outputs:
                            features = outputs['projection']
                    else:
                        logits = outputs

                    # Ensure tensor dimensions match.
                    if logits.dim() > 1 and logits.size(-1) == 1:
                        logits = logits.squeeze(-1)
                    if labels.dim() > 1 and labels.size(-1) == 1:
                        labels = labels.squeeze(-1)

                    # Multi-task special-case handling.
                    if is_multitask and logits.dim() == 2 and logits.size(-1) == 2:
                        # Multi-task models may require a specialized loss (e.g. MultiTaskLoss) that consumes
                        # all heads. This path falls back to CrossEntropyLoss when the richer loss is unavailable.
                        if isinstance(outputs, tuple) and len(outputs) == 3:
                             # outputs: (logits, strength, aux_outputs)
                             pass
                             
                        # Convert labels to int64.
                        labels_long = labels.long()
                        # loss = F.cross_entropy(logits, labels_long) # OLD logic
                        
                        # NEW LOGIC: Try to use the model's loss if available or construct it
                        if isinstance(outputs, tuple) and len(outputs) == 3:
                            logits, strength_pred, aux_outputs = outputs
                            # Strength targets may be present in the batch.
                            strengths = batch.get('strengths', torch.zeros_like(labels))
                            
                            # Try a richer criterion signature when supported.
                            try:
                                loss_dict = self.criterion(logits, strength_pred, labels, strengths, aux_outputs)
                                loss = loss_dict['loss']
                                batch_aux_loss = loss_dict.get('loss_aux', 0.0)
                            except (TypeError, AttributeError):
                                # Fallback: the manager may not expose a compatible
                                # ``criterion`` (it is never initialized for the
                                # default single-head models), so fall back to CE.
                                loss = F.cross_entropy(logits, labels_long)
                        else:
                             loss = F.cross_entropy(logits, labels_long)

                    else:
                        # Convert probabilities back to logits when inputs appear to be in (0, 1).
                        if torch.all((logits >= 0) & (logits <= 1)) and torch.all(logits != 0) and torch.all(logits != 1):
                            # Use a numerically stable logit transform.
                            eps = 1e-7
                            logits = torch.clamp(logits, eps, 1-eps)
                            logits = torch.log(logits / (1 - logits))

                        # Compute loss.
                        loss = self._compute_loss(logits, labels)
                        
                        # Add auxiliary loss when present.
                        if isinstance(batch_aux_loss, torch.Tensor) or batch_aux_loss > 0:
                            loss = loss + batch_aux_loss
            finally:
                if observer_enabled and context_pushed:
                    observer.pop_context()

            # [Fix] Guard against NaN loss.
            if torch.isnan(loss):
                self.logger.error(f" Error: Loss NaN (Epoch {epoch}, Batch {batch_idx})")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            loss_value = float(loss.detach().item())
            total_loss += loss_value

            # Backprop with gradient accumulation (GradScaler).
            self.scaler.scale(loss / self.grad_accum_steps).backward()

            if observer_enabled and isinstance(logits, torch.Tensor):
                observer.observe_tensor(
                    'train_logits',
                    logits.detach(),  # Explicit detach
                    phase='train',
                    epoch=epoch,
                    batch_idx=batch_idx,
                    global_step=self.global_step,
                    reason='logits',
                )

            # Multi-task statistics.
            if is_multitask and logits.dim() == 2 and logits.size(-1) == 2:
                if observer_enabled:
                    observer.observe_scalar(
                        'train_loss',
                        loss.detach(),
                        phase='train',
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=self.global_step,
                    )

                # Multi-class statistics.
                probs = torch.softmax(logits.detach(), dim=-1)
                preds = torch.argmax(probs, dim=-1)
                labels_binary = labels.long()
                preds_binary = preds
                correct += (preds_binary == labels_binary).sum().item()
                total += labels.size(0)

            # Collect predictions and labels for detailed metrics.
                all_train_probs.extend(probs[:, 1].cpu().numpy())  # Positive-class probability
                all_train_preds.extend(preds_binary.cpu().numpy())
                all_train_labels.extend(labels_binary.cpu().numpy())
            else:
                if observer_enabled:
                    observer.observe_scalar(
                        'train_loss',
                        loss.detach(),
                        phase='train',
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=self.global_step,
                    )

                # Statistics.
                # [Fix] Handle NaN in logits before sigmoid
                if torch.isnan(logits).any():
                     self.logger.warning("NaN detected in logits during training statistics. Replacing with zeros.")
                     logits_for_stats = torch.nan_to_num(logits.detach(), nan=0.0)
                else:
                     logits_for_stats = logits.detach()

                probs = torch.sigmoid(logits_for_stats)
                
                # [Fix] Handle NaN in probs
                if torch.isnan(probs).any():
                     self.logger.warning("NaN detected in probabilities. Replacing with 0.")
                     probs = torch.nan_to_num(probs, nan=0.0)

                preds = probs > 0.5
                labels_binary = (labels > 0.5).long()
                preds_binary = preds.long()
                correct += (preds_binary == labels_binary).sum().item()
                total += labels.size(0)

                # Collect predictions and labels for detailed metrics.
                all_train_probs.extend(probs.cpu().numpy())
                all_train_preds.extend(preds_binary.cpu().numpy())
                all_train_labels.extend(labels_binary.cpu().numpy())

            if observer_enabled:
                observer.observe_tensor(
                    'train_probs',
                    probs,
                    phase='train',
                    epoch=epoch,
                    batch_idx=batch_idx,
                    global_step=self.global_step,
                    reason='probabilities',
                )

            should_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or ((batch_idx + 1) == len(self.train_loader))
            if should_step:
                # [Fix] Check for NaN/Inf in gradients before update to prevent weight corruption
                # Use scaler to check for invalid gradients if AMP is enabled
                grad_invalid = False
                
                # Unscale gradients before clipping and checking for NaNs
                self.scaler.unscale_(self.optimizer)
                
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            grad_invalid = True
                            self.logger.warning(f"Invalid gradients (NaN/Inf) detected in {name}. Skipping optimization step to protect model weights.")
                            break
                
                if grad_invalid:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.update() # Still need to update scaler
                    continue

                if self.gradient_clip_val is not None:
                    try:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip_val)
                    except RuntimeError as clip_error:
                        self.logger.warning(f" Failed: {clip_error}")
                
                # scaler.step() first unscales gradients of the optimizer's assigned params.
                # If these gradients do not contain infs or NaNs, optimizer.step() is then called,
                # otherwise, optimizer.step() is skipped.
                self.scaler.step(self.optimizer)
                
                # Updates the scale for next iteration.
                self.scaler.update()
                
                self.global_step += 1
                self._update_weight_decay()
                if self.scheduler_step_on_batch and self.scheduler is not None:
                    self._step_scheduler_batch()
                self.optimizer.zero_grad(set_to_none=True)

                if observer_enabled:
                    observer.update_global_step(self.global_step)
            
            # Batch processing time.
            batch_time = time.time() - batch_start_time
            
            # Log detailed info every 100 batches.
            if batch_idx % 100 == 0:
                current_lr = self._get_current_lr()
                self.logger.info(f'Epoch {epoch+1}, Batch {batch_idx}/{len(self.train_loader)}, '
                               f'Loss: {loss.item():.4f}, LR: {current_lr:.6f}, '
                               f'Batch Time: {batch_time:.3f}s')
            
            # Log GPU memory every 500 batches.
            if batch_idx % 500 == 0 and torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                self.logger.info(f'GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB')
        
        # Epoch total time.
        epoch_time = time.time() - epoch_start_time
        
        # Detailed training-set statistics.
        all_train_probs = np.array(all_train_probs)
        all_train_labels = np.array(all_train_labels)
        train_binary_preds = (all_train_probs > 0.5).astype(int)
        
        # Training-set metrics.
        train_precision = precision_score(all_train_labels, train_binary_preds, zero_division=0)
        train_recall = recall_score(all_train_labels, train_binary_preds, zero_division=0)
        train_f1 = f1_score(all_train_labels, train_binary_preds, zero_division=0)
        train_mcc = matthews_corrcoef(all_train_labels, train_binary_preds)
        
        # AUC.
        if len(np.unique(all_train_labels)) > 1:
            # [Fix] Check for NaNs in all_train_probs
            if np.isnan(all_train_probs).any():
                self.logger.warning("NaN detected in all_train_probs before AUC calculation. Replacing with 0.")
                all_train_probs = np.nan_to_num(all_train_probs, nan=0.0)
            
            try:
                train_auc = roc_auc_score(all_train_labels, all_train_probs)
            except ValueError as e:
                self.logger.error(f"Error calculating AUC: {e}")
                train_auc = 0.5
        else:
            train_auc = 0.5
        
        avg_loss = total_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0.0
        
        if total > 0:
            accuracy = correct / total
        else:
            self.logger.warning(f"Epoch {epoch+1}: No samples processed successfully (total=0). This usually indicates NaN loss in all batches.")
            accuracy = 0.0
        
        # Detailed training summary.
        self.logger.info("="*60)
        self.logger.info(f"Epoch {epoch+1} training completed (time: {epoch_time:.2f}s)")
        self.logger.info("Training:")
        
        # Label/prediction distribution.
        unique_labels, label_counts = np.unique(all_train_labels, return_counts=True)
        unique_preds, pred_counts = np.unique(train_binary_preds, return_counts=True)
        self.logger.info(f"  Label distribution: {dict(zip(unique_labels.astype(int), label_counts))}")
        self.logger.info(f"  Prediction distribution: {dict(zip(unique_preds.astype(int), pred_counts))}")
        
        # Probability statistics.
        self.logger.info(f"  Probability range: [{all_train_probs.min():.4f}, {all_train_probs.max():.4f}]")
        self.logger.info(f"  Probability mean:  {all_train_probs.mean():.4f}")
        self.logger.info(f"  Probability std:   {all_train_probs.std():.4f}")

        # Confidence distribution.
        high_confidence_count = np.sum(all_train_probs >= 0.8)
        medium_confidence_count = np.sum((all_train_probs >= 0.5) & (all_train_probs < 0.8))
        low_confidence_count = np.sum(all_train_probs < 0.5)
        total_samples = len(all_train_probs)

        self.logger.info("Confidence distribution:")
        self.logger.info(f"  High (>=0.8):   {high_confidence_count}/{total_samples} ({high_confidence_count/total_samples*100:.1f}%)")
        self.logger.info(f"  Medium (0.5-0.8): {medium_confidence_count}/{total_samples} ({medium_confidence_count/total_samples*100:.1f}%)")
        self.logger.info(f"  Low (<0.5):     {low_confidence_count}/{total_samples} ({low_confidence_count/total_samples*100:.1f}%)")

        # Detailed metrics.
        self.logger.info("Training metrics:")
        self.logger.info(f"  Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        self.logger.info(f"  Precision: {train_precision:.4f}, Recall: {train_recall:.4f}")
        self.logger.info(f"  F1: {train_f1:.4f}, MCC: {train_mcc:.4f}")
        self.logger.info(f"  AUC: {train_auc:.4f}")
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': train_precision,
            'recall': train_recall,
            'f1': train_f1,
            'mcc': train_mcc,
            'auc': train_auc
        }
    
    def _apply_batch_regularization(self, batch):
        """Optionally apply extra regularization to a training batch."""
        if self.random_mask_prob > 0:
            self._apply_random_mask(batch)

        if self.use_mixup and self.mixup_prob > 0 and batch.get('sequence_features') is not None:
            if batch['sequence_features'].size(0) > 1:
                trigger = float(torch.rand(1, device=self.device).item())
                if trigger < self.mixup_prob:
                    self._apply_mixup(batch)
