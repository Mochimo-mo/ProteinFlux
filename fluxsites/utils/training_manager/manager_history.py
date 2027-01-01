"""
History/logging mixin.

Holds TensorBoard logging, LR/scheduler stepping, training-history bookkeeping
and early-stopping checks. Method bodies are moved verbatim from
``utils.training_utils_enhanced``.
"""

import os

import torch

from utils.common_utils import safe_torch_load


class HistoryMixin:
    """Logging, scheduler and history/early-stopping helpers."""

    def _log_to_tensorboard(self, epoch, train_metrics, val_metrics):
        """Log metrics to TensorBoard."""
        if self.tb_writer is not None:
            # Training metrics.
            for key, value in train_metrics.items():
                self.tb_writer.add_scalar(f'Train/{key}', value, epoch)

            # Validation metrics.
            for key, value in val_metrics.items():
                if key != 'best_threshold':
                    self.tb_writer.add_scalar(f'Validation/{key}', value, epoch)

            # Learning rate.
            self.tb_writer.add_scalar('Learning_Rate', self._get_current_lr(), epoch)

    def _get_current_lr(self):
        """Get current learning rate."""
        if self.scheduler is not None and hasattr(self.scheduler, 'get_last_lr'):
            last_lr = self.scheduler.get_last_lr()
            if isinstance(last_lr, (list, tuple)):
                return float(last_lr[0])
            return float(last_lr)
        return float(self.optimizer.param_groups[0]['lr'])

    def _step_scheduler_batch(self):
        """Step scheduler on each batch when configured."""
        if not self.scheduler or not self.scheduler_step_on_batch:
            return
        try:
            self.scheduler.step()
        except TypeError:
            self.scheduler.step(self.global_step)

    def _step_scheduler_epoch(self, epoch, val_metrics):
        """Step scheduler at epoch boundaries."""
        if not self.scheduler or self.scheduler_step_on_batch:
            return

        if self.scheduler_type == 'plateau':
            metric_value = val_metrics.get(self.monitor_metric)
            if metric_value is None:
                metric_value = val_metrics.get('val_loss', 0.0)
            self.scheduler.step(metric_value)
        elif self.scheduler_type == 'cosine_warm_restarts':
            try:
                self.scheduler.step(epoch + 1)
            except TypeError:
                self.scheduler.step()
        else:
            try:
                self.scheduler.step()
            except TypeError:
                self.scheduler.step(epoch + 1)
    
    def _update_history(self, train_metrics, val_metrics):
        """Update training history."""
        self.training_history['train_loss'].append(train_metrics['loss'])
        self.training_history['train_acc'].append(train_metrics['accuracy'])
        self.training_history['train_f1'].append(train_metrics['f1'])
        
        self.training_history['val_loss'].append(val_metrics['val_loss'])
        self.training_history['val_acc'].append(val_metrics['val_acc'])
        self.training_history['val_f1'].append(val_metrics['val_f1'])
        self.training_history['val_auc'].append(val_metrics['val_auc'])
        self.training_history['val_precision'].append(val_metrics['val_precision'])
        self.training_history['val_recall'].append(val_metrics['val_recall'])
        self.training_history['val_mcc'].append(val_metrics['val_mcc'])
        self.training_history['val_auprc'].append(val_metrics['val_auprc'])
    
    def _check_early_stopping(self, val_metrics, epoch, best_val_loss, best_val_acc,
                             best_val_f1, best_val_mcc, best_val_auprc, best_epoch):
        """
        Check early stopping criteria.

        Args:
            val_metrics: Validation metric dict.
            epoch: Current epoch.
            best_val_*: Current best metrics.
            best_epoch: Best epoch so far.

        Returns:
            tuple: (should_stop, improvement_flag)
        """
        if not self.early_stopping['use_early_stopping']:
            # Even without early stopping, save a best checkpoint when improved.
            if val_metrics['val_loss'] < best_val_loss:
                best_model_path = os.path.join(self.output_dir, 'best_model.pt')
                torch.save(self.model.state_dict(), best_model_path)
                self.logger.info(f"Saved best model to: {best_model_path}")
                return False, " *** New best model! ***"
            return False, ""

        monitor_metric = self.early_stopping['monitor_metric']
        mode = self.early_stopping['mode']
        min_delta = self.early_stopping['min_delta']
        patience = self.early_stopping['patience']

        # Current monitored metric value.
        current_score = val_metrics.get(monitor_metric, val_metrics['val_loss'])

        # Determine whether there is an improvement.
        improved = False
        if mode == 'min':
            improved = current_score < (self.early_stopping['best_score'] - min_delta)
        else:  # mode == 'max'
            improved = current_score > (self.early_stopping['best_score'] + min_delta)

        improvement_flag = ""

        if improved:
            # Improvement: update best score and reset counter.
            self.early_stopping['best_score'] = current_score
            self.early_stopping['counter'] = 0
            improvement_flag = " *** New best model! ***"

            # Save best model.
            best_model_path = os.path.join(self.output_dir, 'best_model.pt')
            torch.save(self.model.state_dict(), best_model_path)

            if self.early_stopping['verbose']:
                self.logger.info(f"Saved best model to: {best_model_path}")
                self.logger.info(f"Monitored metric {monitor_metric} improved: {current_score:.6f}")
        else:
            # No improvement: increment counter.
            self.early_stopping['counter'] += 1
            improvement_flag = f" (patience {self.early_stopping['counter']}/{patience})"

            if self.early_stopping['verbose'] and self.early_stopping['counter'] > 0:
                self.logger.info(
                    f"Monitored metric {monitor_metric} did not improve: {current_score:.6f} "
                    f"(best: {self.early_stopping['best_score']:.6f})"
                )

        # Check whether training should stop.
        should_stop = self.early_stopping['counter'] >= patience

        if should_stop and self.early_stopping['restore_best_weights']:
            # Restore best weights.
            best_model_path = os.path.join(self.output_dir, 'best_model.pt')
            if os.path.exists(best_model_path):
                self.model.load_state_dict(safe_torch_load(best_model_path))
                if self.early_stopping['verbose']:
                    self.logger.info("Restored best model weights")

        return should_stop, improvement_flag
