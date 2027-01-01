import copy
from utils.kfold_validator import KFoldValidator
from trainer.kfold_data_manager import TrainerKFoldDataManager


class TrainingKFoldMixin:
    """K-fold validation mixin for :class:`EnhancedPTMsTrainer`."""

    def _run_kfold_validation(self):
        """Run K-fold cross-validation and record variance."""
        if self.full_train_dataset is None or len(self.full_train_dataset) == 0:
            self.logger.warning("K-fold validation requires a training dataset; skipping.")
            return None

        if not self.config.get('use_kfold', False):
            self.logger.info("K-fold validation is disabled in the configuration; skipping.")
            return None

        self.logger.info("=" * 80)
        self.logger.info("K-fold cross-validation")
        self.logger.info("=" * 80)

        try:
            kfold_config = copy.deepcopy(self.config)
            core_for_kfold = kfold_config.get('core_model_type', self.config.get('core_model_type', 'ptm_bert_bilstm'))
            if core_for_kfold == 'dual_branch_fusion':
                kfold_config.setdefault('use_structure', True)
                kfold_config.setdefault('use_precomputed_features', True)
                kfold_config.setdefault('seq_feature_dim', kfold_config.get('seq_dim', 1280))
                kfold_config.setdefault('struct_feature_dim', kfold_config.get('struct_dim', 512))

            data_manager = TrainerKFoldDataManager(self.full_train_dataset, kfold_config, self.args)
            kfold_validator = KFoldValidator(kfold_config, self.device, str(self.output_dir))
            results = kfold_validator.run_kfold_validation(data_manager)

            if results and 'error' not in results:
                f1_mean = results.get('best_val_f1_mean')
                f1_std = results.get('best_val_f1_std')
                acc_mean = results.get('best_val_acc_mean')
                acc_std = results.get('best_val_acc_std')

                self.logger.info("K-fold cross-validation completed:")
                if f1_mean is not None:
                    self.logger.info(f"  Mean validation F1: {f1_mean:.4f} ± {f1_std:.4f}")
                if acc_mean is not None:
                    self.logger.info(f"  Mean validation accuracy: {acc_mean:.4f} ± {acc_std:.4f}")

                self.training_history['kfold_results'] = {
                    'best_val_f1_mean': f1_mean,
                    'best_val_f1_std': f1_std,
                    'best_val_acc_mean': acc_mean,
                    'best_val_acc_std': acc_std,
                    'kfold_config': {
                        'splits': self.config.get('kfold_splits', 5),
                        'stratified': self.config.get('kfold_stratified', True)
                    }
                }

                # Run ensemble evaluation on the held-out test set
                if self.test_loader is not None:
                    self.logger.info("=" * 40)
                    self.logger.info("K-fold ensemble test evaluation")
                    self.logger.info("=" * 40)
                    ensemble_results = kfold_validator.evaluate_ensemble_on_test_set(self.test_loader)
                    if ensemble_results:
                        self.training_history['kfold_ensemble_results'] = ensemble_results
                        # Record key metrics
                        acc = ensemble_results.get('ensemble_test_accuracy') or ensemble_results.get('ensemble_test_acc')
                        f1 = ensemble_results.get('ensemble_test_f1')
                        auc = ensemble_results.get('ensemble_test_roc_auc') or ensemble_results.get('ensemble_test_auc')
                        
                        # Guard against None metrics to avoid formatting errors
                        acc_val = acc if acc is not None else 0.0
                        f1_val = f1 if f1 is not None else 0.0
                        auc_val = auc if auc is not None else 0.0
                        
                        self.logger.info(f"Ensemble test metrics: ACC={acc_val:.4f}, F1={f1_val:.4f}, AUC={auc_val:.4f}")
                else:
                    self.logger.warning("Test dataloader unavailable; skipping ensemble test evaluation.")

            else:
                self.logger.warning(f"K-fold validation produced no valid results: {results}")

            return results

        except Exception as e:
            self.logger.error(f"K-fold validation failed: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None
