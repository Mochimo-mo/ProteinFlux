class TrainingRunMixin:
    """High-level run orchestration mixin for :class:`EnhancedPTMsTrainer`."""

    def run(self):
        """Run the full training and evaluation workflow."""
        try:
            # 1. Prepare data
            if not self.prepare_data():
                self.logger.error("Data Failed")
                return False

            # 2. Create model
            if not self.create_model():
                self.logger.error("ModelCreateFailed")
                return False

            # 3. Set up training components
            if not self.setup_training():
                self.logger.error("Training Failed")
                return False

            # 4. Run training
            if not self.train():
                self.logger.error("TrainingFailed")
                return False

            # 4.5 Tune validation threshold and calibration
            self._tune_threshold_and_calibration()

            # 5. Evaluate model
            test_metrics = self.evaluate()
            if test_metrics is None:
                self.logger.error(" Failed")
                return False

            # 6. Optional K-Fold validation
            if self.config.get('use_kfold', False):
                self._run_kfold_validation()

            self.logger.info("="*80)
            self.logger.info("Training Completed!")
            self.logger.info("="*80)

            return True

        except Exception as e:
            self.logger.error(f" Error: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
