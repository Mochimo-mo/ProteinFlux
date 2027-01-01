import torch.nn as nn

from models.predictors.acetylation_predictor import AcetylationPredictor


class AblationWrapper(nn.Module):
    """Wrapper for ablation studies on different components of the acetylation predictor."""
    
    def __init__(self, base_model_config, ablation_configs=None):
        """
        Initialize the ablation wrapper.
        
        Args:
            base_model_config: Configuration for the base model.
            ablation_configs (dict): Dictionary of configurations for ablation variants.
        """
        super().__init__()
        
        # Initialize base model
        self.base_model = AcetylationPredictor(**base_model_config)
        
        # Initialize ablation variants
        self.ablation_models = nn.ModuleDict()
        
        if ablation_configs:
            for name, config in ablation_configs.items():
                self.ablation_models[name] = AcetylationPredictor(**config)
                
    def forward(self, seq_data, local_seq_data=None, struct_data=None, model_name=None):
        """
        Forward pass.
        
        Args:
            seq_data: Global sequence data.
            local_seq_data: Local sequence data.
            struct_data: Structure data (optional).
            model_name (str): Ablation model name to use (None for the base model).
            
        Returns:
            torch.Tensor or dict: Model outputs.
        """
        if model_name is None:
            return self.base_model(seq_data, local_seq_data, struct_data)
        else:
            return self.ablation_models[model_name](seq_data, local_seq_data, struct_data)
            
    def evaluate_all(self, seq_data, local_seq_data=None, struct_data=None):
        """
        Evaluate all model variants.
        
        Args:
            seq_data: Global sequence data.
            local_seq_data: Local sequence data.
            struct_data: Structure data (optional).
            
        Returns:
            dict: Mapping from model name to outputs.
        """
        results = {
            'base': self.base_model(seq_data, local_seq_data, struct_data)
        }
        
        for name in self.ablation_models:
            results[name] = self.ablation_models[name](seq_data, local_seq_data, struct_data)
            
        return results
