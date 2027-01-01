import argparse
import json
import copy
import numpy as np
from pathlib import Path
from utils.config_manager import ConfigManager
from utils.common_utils import set_seed
from trainer.helpers import adjust_cross_attention_hyperparams
from trainer.trainer import EnhancedPTMsTrainer


def parse_arguments():
    """Parse CLI arguments and record explicitly provided options."""
    parser = argparse.ArgumentParser(description='Enhanced PTMs Prediction Training Script')

    # Basic arguments
    parser.add_argument('--data_path', type=str,
                       default='phosphorylation_data_small_batch/acetylation_data_3000.csv',
                       help='Data file path (deprecated; use --train_data_path and --test_data_path).')
    parser.add_argument('--train_data_path', type=str,
                       default='phosphorylation_data_small_batch/train_data.csv',
                       help='Training data CSV path.')
    parser.add_argument('--test_data_path', type=str,
                       default='phosphorylation_data_small_batch/test_data.csv',
                       help='Test data CSV path.')
    parser.add_argument('--features_path', type=str,
                       default='phosphorylation_data_small_batch/features/esm_features.h5',
                       help='Feature H5 path (includes sequence and structure features).')
    parser.add_argument('--target_ptm_type', type=str, default='phosphorylation',
                       help='Target PTM type (e.g., phosphorylation, s-nitrosylation, succinylation, s-palmitoylation, sumoylation, acetylation, methylation, ubiquitination, o_linked_glycosylation, n_linked_glycosylation).')

    # Model architecture
    parser.add_argument('--seq_encoder_type', type=str, default='esm2_t33_650M_UR50D',
                       help='Sequence encoder type.')
    parser.add_argument('--core_model_type', type=str, default='dual_branch_fusion',
                       choices=['transformer', 'bert_bilstm', 'ptm_bert_bilstm', 'acetylation_transformer', 'dual_branch_fusion', 'cnn_dual_stream'],
                       help='Core model type.')
    parser.add_argument('--transformer_layers', type=int, default=None,
                       help='Number of Transformer layers (for bert_bilstm/ptm_bert_bilstm).')
    parser.add_argument('--lstm_hidden_dim', type=int, default=None,
                       help='LSTM hidden dimension (for bert_bilstm/ptm_bert_bilstm).')
    parser.add_argument('--output_dir', type=str, default='',
                       help='Output directory.')
    parser.add_argument('--gpu_ids', type=str, default=None,
                       help='GPU IDs for training, e.g. "0" or "0,1"; use "cpu" for CPU-only; use "auto" for all visible GPUs.')
    parser.add_argument('--config_path', type=str, default=None,
                       help='Path to a config file.')

    # Training
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size.')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='Learning rate.')
    parser.add_argument('--weight_decay', type=float, default=0.4, help='Weight decay.')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of DataLoader worker processes.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--protein_cache_dir', type=str, default=None, help='Protein feature cache directory (shared across runs).')
    parser.add_argument('--window_size', type=int, default=61, help='Global window size.')
    parser.add_argument('--local_window_size', type=int, default=31, help='Local window size.')
    parser.add_argument('--window_size_candidates', type=int, nargs='+', help='Candidate global window sizes for grid search.')
    parser.add_argument('--local_window_size_candidates', type=int, nargs='+', help='Candidate local window sizes for grid search.')

    # Debugging and diagnostics
    parser.add_argument('--enable_nan_debugging', action='store_true', help='Enable NaN debugging hooks to record tensor ranges during forward passes.')
    parser.add_argument('--nan_debug_targets', type=str, nargs='*', default=None,
                       help='Module/class names to monitor (substring match supported); use "all" to monitor everything.')
    parser.add_argument('--nan_debug_frequency', type=int, default=50,
                       help='How often to record finite snapshots (effective only when log-finite is enabled).')
    parser.add_argument('--nan_debug_log_finite', action='store_true', help='Record tensor range snapshots even when there is no NaN/Inf.')
    parser.add_argument('--nan_debug_save_dir', type=str, default=None, help='Output directory for NaN-debug artifacts (tensors/logs).')
    parser.add_argument('--nan_debug_max_saved_tensors', type=int, default=10, help='Maximum number of anomalous tensors to save.')
    parser.add_argument('--nan_debug_break_on_error', action='store_true', help='Raise immediately when NaN/Inf is detected.')
    parser.add_argument('--nan_debug_check_batches', action='store_true', help='Check batch inputs for NaN/Inf before forward.')
    parser.add_argument('--nan_debug_batch_frequency', type=int, default=1, help='Batch check frequency (default: every batch).')
    parser.add_argument('--nan_debug_max_tensors_per_call', type=int, default=6,
                       help='Maximum tensors recorded per forward call (prevents log explosion).')

    # Data loading optimization
    parser.add_argument('--use_optimized_loading', action='store_true', default=True,
                       help='Use the optimized DataLoader pipeline (enabled by default).')
    parser.add_argument('--disable_optimized_loading', action='store_true',
                       help='Disable the optimized DataLoader pipeline and use the legacy path.')

    # Advanced module toggles
    parser.add_argument('--use_reinforcement', action='store_true',
                       help='Enable reinforcement learning module.')
    parser.add_argument('--enable_rl_controller', action='store_true',
                       help='Enable the RL controller for hyperparameter control.')
    parser.add_argument('--use_moe', action='store_true',
                       help='Enable mixture-of-experts module.')
    parser.add_argument('--integration_method', type=str, default='serial',
                       choices=['serial', 'ensemble', 'dynamic'],
                       help='Module integration method.')

    # Reinforcement learning
    parser.add_argument('--rl_reward_type', type=str, default='performance_based',
                       choices=['performance_based', 'confidence_based', 'hybrid'],
                       help='Reward type.')
    parser.add_argument('--rl_exploration_epsilon', type=float, default=0.1,
                       help='Exploration probability (epsilon).')
    parser.add_argument('--rl_policy_lr', type=float, default=1e-5,
                       help='Policy network learning rate.')

    # Mixture of experts
    parser.add_argument('--moe_num_experts', type=int, default=8,
                       help='Number of experts.')
    parser.add_argument('--moe_top_k', type=int, default=2,
                       help='Top-K experts to route to.')

    # Early stopping
    parser.add_argument('--use_early_stopping', action='store_true',
                       help='Enable early stopping.')
    parser.add_argument('--early_stopping_patience', type=int, default=15,
                       help='Patience.')
    parser.add_argument('--early_stopping_min_delta', type=float, default=0.0001,
                       help='Minimum improvement threshold.')
    parser.add_argument('--early_stopping_monitor', type=str, default='val_f1',
                       choices=['val_loss', 'val_acc', 'val_f1', 'val_auc'],
                       help='Metric to monitor.')
    parser.add_argument('--early_stopping_mode', type=str, default='max',
                       choices=['min', 'max'],
                       help='Mode: "min" means lower is better; "max" means higher is better.')
    parser.add_argument('--restore_best_weights', action='store_true', default=True,
                       help='Restore best weights when early stopping triggers.')

    # Dropout
    parser.add_argument('--adaptive_dropout', action='store_true', default=True,
                       help='Enable adaptive dropout.')
    parser.add_argument('--dropout_schedule', type=str, default='adaptive',
                       choices=['linear', 'exponential', 'cosine', 'adaptive'],
                       help='Dropout schedule.')
    parser.add_argument('--input_dropout', type=float, default=0.2,
                       help='Input dropout rate.')
    parser.add_argument('--hidden_dropout', type=float, default=0.3,
                       help='Hidden-layer dropout rate.')
    parser.add_argument('--output_dropout', type=float, default=0.1,
                       help='Output dropout rate.')

    # Dual-branch fusion
    parser.add_argument('--branch_hidden_dim', type=int, default=256,
                       help='Hidden dimension for sequence/structure branches.')
    parser.add_argument('--fusion_hidden_dim', type=int, default=384,
                       help='Hidden dimension for the fusion layer.')
    parser.add_argument('--fusion_hidden_dim_candidates', type=int, nargs='+',
                       help='Candidate fusion hidden dimensions to compare.')
    parser.add_argument('--seq_transformer_layers', type=int, default=2,
                       help='Number of Transformer layers in the sequence branch.')
    parser.add_argument('--struct_transformer_layers', type=int, default=2,
                       help='Number of Transformer layers in the structure branch.')
    parser.add_argument('--cross_attention_heads', type=int, default=4,
                       help='Number of cross-modal attention heads.')
    parser.add_argument('--alignment_weight', type=float, default=0.1,
                       help='Sequence-structure alignment loss weight.')
    parser.add_argument('--contrastive_weight', type=float, default=0.05,
                       help='Contrastive loss weight for sequence representations.')
    parser.add_argument('--aux_cls_weight', type=float, default=0.5,
                       help='Auxiliary classifier loss weight.')
    parser.add_argument('--contrastive_temperature', type=float, default=0.07,
                       help='Temperature for contrastive loss.')
    parser.add_argument('--structure_warmup_epochs', type=int, default=3,
                       help='Warmup epochs training the structure branch only.')
    parser.add_argument('--full_finetune_epoch', type=int, default=10,
                       help='Epoch to start full finetuning (inclusive).')
    parser.add_argument('--lr_scale_seq', type=float, default=0.3,
                       help='Learning-rate scale factor for the sequence branch.')
    parser.add_argument('--lr_scale_struct', type=float, default=1.0,
                       help='Learning-rate scale factor for the structure branch.')
    parser.add_argument('--lr_scale_fusion', type=float, default=1.0,
                       help='Learning-rate scale factor for the fusion layer.')
    parser.add_argument('--contrastive_projection_dim', type=int, default=128,
                       help='Projection dimension for contrastive learning.')
    parser.add_argument('--use_attention_pooling', type=str, default=None,
                       help='Whether to enable attention pooling (true/false).')

    # Post-processing
    parser.add_argument('--optimize_threshold', action='store_true',
                       help='Automatically search the best decision threshold on the validation set.')
    parser.add_argument('--no_optimize_threshold', action='store_true',
                       help='Disable automatic threshold tuning.')
    parser.add_argument('--threshold_metric', type=str, default='mcc',
                       choices=['f1', 'mcc', 'balanced_accuracy'],
                       help='Metric used for threshold search.')
    parser.add_argument('--calibration_method', type=str, default='platt',
                       choices=['none', 'temperature', 'platt'],
                       help='Probability calibration method.')
    parser.add_argument('--use_small_demo_dataset', action='store_true',
                       help='Use the small demo dataset under phosphorylation_data_small_batch.')
    parser.add_argument('--max_train_samples', type=int, default=None,
                       help='Optional cap on the number of training samples to load (useful for smoke runs).')
    parser.add_argument('--max_test_samples', type=int, default=None,
                       help='Optional cap on the number of test samples to load (useful for smoke runs).')

    args = parser.parse_args()

    # Record argument defaults
    default_map = {}
    for action in parser._actions:
        if not action.dest or action.dest == argparse.SUPPRESS:
            continue
        default_map[action.dest] = parser.get_default(action.dest)

    # Determine which args were explicitly provided (different from defaults)
    specified_args = set()
    for dest, default_val in default_map.items():
        if not hasattr(args, dest):
            continue
        current_val = getattr(args, dest)
        if current_val != default_val:
            specified_args.add(dest)

    setattr(args, '_specified_args', specified_args)
    setattr(args, '_arg_defaults', default_map)

    return args


def main():
    """Main entry point."""
    # Parse CLI arguments
    args = parse_arguments()

    # Set random seed
    set_seed(args.seed)

    # Create config manager
    config_manager = ConfigManager(config_path=args.config_path, args=args)
    config = config_manager.get_config()

    def _sync_arg_config(attr_name):
        """Helper to keep argparse namespace and config dictionary in sync."""
        if not hasattr(args, attr_name):
            return
        if attr_name in specified_args:
            config[attr_name] = getattr(args, attr_name)
        elif attr_name in config:
            setattr(args, attr_name, config[attr_name])
        else:
            config[attr_name] = getattr(args, attr_name)

    # Override non-explicit CLI args from the config file
    specified_args = getattr(args, '_specified_args', set())
    for key, value in config.items():
        if not hasattr(args, key):
            continue
        if key in specified_args:
            continue
        # Only sync scalar/simple values to avoid overwriting complex structures
        if isinstance(value, (dict, list, tuple, set)):
            continue
        setattr(args, key, value)

    # Ensure CLI arguments properly override config
    # Handle core_model_type specially to ensure CLI has highest priority
    if 'core_model_type' in specified_args:
        config['core_model_type'] = args.core_model_type
        print(f"[INFO] Parameters core_model_type: {args.core_model_type}")

    if 'transformer_layers' in specified_args:
        config['transformer_layers'] = args.transformer_layers
        print(f"[INFO] Parameters transformer_layers: {args.transformer_layers}")

    if 'lstm_hidden_dim' in specified_args:
        config['lstm_hidden_dim'] = args.lstm_hidden_dim
        print(f"[INFO] Parameters lstm_hidden_dim: {args.lstm_hidden_dim}")

    if 'gpu_ids' in specified_args:
        config['gpu_ids'] = args.gpu_ids
    elif 'gpu_ids' in config:
        args.gpu_ids = config['gpu_ids']

    if 'seq_encoder_type' in specified_args:
        config['seq_encoder_type'] = args.seq_encoder_type

    if 'struct_encoder_type' in specified_args:
        config['struct_encoder_type'] = args.struct_encoder_type

    if 'branch_hidden_dim' in specified_args:
        config['branch_hidden_dim'] = args.branch_hidden_dim
    elif 'branch_hidden_dim' in config:
        args.branch_hidden_dim = config['branch_hidden_dim']
    else:
        config.setdefault('branch_hidden_dim', args.branch_hidden_dim)

    if 'fusion_hidden_dim' in specified_args:
        config['fusion_hidden_dim'] = args.fusion_hidden_dim
    elif 'fusion_hidden_dim' in config:
        args.fusion_hidden_dim = config['fusion_hidden_dim']
    else:
        config.setdefault('fusion_hidden_dim', args.fusion_hidden_dim)

    if 'fusion_hidden_dim_candidates' in config and 'fusion_hidden_dim_candidates' not in specified_args:
        setattr(args, 'fusion_hidden_dim_candidates', config['fusion_hidden_dim_candidates'])

    if 'window_size' in specified_args:
        config['window_size'] = args.window_size
    elif 'window_size' in config:
        args.window_size = config['window_size']
    else:
        config.setdefault('window_size', args.window_size)

    if 'local_window_size' in specified_args:
        config['local_window_size'] = args.local_window_size
    elif 'local_window_size' in config:
        args.local_window_size = config['local_window_size']
    else:
        config.setdefault('local_window_size', args.local_window_size)

    if 'window_size_candidates' in config and 'window_size_candidates' not in specified_args:
        setattr(args, 'window_size_candidates', config['window_size_candidates'])

    if 'local_window_size_candidates' in config and 'local_window_size_candidates' not in specified_args:
        setattr(args, 'local_window_size_candidates', config['local_window_size_candidates'])

    if 'protein_cache_dir' in specified_args:
        config['protein_cache_dir'] = args.protein_cache_dir
    elif 'protein_cache_dir' in config:
        args.protein_cache_dir = config['protein_cache_dir']
    elif args.protein_cache_dir is not None:
        config['protein_cache_dir'] = args.protein_cache_dir

    # Sync data paths
    if 'train_data_path' in specified_args:
        config['train_data_path'] = args.train_data_path
    elif 'train_data_path' in config:
        args.train_data_path = config['train_data_path']

    if 'test_data_path' in specified_args:
        config['test_data_path'] = args.test_data_path
    elif 'test_data_path' in config:
        args.test_data_path = config['test_data_path']

    if 'features_path' in specified_args:
        config['features_path'] = args.features_path
    elif 'features_path' in config:
        args.features_path = config['features_path']

    for nan_field in [
        'enable_nan_debugging',
        'nan_debug_targets',
        'nan_debug_frequency',
        'nan_debug_log_finite',
        'nan_debug_save_dir',
        'nan_debug_max_saved_tensors',
        'nan_debug_break_on_error',
        'nan_debug_check_batches',
        'nan_debug_batch_frequency',
        'nan_debug_max_tensors_per_call',
    ]:
        _sync_arg_config(nan_field)

    if isinstance(args.nan_debug_targets, str):
        args.nan_debug_targets = [args.nan_debug_targets]
    if isinstance(args.nan_debug_targets, tuple):
        args.nan_debug_targets = list(args.nan_debug_targets)
    if isinstance(config.get('nan_debug_targets'), str):
        config['nan_debug_targets'] = [config['nan_debug_targets']]
    if isinstance(config.get('nan_debug_targets'), tuple):
        config['nan_debug_targets'] = list(config['nan_debug_targets'])

    # Update advanced-module settings in config
    if args.use_reinforcement:
        config['use_reinforcement'] = True
        config['reinforcement_learning'].update({
            'reward_type': args.rl_reward_type,
            'exploration_epsilon': args.rl_exploration_epsilon,
            'policy_learning_rate': args.rl_policy_lr
        })
    
    # --- MODIFIED: Enable RL Controller ---
    if args.enable_rl_controller:
        config['enable_rl_controller'] = True
    # --------------------------------------

    if args.use_moe:
        config['use_moe'] = True
        if 'mixture_of_experts' not in config or not isinstance(config.get('mixture_of_experts'), dict):
            config['mixture_of_experts'] = {}
        config['mixture_of_experts'].update({
            'num_experts': args.moe_num_experts,
            'top_k': args.moe_top_k
        })

    config['integration_method'] = args.integration_method

    # Update early stopping config
    if args.use_early_stopping:
        config['use_early_stopping'] = True
        config['early_stopping_patience'] = args.early_stopping_patience
        config['early_stopping_min_delta'] = args.early_stopping_min_delta
        config['early_stopping_monitor'] = args.early_stopping_monitor
        config['early_stopping_mode'] = args.early_stopping_mode
        config['restore_best_weights'] = args.restore_best_weights

    # Update dropout config
    if args.adaptive_dropout:
        config['adaptive_dropout'] = True
        for key in ['dropout_schedule', 'input_dropout', 'hidden_dropout', 'output_dropout']:
            if key in specified_args:
                config[key] = getattr(args, key)
            elif key not in config:
                config[key] = getattr(args, key)

    if args.use_attention_pooling is not None:
        config['use_attention_pooling'] = (str(args.use_attention_pooling).lower() == 'true')

    # Threshold and calibration
    if args.no_optimize_threshold:
        config['optimize_threshold'] = False
    elif args.optimize_threshold:
        config['optimize_threshold'] = True
    else:
        config.setdefault('optimize_threshold', True)

    if args.threshold_metric:
        config['threshold_metric'] = args.threshold_metric

    if args.calibration_method:
        config['calibration_method'] = args.calibration_method

    target_ptm = str(getattr(args, 'target_ptm_type', config.get('target_ptm_type', 'phosphorylation'))).strip().lower()
    config['target_ptm_type'] = target_ptm
    setattr(args, 'target_ptm_type', target_ptm)

    # Small demo dataset configuration
    if args.use_small_demo_dataset:
        demo_root = Path(__file__).resolve().parent.parent / 'phosphorylation_data_small_batch'
        config['train_data_path'] = str(demo_root / 'train_data.csv')
        config['test_data_path'] = str(demo_root / 'test_data.csv')
        config['features_path'] = str(demo_root / 'features' / 'esm_features.h5')
        if args.output_dir == './acetylation_data_ptms_output':
            args.output_dir = './phosphorylation_small_output'
        config['use_optimized_loading'] = True
        print("Use Dataset:")
        print(f"  TrainingData: {config['train_data_path']}")
        print(f"  TestData: {config['test_data_path']}")
        print(f": {config['features_path']}")

    # Set data loading optimization options
    if args.disable_optimized_loading:
        config['use_optimized_loading'] = False
    else:
        config['use_optimized_loading'] = args.use_optimized_loading

    # Print configuration
    config_manager.print_config()

    fusion_candidates = getattr(args, 'fusion_hidden_dim_candidates', None)
    dims = []
    if fusion_candidates:
        dims = [int(val) for val in fusion_candidates]
    else:
        base_dim = config.get('fusion_hidden_dim', args.fusion_hidden_dim)
        if base_dim is not None:
            dims = [int(base_dim)]

    if not dims:
        dims = [384]

    unique_dims = []
    for dim in dims:
        if dim not in unique_dims:
            unique_dims.append(dim)
    dims = unique_dims

    window_candidates = getattr(args, 'window_size_candidates', None)
    local_candidates = getattr(args, 'local_window_size_candidates', None)

    if window_candidates:
        window_candidates = [int(v) for v in window_candidates]
    else:
        window_candidates = [int(config.get('window_size', args.window_size))]

    if local_candidates:
        local_candidates = [int(v) for v in local_candidates]
    else:
        local_candidates = [int(config.get('local_window_size', args.local_window_size))]

    def _build_window_pairs(global_list, local_list):
        if not global_list:
            return [(int(config.get('window_size', args.window_size)), int(config.get('local_window_size', args.local_window_size)))]
        if not local_list:
            return [(w, int(config.get('local_window_size', args.local_window_size))) for w in global_list]
        if len(global_list) == len(local_list):
            return list(zip(global_list, local_list))
        if len(local_list) == 1:
            return [(w, local_list[0]) for w in global_list]
        if len(global_list) == 1:
            return [(global_list[0], l) for l in local_list]
        pairs = []
        for w in global_list:
            for l in local_list:
                pairs.append((w, l))
        return pairs

    window_pairs = _build_window_pairs(window_candidates, local_candidates)

    multi_run = len(dims) > 1
    multi_window = len(window_pairs) > 1
    base_output_dir = Path(args.output_dir)
    if multi_run or multi_window:
        base_output_dir.mkdir(parents=True, exist_ok=True)

    shared_cache_dir = None
    if args.protein_cache_dir:
        shared_cache_dir = Path(args.protein_cache_dir)
    elif multi_run or multi_window:
        shared_cache_dir = base_output_dir / 'shared_protein_cache'

    if shared_cache_dir is not None:
        shared_cache_dir.mkdir(parents=True, exist_ok=True)
        shared_cache_dir_str = str(shared_cache_dir)
    else:
        shared_cache_dir_str = None

    print(f" fusion_hidden_dim Config: {dims}")
    print(f" Config: {window_pairs}")
    run_results = []
    for dim in dims:
        for window_size, local_window_size in window_pairs:
            print(f"\n=== Start fusion_hidden_dim={dim}, window_size={window_size}, local_window_size={local_window_size} Training ===")
            config_run = copy.deepcopy(config)
            args_run = copy.deepcopy(args)
            config_run['fusion_hidden_dim'] = dim
            args_run.fusion_hidden_dim = dim
            config_run['window_size'] = window_size
            config_run['local_window_size'] = local_window_size
            args_run.window_size = window_size
            args_run.local_window_size = local_window_size

            if multi_run or multi_window:
                run_output_dir = base_output_dir / f"fusion_dim_{dim}" / f"window_{window_size}_local_{local_window_size}"
                run_output_dir.mkdir(parents=True, exist_ok=True)
                args_run.output_dir = str(run_output_dir)
            config_run['output_dir'] = args_run.output_dir

            if shared_cache_dir_str is not None:
                config_run['protein_cache_dir'] = shared_cache_dir_str
                args_run.protein_cache_dir = shared_cache_dir_str
            else:
                run_cache_dir = Path(args_run.output_dir) / 'protein_cache'
                run_cache_dir.mkdir(parents=True, exist_ok=True)
                config_run['protein_cache_dir'] = str(run_cache_dir)
                args_run.protein_cache_dir = str(run_cache_dir)

            adjust_cross_attention_hyperparams(config_run)
            args_run.cross_attention_heads = config_run.get('cross_attention_heads')
            args_run.contrastive_projection_dim = config_run.get('contrastive_projection_dim')
            args_run.branch_hidden_dim = config_run.get('branch_hidden_dim')

            branch_dim_effective = config_run.get('branch_hidden_dim')
            per_head_dim = config_run.get('cross_attention_per_head_dim')
            per_head_dim_display = per_head_dim if per_head_dim is not None else 'N/A'
            print(
                ": branch_hidden_dim={} -> heads={}, per-head={}".format(
                    branch_dim_effective,
                    config_run.get('cross_attention_heads'),
                    per_head_dim_display,
                )
            )
            print(
                ": contrastive_projection_dim={}".format(
                    config_run.get('contrastive_projection_dim')
                )
            )

            trainer = EnhancedPTMsTrainer(config_run, args_run)
            success = trainer.run()
            metrics = trainer.last_test_metrics if success else None

            if isinstance(metrics, dict):
                metrics_serializable = {}
                for key, value in metrics.items():
                    if isinstance(value, (np.floating, np.integer)):
                        metrics_serializable[key] = float(value)
                    else:
                        metrics_serializable[key] = value
            else:
                metrics_serializable = metrics

            run_results.append({
                'fusion_hidden_dim': dim,
                'window_size': window_size,
                'local_window_size': local_window_size,
                'success': bool(success),
                'output_dir': args_run.output_dir,
                'test_metrics': metrics_serializable
            })

            if success:
                print(
                    f"✅ fusion_hidden_dim={dim}, window_size={window_size}, "
                    f"local_window_size={local_window_size} training completed. Output directory: {args_run.output_dir}"
                )
            else:
                print(
                    f"⚠️ fusion_hidden_dim={dim}, window_size={window_size}, "
                    f"local_window_size={local_window_size} training failed. Output directory: {args_run.output_dir}"
                )

    if multi_run or multi_window:
        summary = {
            'fusion_hidden_dim_candidates': dims,
            'window_size_candidates': window_candidates,
            'local_window_size_candidates': local_candidates,
            'runs': run_results
        }
        summary_path = base_output_dir / 'sweep_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\n📄 Saved sweep summary: {summary_path}")

    all_success = all(result['success'] for result in run_results)
    if all_success:
        if multi_run or multi_window:
            print("🎉 Sweep completed!")
        else:
            print("🎉 Training Completed!")
        return 0

    failed_runs = [
        {
            'fusion_hidden_dim': result['fusion_hidden_dim'],
            'window_size': result.get('window_size'),
            'local_window_size': result.get('local_window_size')
        }
        for result in run_results if not result['success']
    ]
    print(f"❌ Failed runs: {failed_runs}")
    return 1
