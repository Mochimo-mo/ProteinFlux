"""
Tensor statistics observer and GPU/utility helpers.

Extracted verbatim from ``utils.training_utils_enhanced`` to keep every module
under the 1500-line limit while preserving behaviour exactly.
"""

import time
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

# Import TensorBoard only when available to avoid dependency issues
HAS_TENSORBOARD = False
SummaryWriter = None


def _try_import_tensorboard():
    """Try importing TensorBoard; return False when unavailable."""
    global HAS_TENSORBOARD, SummaryWriter
    try:
        from torch.utils.tensorboard import SummaryWriter as TB_SummaryWriter
        HAS_TENSORBOARD = True
        SummaryWriter = TB_SummaryWriter
        return True
    except Exception as e:
        HAS_TENSORBOARD = False
        SummaryWriter = None
        return False


def check_gpu_memory():
    """Check current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return f"Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB"
    return "CUDA not available"


class TensorRangeObserver:
    """Collect tensor statistics to help locate NaN/Inf sources during training."""

    def __init__(self, model, logger, output_dir, config=None):
        self.logger = logger
        self.config = config or {}
        self.output_dir = Path(output_dir) if output_dir else Path.cwd()
        self.enabled = bool(self.config.get('enable_nan_debugging', False))
        self.global_step = 0
        self.context_stack = []
        self.handles = []
        self.module_counters = defaultdict(int)
        self.batch_counter = 0
        self.saved_tensor_count = 0

        # Early exit if disabled, but keep attributes callable.
        if not self.enabled or model is None:
            return

        self.frequency = max(1, int(self.config.get('nan_debug_frequency', 50)))
        self.log_finite = bool(self.config.get('nan_debug_log_finite', False))
        self.break_on_error = bool(self.config.get('nan_debug_break_on_error', False))
        self.save_on_issue = bool(self.config.get('nan_debug_save_tensors_on_anomaly', True))
        self.max_saved_tensors = max(0, int(self.config.get('nan_debug_max_saved_tensors', 10)))
        self.batch_check_enabled = bool(self.config.get('nan_debug_check_batches', False))
        self.batch_frequency = max(1, int(self.config.get('nan_debug_batch_frequency', 1)))
        self.max_records_per_call = max(0, int(self.config.get('nan_debug_max_tensors_per_call', 6)))

        self.targets = self._normalize_targets(self.config.get('nan_debug_targets'))
        self.watch_all = self.targets is None

        save_dir_cfg = self.config.get('nan_debug_save_dir')
        self.save_dir = Path(save_dir_cfg) if save_dir_cfg else (self.output_dir / 'nan_debug')
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.save_dir / 'nan_events.jsonl'

        self.logger.info(
            "NaN Enable: watch_all=%s, targets=%s, log_finite=%s, frequency=%s, save_dir=%s",
            self.watch_all,
            self.targets if not self.watch_all else 'ALL',
            self.log_finite,
            self.frequency,
            self.save_dir,
        )

        self._register_hooks(model)

    # ------------------------------------------------------------------
    # Public helper API
    # ------------------------------------------------------------------
    def update_global_step(self, step):
        if not self.enabled:
            return
        self.global_step = int(step)

    def push_context(self, **context):
        if not self.enabled:
            return
        merged = dict(context)
        merged.setdefault('global_step', self.global_step)
        self.context_stack.append(merged)

    def pop_context(self):
        if not self.enabled or not self.context_stack:
            return
        self.context_stack.pop()

    def inspect_batch(self, batch, *, phase, epoch=None, batch_idx=None, global_step=None):
        if not self.enabled or not self.batch_check_enabled:
            return

        self.batch_counter += 1
        if self.batch_counter % self.batch_frequency != 0:
            return

        context = {
            'phase': phase,
            'epoch': epoch,
            'batch_idx': batch_idx,
            'global_step': self.global_step if global_step is None else global_step,
            'scope': 'batch',
        }

        log_snapshot = self.log_finite and (self.batch_counter % self.frequency == 0)
        logged_snapshots = 0

        for tensor_index, (name, tensor) in enumerate(self._iter_named_tensors(batch)):
            stats = self._tensor_stats(tensor)
            if stats is None:
                continue

            stats.update({
                'module': name,
                'kind': 'batch_input',
                'tensor_index': tensor_index,
                'call_index': self.batch_counter,
            })

            snapshot_allowed = log_snapshot and (
                self.max_records_per_call <= 0 or logged_snapshots < self.max_records_per_call
            )

            logged = self._handle_stats(
                stats,
                context,
                tensor if (stats.get('has_nan') or stats.get('has_inf')) else None,
                log_snapshot=snapshot_allowed,
                anomaly_event='batch_anomaly',
            )

            if logged and not (stats.get('has_nan') or stats.get('has_inf')):
                logged_snapshots += 1

    def observe_tensor(
        self,
        name,
        tensor,
        *,
        phase=None,
        epoch=None,
        batch_idx=None,
        global_step=None,
        reason='value',
        log_snapshot=False,
    ):
        if not self.enabled:
            return

        stats = self._tensor_stats(tensor)
        if stats is None:
            return

        context = {
            'phase': phase,
            'epoch': epoch,
            'batch_idx': batch_idx,
            'global_step': self.global_step if global_step is None else global_step,
            'scope': 'observe_tensor',
            'module_name': name,
        }

        stats.update({
            'module': name,
            'kind': reason,
            'tensor_index': 0,
            'call_index': None,
        })

        self._handle_stats(
            stats,
            context,
            tensor if (stats.get('has_nan') or stats.get('has_inf')) else None,
            log_snapshot=log_snapshot,
        )

    def observe_scalar(
        self,
        name,
        value,
        *,
        phase=None,
        epoch=None,
        batch_idx=None,
        global_step=None,
    ):
        if not self.enabled:
            return

        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return
            scalar = float(value.detach().cpu().item())
        else:
            try:
                scalar = float(value)
            except (TypeError, ValueError):
                return

        stats = {
            'module': name,
            'kind': 'scalar',
            'tensor_index': 0,
            'call_index': None,
            'dtype': 'float',
            'shape': [],
            'numel': 1,
            'min': scalar,
            'max': scalar,
            'mean': scalar,
            'std': 0.0,
            'abs_max': abs(scalar),
            'has_nan': math.isnan(scalar),
            'has_inf': math.isinf(scalar),
            'device': 'cpu',
            'requires_grad': False,
        }

        context = {
            'phase': phase,
            'epoch': epoch,
            'batch_idx': batch_idx,
            'global_step': self.global_step if global_step is None else global_step,
            'scope': 'scalar',
            'module_name': name,
        }

        self._handle_stats(
            stats,
            context,
            tensor=None,
            log_snapshot=False,
            anomaly_event='scalar_anomaly',
        )

    def close(self):
        if not self.handles:
            return
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                continue
        self.handles.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _normalize_targets(self, targets):
        if targets is None:
            return []
        if isinstance(targets, str):
            text = targets.strip()
            if not text:
                return []
            if text.lower() in {'*', 'all', 'any'}:
                return None
            return [text.lower()]
        normalized = []
        watch_all = False
        for item in targets if isinstance(targets, (list, tuple, set)) else [targets]:
            if item is None:
                continue
            text = str(item).strip()
            if not text:
                continue
            if text.lower() in {'*', 'all', 'any'}:
                watch_all = True
            else:
                normalized.append(text.lower())
        if watch_all:
            return None
        return normalized

    def _register_hooks(self, model):
        for name, module in model.named_modules():
            module_name = name or module.__class__.__name__
            if not self._should_watch(module_name, module):
                continue
            try:
                handle = module.register_forward_hook(self._make_hook(module_name))
                self.handles.append(handle)
            except Exception as exc:
                self.logger.warning(" NaN Failed: module=%s, error=%s", module_name, exc)

        if not self.handles:
            self.logger.warning("NaN, nan_debug_targetsConfig")

    def _should_watch(self, module_name, module):
        if self.watch_all:
            return True
        if not self.targets:
            # Default to watching only the final model output.
            return module_name in {'model', module.__class__.__name__}

        label = module_name.lower()
        class_name = module.__class__.__name__.lower()
        for target in self.targets:
            if target in label or target in class_name:
                return True
        return False

    def _make_hook(self, module_name):
        def hook(module, inputs, output):
            if not self.enabled:
                return

            call_index = self.module_counters[module_name] + 1
            self.module_counters[module_name] = call_index

            context = dict(self._current_context())
            context.setdefault('scope', 'forward_hook')
            context['module_name'] = module_name
            context['call_index'] = call_index

            log_snapshot = self.log_finite and (call_index % self.frequency == 0)
            logged_snapshots = 0

            for tensor_index, tensor in enumerate(self._iter_tensors(inputs)):
                stats = self._tensor_stats(tensor)
                if stats is None:
                    continue
                stats.update({
                    'module': module_name,
                    'kind': 'input',
                    'tensor_index': tensor_index,
                    'call_index': call_index,
                })
                snapshot_allowed = log_snapshot and (
                    self.max_records_per_call <= 0 or logged_snapshots < self.max_records_per_call
                )
                logged = self._handle_stats(
                    stats,
                    context,
                    tensor if (stats.get('has_nan') or stats.get('has_inf')) else None,
                    log_snapshot=snapshot_allowed,
                )
                if logged and not (stats.get('has_nan') or stats.get('has_inf')):
                    logged_snapshots += 1

            for tensor_index, tensor in enumerate(self._iter_tensors(output)):
                stats = self._tensor_stats(tensor)
                if stats is None:
                    continue
                stats.update({
                    'module': module_name,
                    'kind': 'output',
                    'tensor_index': tensor_index,
                    'call_index': call_index,
                })
                snapshot_allowed = log_snapshot and (
                    self.max_records_per_call <= 0 or logged_snapshots < self.max_records_per_call
                )
                logged = self._handle_stats(
                    stats,
                    context,
                    tensor if (stats.get('has_nan') or stats.get('has_inf')) else None,
                    log_snapshot=snapshot_allowed,
                )
                if logged and not (stats.get('has_nan') or stats.get('has_inf')):
                    logged_snapshots += 1

        return hook

    def _current_context(self):
        if self.context_stack:
            return self.context_stack[-1]
        return {'global_step': self.global_step}

    def _iter_tensors(self, value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from self._iter_tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from self._iter_tensors(item)

    def _iter_named_tensors(self, value, prefix=None):
        if isinstance(value, torch.Tensor):
            yield prefix or 'tensor', value
        elif isinstance(value, dict):
            for key, item in value.items():
                new_prefix = f"{prefix}.{key}" if prefix else str(key)
                yield from self._iter_named_tensors(item, new_prefix)
        elif isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                new_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                yield from self._iter_named_tensors(item, new_prefix)

    def _tensor_stats(self, tensor):
        if not isinstance(tensor, torch.Tensor):
            return None

        with torch.no_grad():
            data = tensor.detach()

            is_nested = bool(getattr(data, "is_nested", False))
            if is_nested:
                try:
                    # Attempt to convert to padded tensor for stats
                    # Use 0.0 as padding value which is standard for stats
                    padded_data = data.to_padded_tensor(0.0)
                    
                    # Recursively call _tensor_stats on the padded version
                    # But mark it as nested in the result
                    nested_stats = self._tensor_stats(padded_data)
                    if nested_stats:
                        nested_stats['is_nested'] = True
                        nested_stats['notes'] = 'nested_tensor_converted_to_padded'
                        return nested_stats
                        
                except Exception as exc:
                    self.logger.warning(
                        "NaN: NestedTensor (%s), ",
                        exc,
                    )
                    return {
                        'dtype': str(data.dtype),
                        'shape': None, # Shape might be ragged
                        'numel': None,
                        'device': str(data.device),
                        'requires_grad': bool(tensor.requires_grad),
                        'has_nan': False, # Cannot determine easily without conversion
                        'has_inf': False,
                        'min': None,
                        'max': None,
                        'mean': None,
                        'std': None,
                        'abs_max': None,
                        'notes': 'nested_tensor_conversion_failed',
                    }

            stats = {
                'dtype': str(data.dtype),
                'shape': list(data.shape),
                'numel': int(data.numel()),
                'device': str(data.device),
                'requires_grad': bool(tensor.requires_grad),
                'is_nested': is_nested,
            }

            if data.numel() == 0:
                stats.update({
                    'has_nan': False,
                    'has_inf': False,
                    'min': None,
                    'max': None,
                    'mean': None,
                    'std': None,
                    'abs_max': None,
                })
                return stats

            try:
                if data.is_floating_point() or data.dtype in {torch.float16, torch.bfloat16}:
                    has_nan = bool(torch.isnan(data).any().item())
                    has_inf = bool(torch.isinf(data).any().item())
                    finite_mask = torch.isfinite(data)
                    if finite_mask.any():
                        finite_values = data[finite_mask].float()
                        stats['min'] = float(finite_values.min().item())
                        stats['max'] = float(finite_values.max().item())
                        stats['mean'] = float(finite_values.mean().item())
                        stats['abs_max'] = float(torch.max(torch.abs(finite_values)).item())
                        if finite_values.numel() > 1:
                            stats['std'] = float(finite_values.std(unbiased=False).item())
                        else:
                            stats['std'] = 0.0
                    else:
                        stats['min'] = stats['max'] = stats['mean'] = stats['std'] = stats['abs_max'] = None
                    stats['has_nan'] = has_nan
                    stats['has_inf'] = has_inf
                else:
                    data_fp = data.float()
                    stats['min'] = float(data_fp.min().item())
                    stats['max'] = float(data_fp.max().item())
                    stats['mean'] = float(data_fp.mean().item())
                    stats['abs_max'] = float(torch.max(torch.abs(data_fp)).item())
                    if data_fp.numel() > 1:
                        stats['std'] = float(data_fp.std(unbiased=False).item())
                    else:
                        stats['std'] = 0.0
                    stats['has_nan'] = False
                    stats['has_inf'] = False
            except Exception as exc:
                stats.update({
                    'has_nan': False,
                    'has_inf': False,
                    'min': None,
                    'max': None,
                    'mean': None,
                    'std': None,
                    'abs_max': None,
                    'error': str(exc),
                })

            return stats

    def _handle_stats(self, stats, context, tensor, log_snapshot, *, anomaly_event='anomaly', snapshot_event='snapshot'):
        logged = False
        has_nan = bool(stats.get('has_nan'))
        has_inf = bool(stats.get('has_inf'))

        if has_nan or has_inf:
            self._emit_event(stats, context, anomaly_event, tensor=tensor)
            logged = True
        elif log_snapshot and self.log_finite:
            self._emit_event(stats, context, snapshot_event, tensor=None)
            logged = True

        return logged

    def _emit_event(self, stats, context, event_type, tensor=None):
        event = {
            'event_type': event_type,
            'timestamp': time.time(),
            'module': stats.get('module'),
            'kind': stats.get('kind'),
            'tensor_index': stats.get('tensor_index'),
            'call_index': stats.get('call_index'),
            'shape': stats.get('shape'),
            'dtype': stats.get('dtype'),
            'numel': stats.get('numel'),
            'min': stats.get('min'),
            'max': stats.get('max'),
            'mean': stats.get('mean'),
            'std': stats.get('std'),
            'abs_max': stats.get('abs_max'),
            'has_nan': stats.get('has_nan'),
            'has_inf': stats.get('has_inf'),
            'device': stats.get('device'),
            'requires_grad': stats.get('requires_grad'),
            'context': context,
        }

        message = (
            f"[NaN Debug][{event_type.upper()}] module={event['module']} kind={event['kind']} "
            f"shape={event['shape']} dtype={event['dtype']} min={event['min']} max={event['max']} "
            f"mean={event['mean']} std={event['std']} abs_max={event['abs_max']} "
            f"context=({self._format_context(context)})"
        )

        if str(event_type).lower().endswith('anomaly'):
            self.logger.error(message)
        else:
            self.logger.info(message)

        if tensor is not None and self.save_on_issue and self.saved_tensor_count < self.max_saved_tensors:
            try:
                file_name = self._build_tensor_filename(event)
                file_path = self.save_dir / file_name
                torch.save(tensor.detach().cpu(), file_path)
                event['tensor_path'] = str(file_path)
                self.saved_tensor_count += 1
            except Exception as exc:
                self.logger.warning("SaveNaN Failed: %s", exc)

        try:
            with open(self.events_path, 'a', encoding='utf-8') as fp:
                fp.write(json.dumps(self._to_serializable(event), ensure_ascii=False) + '\n')
        except Exception as exc:
            self.logger.warning(" NaN Failed: %s", exc)

        if str(event_type).lower().endswith('anomaly') and self.break_on_error:
            raise RuntimeError(message)

    def _format_context(self, context):
        keys = ['phase', 'epoch', 'batch_idx', 'global_step', 'call_index', 'scope', 'module_name']
        parts = []
        for key in keys:
            value = context.get(key)
            if value is not None:
                parts.append(f"{key}={value}")
        return ', '.join(parts)

    def _build_tensor_filename(self, event):
        module = str(event.get('module') or 'tensor').replace('.', '_')
        kind = str(event.get('kind') or 'value')
        call_index = event.get('call_index')
        tensor_index = event.get('tensor_index')
        global_step = event.get('context', {}).get('global_step', 'na')
        phase = event.get('context', {}).get('phase', 'unknown')
        return f"{phase}_step{global_step}_call{call_index}_idx{tensor_index}_{module}_{kind}.pt"

    def _to_serializable(self, event):
        def convert(value):
            if isinstance(value, (int, float, str)) or value is None:
                return value
            if isinstance(value, (np.integer, np.floating)):
                return float(value)
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            if isinstance(value, (list, tuple)):
                return [convert(v) for v in value]
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            try:
                return float(value)
            except Exception:
                return str(value)

        return convert(event)
