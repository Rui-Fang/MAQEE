import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from loguru import logger
import numpy as np
import torch


try:
    import matplotlib.pyplot as plt  # type: ignore

    _HAS_PLT = True
except Exception:
    _HAS_PLT = False


@dataclass
class _HistState:
    float_bins: int
    bin_edges: Optional[np.ndarray] = None  # fixed per module once established
    pre_counts: Optional[np.ndarray] = None

    n_levels: Optional[int] = None
    code_counts: Optional[np.ndarray] = None


class QuantHistogramCollector:
    """Collect activation and code histograms for ERQ and RepQ quantizers."""

    def __init__(
        self,
        max_batches: int = 64,
        sample_rate: float = 0.25,
        float_bins: int = 128,
        group_mode: str = "early_full",
    ):
        self.enabled: bool = True
        self.max_batches = max_batches
        self.sample_rate = sample_rate
        self.float_bins = float_bins
        if group_mode not in {"early_full", "exit_head"}:
            raise ValueError(f"Unsupported group_mode: {group_mode}. Expected 'early_full' or 'exit_head'.")
        self.group_mode = group_mode
        self.batch_count = 0
        self._current_batch_id: Optional[int] = None
        self._current_batch_size: Optional[int] = None

        self._states: Dict[str, _HistState] = {}
        # temporary cache from pre-hook: module_id -> sampled tensor (1D torch.Tensor)
        self._pre_cache: Dict[int, torch.Tensor] = {}

        # pending records per batch: batch_id -> list of (key, qtype, qparams, x_sample)
        self._pending: Dict[int, List[Tuple[str, str, Tuple[torch.Tensor, ...], torch.Tensor]]] = {}

        self._handles: List[torch.utils.hooks.RemovableHandle] = []

        self._attached_quantizers: int = 0

        self._warned_missing_scores: bool = False
        self._warned_missing_exit_layers: bool = False
        self._warned_non_batched_activation: bool = False

    def _get_or_create_state(self, key: str, n_levels: Optional[int]) -> _HistState:
        st = self._states.get(key)
        if st is None:
            st = _HistState(float_bins=self.float_bins)
            if n_levels is not None:
                st.n_levels = int(n_levels)
                st.code_counts = np.zeros(st.n_levels, dtype=np.int64)
            self._states[key] = st
        else:
            if st.n_levels is None and n_levels is not None:
                st.n_levels = int(n_levels)
                st.code_counts = np.zeros(st.n_levels, dtype=np.int64)
        return st

    @staticmethod
    def _torch_to_numpy_1d(x: torch.Tensor) -> np.ndarray:
        if x.is_cuda:
            x = x.cpu()
        return x.detach().float().reshape(-1).float().numpy()

    @staticmethod
    def _select_and_flatten(x_sample: torch.Tensor, mask_1d: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Select samples by a 1D mask and flatten to 1D.

        x_sample can be either:
        - [K] flattened sample (no per-sample mapping)
        - [B, K] sampled values per sample
        """
        if not isinstance(x_sample, torch.Tensor):
            return None
        if x_sample.numel() == 0:
            return None
        if mask_1d is None:
            return x_sample.reshape(-1)
        if x_sample.dim() == 1:
            return x_sample.reshape(-1)
        if x_sample.dim() != 2:
            return x_sample.reshape(-1)
        if mask_1d.numel() != x_sample.size(0):
            return None
        sel = x_sample[mask_1d]
        if sel.numel() == 0:
            return None
        return sel.reshape(-1)

    def _update_pre_float(self, key: str, x_sample_1d: torch.Tensor, qtype: str, qparams: Tuple[torch.Tensor, ...]):
        st = self._get_or_create_state(key, n_levels=None)

        if st.bin_edges is None:
            if qtype == "uniform":
                delta, zero_point, n_levels = qparams
                if isinstance(delta, torch.Tensor):
                    delta_v = float(delta.mean().item())
                else:
                    delta_v = float(delta)
                if isinstance(zero_point, torch.Tensor):
                    zp_v = float(zero_point.mean().item())
                else:
                    zp_v = float(zero_point)
                if isinstance(n_levels, torch.Tensor):
                    nl = int(n_levels.item())
                else:
                    nl = int(n_levels)
                min_val = -zp_v * delta_v
                max_val = (nl - 1 - zp_v) * delta_v
                if not math.isfinite(min_val) or not math.isfinite(max_val) or abs(max_val - min_val) < 1e-12:
                    min_val, max_val = -1.0, 1.0
                st.bin_edges = np.linspace(min_val, max_val, num=st.float_bins + 1, dtype=np.float32)
            elif qtype == "logsqrt2":
                delta, n_levels = qparams
                if isinstance(delta, torch.Tensor):
                    delta_v = float(delta.item())
                else:
                    delta_v = float(delta)
                st.bin_edges = np.linspace(-delta_v, delta_v, num=st.float_bins + 1, dtype=np.float32)
            elif qtype == "auto":
                min_val, max_val = qparams
                min_v = float(min_val) if not isinstance(min_val, torch.Tensor) else float(min_val.item())
                max_v = float(max_val) if not isinstance(max_val, torch.Tensor) else float(max_val.item())
                if not math.isfinite(min_v) or not math.isfinite(max_v) or abs(max_v - min_v) < 1e-12:
                    min_v, max_v = -1.0, 1.0
                st.bin_edges = np.linspace(min_v, max_v, num=st.float_bins + 1, dtype=np.float32)
            else:
                st.bin_edges = np.linspace(-1.0, 1.0, num=st.float_bins + 1, dtype=np.float32)

        x_np = self._torch_to_numpy_1d(x_sample_1d)
        x_np = np.clip(x_np, st.bin_edges[0], st.bin_edges[-1])
        counts, _ = np.histogram(x_np, bins=st.bin_edges)
        if st.pre_counts is None:
            st.pre_counts = counts.astype(np.int64)
        else:
            st.pre_counts += counts.astype(np.int64)

    def _update_post_code(self, key: str, x_sample_1d: torch.Tensor, qtype: str, qparams: Tuple[torch.Tensor, ...]):
        if qtype == "uniform":
            delta, zero_point, n_levels = qparams
            # Reduce potentially per-channel params to scalar to match flattened sampling
            delta_v = float(torch.as_tensor(delta, dtype=torch.float32).mean().item())
            zp_v = float(torch.as_tensor(zero_point, dtype=torch.float32).mean().item())
            n_levels_i = int(n_levels.item()) if isinstance(n_levels, torch.Tensor) else int(n_levels)
            delta = torch.tensor(delta_v, dtype=torch.float32, device=x_sample_1d.device)
            zero_point = torch.tensor(zp_v, dtype=torch.float32, device=x_sample_1d.device)
            x_code = torch.round(x_sample_1d / (delta + 1e-12)) + zero_point
            x_code = torch.clamp(x_code, 0, n_levels_i - 1).to(torch.int64)
            code_counts = torch.bincount(x_code.reshape(-1).cpu(), minlength=n_levels_i).float().numpy()
            st = self._get_or_create_state(key, n_levels=n_levels_i)
            st.code_counts += code_counts.astype(np.int64)
        elif qtype == "logsqrt2":
            delta, n_levels = qparams
            delta_v = float(torch.as_tensor(delta, dtype=torch.float32).mean().item())
            delta = torch.tensor(delta_v, dtype=torch.float32, device=x_sample_1d.device)
            n_levels_i = int(n_levels.item()) if isinstance(n_levels, torch.Tensor) else int(n_levels)
            sqrt2 = torch.tensor(math.sqrt(2.0), device=x_sample_1d.device, dtype=torch.float32)
            min_repr = delta / (sqrt2 ** (n_levels_i - 1))
            x_abs = torch.clamp(torch.abs(x_sample_1d), min=min_repr + 1e-12)
            levels = torch.round(-2.0 * torch.log2(x_abs / (delta + 1e-12)))
            levels = torch.clamp(levels, 0, n_levels_i - 1).to(torch.int64)
            code_counts = torch.bincount(levels.reshape(-1).cpu(), minlength=n_levels_i).float().numpy()
            st = self._get_or_create_state(key, n_levels=n_levels_i)
            st.code_counts += code_counts.astype(np.int64)

    def _make_pre_hook(self, key: str):
        def _pre(module, inputs):
            if not self.enabled:
                return
            if self.batch_count > self.max_batches:
                return
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return
            x = x.detach()

            # Keep per-sample structure only when the leading dim matches the model input batch size.
            # Some internal tensors can be [N, C] where N is tokens, not batch.
            if (
                x.dim() >= 2
                and self._current_batch_size is not None
                and int(x.size(0)) == int(self._current_batch_size)
            ):
                bsz = int(self._current_batch_size)
                flat2 = x.reshape(bsz, -1)
                per_numel = int(flat2.size(1))
                if per_numel == 0:
                    return
                sample_n = int(max(1, per_numel * self.sample_rate))
                cap_per = max(1, 200_000 // max(1, bsz))
                sample_n = min(sample_n, cap_per)
                if sample_n < per_numel:
                    idx = torch.randint(0, per_numel, (bsz, sample_n), device=flat2.device)
                    sample = flat2.gather(1, idx)
                else:
                    sample = flat2
                self._pre_cache[id(module)] = sample
                return

            if self.group_mode == "exit_head" and not self._warned_non_batched_activation:
                logger.warning(
                    "QuantHistogramCollector(group_mode='exit_head'): activation tensor is not batched as [B,...] "
                    "(x.shape={}, expected_batch={}). Will collect only base histograms for such modules.",
                    str(tuple(x.shape)),
                    str(self._current_batch_size),
                )
                self._warned_non_batched_activation = True

            flat = x.reshape(-1)
            numel = int(flat.numel())
            if numel == 0:
                return
            sample_n = int(max(1, numel * self.sample_rate))
            sample_n = min(sample_n, 200_000)
            if sample_n < numel:
                idx = torch.randint(0, numel, (sample_n,), device=flat.device)
                sample = flat.index_select(0, idx)
            else:
                sample = flat
            self._pre_cache[id(module)] = sample

        return _pre

    def _make_post_hook_uniform(self, key: str):
        def _post(module, inputs, output):
            if not self.enabled or self.batch_count > self.max_batches:
                return
            inited = getattr(module, "inited", True)
            if isinstance(inited, torch.Tensor):
                inited = bool(inited.item())
            if not bool(inited):
                return
            delta = getattr(module, "delta", torch.tensor(1.0))
            zero_point = getattr(module, "zero_point", torch.tensor(0.0))
            n_levels = getattr(module, "n_levels", torch.tensor(256))
            x_sample = self._pre_cache.pop(id(module), None)
            if x_sample is None:
                return
            bid = self._current_batch_id
            if bid is None:
                return
            recs = self._pending.setdefault(bid, [])
            recs.append((key, "uniform", (delta, zero_point, n_levels), x_sample))

        return _post

    def _make_post_hook_logsqrt2(self, key: str):
        def _post(module, inputs, output):
            if not self.enabled or self.batch_count > self.max_batches:
                return
            inited = getattr(module, "inited", True)
            if isinstance(inited, torch.Tensor):
                inited = bool(inited.item())
            if not bool(inited):
                return
            delta = getattr(module, "delta", torch.tensor(1.0))
            n_levels = getattr(module, "n_levels", torch.tensor(256))
            x_sample = self._pre_cache.pop(id(module), None)
            if x_sample is None:
                return
            bid = self._current_batch_id
            if bid is None:
                return
            recs = self._pending.setdefault(bid, [])
            recs.append((key, "logsqrt2", (delta, n_levels), x_sample))

        return _post

    def _register_on_quantizer(self, model: torch.nn.Module, name: str, module: torch.nn.Module):
        suffix = name.rsplit(".", 1)[-1]
        if suffix not in {
            "input_quantizer",
            "quantizer_A",
            "quantizer_B",
        }:
            return
        cls_name = module.__class__.__name__
        if cls_name in {"UniformQuantizer", "UniformQuantizerRepq"}:
            tag = name.replace(".", "_")
            pre_h = module.register_forward_pre_hook(self._make_pre_hook(tag), with_kwargs=False)
            post_h = module.register_forward_hook(self._make_post_hook_uniform(tag), with_kwargs=False)
            self._handles.extend([pre_h, post_h])
            self._attached_quantizers += 1
            logger.debug(f"Attached hooks to {name} ({cls_name})")
        elif cls_name in {"LogSqrt2Quantizer", "LogSqrt2QuantizerRepq"}:
            tag = name.replace(".", "_")
            pre_h = module.register_forward_pre_hook(self._make_pre_hook(tag), with_kwargs=False)
            post_h = module.register_forward_hook(self._make_post_hook_logsqrt2(tag), with_kwargs=False)
            self._handles.extend([pre_h, post_h])
            self._attached_quantizers += 1
            logger.debug(f"Attached hooks to {name} ({cls_name})")
        else:
            return

    def _make_model_batch_counter_hook(self):
        def _pre(module, inputs):
            if not self.enabled:
                return
            self.batch_count += 1
            self._current_batch_id = self.batch_count
            self._current_batch_size = None
            if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].dim() >= 1:
                try:
                    self._current_batch_size = int(inputs[0].size(0))
                except Exception:
                    self._current_batch_size = None

        return _pre

    def _extract_exit_layer(self, output: Any) -> Optional[int]:
        if hasattr(output, "exit_layer"):
            v = output.exit_layer  # type: ignore[attr-defined]
            return int(v) if isinstance(v, int) else int(v.item())
        if isinstance(output, dict) and "exit_layer" in output:
            v = output["exit_layer"]
            return int(v) if isinstance(v, int) else int(v.item())
        return None

    def _extract_scores(self, output: Any) -> Optional[Tuple[Optional[torch.Tensor], List[torch.Tensor]]]:
        """Extract (original_score, highway_scores) from model output if present."""
        exit_outputs = getattr(output, "exit_outputs", None)
        if exit_outputs is not None and hasattr(exit_outputs, "all_scores"):
            all_scores = getattr(exit_outputs, "all_scores")
            if isinstance(all_scores, (tuple, list)):
                return None, list(all_scores)
        if isinstance(output, dict) and "scores" in output:
            return output["scores"]  # type: ignore[return-value]
        if isinstance(output, (tuple, list)) and len(output) >= 2:
            cand = output[-2]
            if isinstance(cand, tuple) and len(cand) == 2 and isinstance(cand[1], list):
                return cand  # type: ignore[return-value]
        return None

    def _get_exit_head_idx_per_sample(self, module: torch.nn.Module, output: Any) -> Optional[torch.Tensor]:
        """Return per-sample exit head index [B] in 0..H where H means no early exit.

        This is a simulated per-sample decision using scores+thresholds:
        - exit at earliest head where score >= threshold (per-sample)
        - if never exits, index = H
        """
        scores = self._extract_scores(output)
        if scores is None:
            return None

        _, highway_scores = scores
        if not highway_scores:
            return None

        root = module.main_model
        encoder = getattr(root, "encoder", None)
        thr_list: Optional[List[float]] = None
        try:
            if hasattr(module, "exit_threshold"):
                thr = getattr(module, "exit_threshold")
                if isinstance(thr, torch.Tensor):
                    thr_list = [float(x) for x in thr.detach().cpu().flatten().tolist()]
                elif isinstance(thr, (list, tuple)):
                    thr_list = [float(x) for x in thr]
                elif thr is not None:
                    thr_list = [float(thr)] * len(highway_scores)
            elif encoder is not None and hasattr(encoder, "early_exit_threshold"):
                thr = getattr(encoder, "early_exit_threshold")
                if isinstance(thr, torch.Tensor):
                    thr_list = [float(x) for x in thr.detach().cpu().flatten().tolist()]
                elif isinstance(thr, (list, tuple)):
                    thr_list = [float(x) for x in thr]
                elif thr is not None:
                    thr_list = [float(thr)] * len(highway_scores)
        except Exception:
            thr_list = None

        if not thr_list:
            return None

        n = min(len(highway_scores), len(thr_list))
        first = highway_scores[0]
        if not isinstance(first, torch.Tensor):
            return None

        s0 = first
        if s0.dim() == 0:
            return None
        bsz = int(s0.shape[0])
        idx = torch.full((bsz,), n, device=s0.device, dtype=torch.long)
        decided = torch.zeros((bsz,), device=s0.device, dtype=torch.bool)
        for j in range(n):
            sj = highway_scores[j]
            if not isinstance(sj, torch.Tensor):
                continue
            sj = sj.reshape(-1)
            if sj.numel() != bsz:
                continue
            exit_now = (sj >= float(thr_list[j])) & (~decided)
            idx[exit_now] = int(j)
            decided |= exit_now
        return idx

    def _decide_early_by_scores(self, module: torch.nn.Module, output: Any) -> Tuple[bool, Optional[int]]:
        """Decide early/full and earliest exit layer using output.scores and encoder thresholds.

        Returns: (is_early, earliest_exit_layer_1_based | None)
        """
        scores = self._extract_scores(output)
        if scores is None:
            return False, None

        _, highway_scores = scores
        root = module.main_model
        encoder = getattr(root, "encoder", None)
        if hasattr(module, "sorted_exit_layers"):
            sorted_exit_layers: List[int] = list(module.sorted_exit_layers)
        elif encoder is not None and hasattr(encoder, "position_exits"):
            sorted_exit_layers = sorted(list(encoder.position_exits.keys()))  # type: ignore[arg-type]
        else:
            sorted_exit_layers = list(range(len(highway_scores)))

        thr_list: Optional[List[float]] = None
        try:
            if hasattr(module, "exit_threshold"):
                thr = getattr(module, "exit_threshold")
                if isinstance(thr, torch.Tensor):
                    thr_list = [float(x) for x in thr.detach().cpu().flatten().tolist()]
                elif isinstance(thr, (list, tuple)):
                    thr_list = [float(x) for x in thr]
                elif thr is not None:
                    thr_list = [float(thr)] * len(highway_scores)
            elif encoder is not None and hasattr(encoder, "early_exit_threshold"):
                thr = getattr(encoder, "early_exit_threshold")
                if isinstance(thr, torch.Tensor):
                    thr_list = [float(x) for x in thr.detach().cpu().flatten().tolist()]
                elif isinstance(thr, (list, tuple)):
                    thr_list = [float(x) for x in thr]
                elif thr is not None:
                    thr_list = [float(thr)] * len(highway_scores)
        except Exception:
            thr_list = None

        if not thr_list:
            return False, None

        n = min(len(highway_scores), len(thr_list), len(sorted_exit_layers))
        earliest_layer_1b: Optional[int] = None
        for j in range(n):
            sj = highway_scores[j]
            if not isinstance(sj, torch.Tensor):
                continue
            flag = sj >= float(thr_list[j])
            if bool(flag.all().item()):
                # encoder.position_exits keys are already 1-based layer indices
                earliest_layer_1b = int(sorted_exit_layers[j])
                break

        return (earliest_layer_1b is not None), earliest_layer_1b

    def _get_num_layers(self, module: torch.nn.Module) -> Optional[int]:
        try:
            if hasattr(module, "num_layers"):
                return int(module.num_layers)
            if hasattr(module, "num_hidden_layers"):
                return int(module.num_hidden_layers)

            root = module.main_model
            enc = getattr(root, "encoder", None)
            if enc is not None:
                if hasattr(enc, "config") and hasattr(enc.config, "num_hidden_layers"):
                    return int(enc.config.num_hidden_layers)
                if hasattr(enc, "num_layers"):
                    return int(enc.num_layers)
                if hasattr(enc, "num_hidden_layers"):
                    return int(enc.num_hidden_layers)
                for attr in ("layer", "layers", "blocks", "block"):
                    seq = getattr(enc, attr, None)
                    if seq is not None and hasattr(seq, "__len__"):
                        return int(len(seq))
        except Exception:
            return None
        return None

    def _make_model_post_hook(self):
        def _post(module, inputs, output):
            bid = self._current_batch_id
            if bid is None:
                return
            records = self._pending.pop(bid, [])
            if self.group_mode == "exit_head":
                exit_head_idx_per_sample = self._get_exit_head_idx_per_sample(module, output)

                root = module.main_model
                encoder = getattr(root, "encoder", None)
                if hasattr(module, "sorted_exit_layers"):
                    sorted_exit_layers: List[int] = list(module.sorted_exit_layers)
                elif hasattr(module, "position_exits"):
                    sorted_exit_layers = sorted(list(getattr(module, "position_exits").keys()))  # type: ignore[arg-type]
                elif encoder is not None and hasattr(encoder, "position_exits"):
                    sorted_exit_layers = sorted(list(encoder.position_exits.keys()))  # type: ignore[arg-type]
                else:
                    sorted_exit_layers = []

                # Convert one-based exit positions to zero-based block indices.
                if sorted_exit_layers and min(sorted_exit_layers) >= 1:
                    exit_layers_0b = [int(layer) - 1 for layer in sorted_exit_layers]
                else:
                    exit_layers_0b = [int(layer) for layer in sorted_exit_layers]
                layer_to_head = {int(layer0): int(i) for i, layer0 in enumerate(exit_layers_0b)}

                if exit_head_idx_per_sample is None and not self._warned_missing_scores:
                    logger.warning(
                        "QuantHistogramCollector(group_mode='exit_head'): cannot compute per-sample exit index; "
                        "missing scores/thresholds. '__exit_here/__continue' histograms will be absent."
                    )
                    self._warned_missing_scores = True

                if not layer_to_head and not self._warned_missing_exit_layers:
                    logger.warning(
                        "QuantHistogramCollector(group_mode='exit_head'): cannot find exit head layers "
                        "(module.sorted_exit_layers / module.position_exits / encoder.position_exits missing). "
                        "'__exit_here/__continue' histograms will be absent."
                    )
                    self._warned_missing_exit_layers = True

                for key, qtype, qparams, x_sample in records:
                    self._update_pre_float(key, x_sample, qtype, qparams)
                    self._update_post_code(key, x_sample, qtype, qparams)

                    if exit_head_idx_per_sample is None or not layer_to_head:
                        continue

                    raw_layer_idx: Optional[int] = None
                    try:
                        import re

                        m_head = re.search(r"(?:^|_)encoder_highway_(\d+)(?:_|$)", key)
                        if m_head is None:
                            m_head = re.search(r"(?:^|_)highway_(\d+)(?:_|$)", key)
                        if m_head is not None:
                            head_j = int(m_head.group(1))
                        else:
                            head_j = None

                        if head_j is None:
                            m = re.search(r"(?:^|_)encoder_layer_(\d+)(?:_|$)", key)
                            if m is None:
                                m = re.search(r"(?:^|_)encoder_layers_(\d+)(?:_|$)", key)
                            if m is not None:
                                raw_layer_idx = int(m.group(1))
                    except Exception:
                        raw_layer_idx = None
                        head_j = None

                    if head_j is None:
                        if raw_layer_idx is None:
                            continue

                        head_j = layer_to_head.get(int(raw_layer_idx))
                        if head_j is None:
                            continue

                    # exit_here: samples that exit at this head; continue: samples that reach this head and continue.
                    # Note: samples that exit earlier (< head_j) do not reach this layer and should not contribute.
                    exit_here_mask = exit_head_idx_per_sample == int(head_j)
                    cont_mask = exit_head_idx_per_sample > int(head_j)

                    x_exit = self._select_and_flatten(x_sample, exit_here_mask)
                    if x_exit is not None:
                        gkey = f"{key}__exit_here"
                        self._update_pre_float(gkey, x_exit, qtype, qparams)
                        self._update_post_code(gkey, x_exit, qtype, qparams)

                    x_cont = self._select_and_flatten(x_sample, cont_mask)
                    if x_cont is not None:
                        gkey = f"{key}__continue"
                        self._update_pre_float(gkey, x_cont, qtype, qparams)
                        self._update_post_code(gkey, x_cont, qtype, qparams)
            else:
                is_early, _ = self._decide_early_by_scores(module, output)
                exit_layer = self._extract_exit_layer(output)
                num_layers = self._get_num_layers(module)
                if not is_early and exit_layer is not None and num_layers is not None:
                    try:
                        is_early = int(exit_layer) < int(num_layers)
                    except Exception:
                        is_early = False
                group = "early" if is_early else "full"
                for key, qtype, qparams, x_sample in records:
                    gkey = f"{key}_{group}"
                    self._update_pre_float(gkey, x_sample, qtype, qparams)
                    self._update_post_code(gkey, x_sample, qtype, qparams)

            self._current_batch_id = None
            if self.batch_count >= self.max_batches:
                self.enabled = False

        return _post

    def attach(self, model: torch.nn.Module):
        self._handles.append(model.register_forward_pre_hook(self._make_model_batch_counter_hook()))
        self._handles.append(model.register_forward_hook(self._make_model_post_hook()))
        self._attached_quantizers = 0
        for name, m in model.named_modules():
            self._register_on_quantizer(model, name, m)
        logger.info(
            f"QuantHistogramCollector attached: {self._attached_quantizers} activation quantizers, max_batches={self.max_batches}, sample_rate={self.sample_rate}"
        )

    def detach(self):
        n_handles = len(self._handles)
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._pre_cache.clear()
        logger.info(f"QuantHistogramCollector detached: removed {n_handles} hooks; batches_seen={self.batch_count}")

    def _save_one(self, out_dir: str, key: str, st: _HistState, do_plot: bool = False):
        os.makedirs(out_dir, exist_ok=True)
        if st.pre_counts is not None and st.bin_edges is not None:
            csv_path = os.path.join(out_dir, f"{key}_pre_float.csv")
            total = int(st.pre_counts.sum()) if st.pre_counts.sum() > 0 else 1
            ratios = st.pre_counts / total
            with open(csv_path, "w") as f:
                f.write("bin_left,bin_right,count,ratio\n")
                for i in range(len(st.pre_counts)):
                    f.write(f"{st.bin_edges[i]},{st.bin_edges[i + 1]},{int(st.pre_counts[i])},{float(ratios[i])}\n")
            if do_plot and _HAS_PLT:
                fig = plt.figure(figsize=(6, 3.2), dpi=150)
                centers = (st.bin_edges[:-1] + st.bin_edges[1:]) / 2.0
                plt.bar(centers, st.pre_counts, width=centers[1] - centers[0])
                plt.title(key + " pre-float")
                plt.xlabel("value")
                plt.ylabel("count")
                plt.tight_layout()
                fig.savefig(os.path.join(out_dir, f"{key}_pre_float.png"))
                plt.close(fig)

        if st.code_counts is not None and st.n_levels is not None:
            csv_path = os.path.join(out_dir, f"{key}_post_code.csv")
            total = int(st.code_counts.sum()) if st.code_counts.sum() > 0 else 1
            ratios = st.code_counts / total
            with open(csv_path, "w") as f:
                f.write("index,count,ratio\n")
                for i in range(st.n_levels):
                    f.write(f"{i},{int(st.code_counts[i])},{float(ratios[i])}\n")
            if do_plot and _HAS_PLT:
                fig = plt.figure(figsize=(6, 3.2), dpi=150)
                idx = np.arange(st.n_levels)
                plt.bar(idx, st.code_counts, width=1.0)
                plt.title(key + " post-code")
                plt.xlabel("code")
                plt.ylabel("count")
                plt.tight_layout()
                fig.savefig(os.path.join(out_dir, f"{key}_post_code.png"))
                plt.close(fig)

    def save(self, out_dir: str):
        safe_dir = os.path.abspath(out_dir)
        act_dir = os.path.join(safe_dir, "activations")
        os.makedirs(act_dir, exist_ok=True)
        if not self._states:
            logger.warning("No activation states collected; nothing to save.")
        for key, st in self._states.items():
            safe_key = key.replace(os.sep, "_")
            self._save_one(act_dir, safe_key, st, do_plot=False)
        total_states = len(self._states)
        early_states = sum(1 for k in self._states if k.endswith("_early"))
        full_states = sum(1 for k in self._states if k.endswith("_full"))
        logger.info(
            "Saved activation CSVs to {} (states={}, early={}, full={})",
            act_dir,
            str(total_states),
            str(early_states),
            str(full_states),
        )
        self._save_activation_combined_plots(act_dir)
        if early_states == 0:
            logger.warning(
                "No early-exit activations observed. Consider adjusting early-exit threshold to trigger early exits."
            )
        self._save_gallery_and_index(safe_dir)
        logger.info(f"Gallery and index saved under {safe_dir}")

    def get_histogram_data(self) -> Dict[str, Dict[str, Any]]:
        """Export histogram data for visualization module integration.

        Returns:
            Dict mapping module keys to histogram data with 'bin_edges', 'counts', 'type' (activation/weight).
        """
        result: Dict[str, Dict[str, Any]] = {}
        for key, st in self._states.items():
            data: Dict[str, Any] = {"type": "activation"}
            if st.pre_counts is not None and st.bin_edges is not None:
                data["bin_edges"] = st.bin_edges.tolist()
                data["counts"] = st.pre_counts.tolist()
            if st.code_counts is not None and st.n_levels is not None:
                data["code_counts"] = st.code_counts.tolist()
                data["n_levels"] = st.n_levels
            if data.get("bin_edges") or data.get("code_counts"):
                result[key] = data
        return result

    def dump_weight_hists(self, model: torch.nn.Module, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        logger.info(f"Dumping weight histograms to {out_dir}")
        total_with_weight = 0
        total_with_quant = 0
        for name, m in model.named_modules():
            if not hasattr(m, "weight"):
                continue
            try:
                w = m.weight  # type: ignore[attr-defined]
            except Exception:
                continue
            if not isinstance(w, torch.Tensor):
                continue
            total_with_weight += 1
            w_1d = w.detach().float().reshape(-1)
            if w_1d.numel() == 0:
                continue

            key_base = name.replace(".", "_") + "_weight"
            q = getattr(m, "weight_quantizer", None)
            cls_name = q.__class__.__name__ if q is not None else None

            st = _HistState(float_bins=self.float_bins)
            if (
                q is not None
                and cls_name in {"UniformQuantizer", "UniformQuantizerRepq"}
                and hasattr(q, "delta")
                and hasattr(q, "zero_point")
                and hasattr(q, "n_levels")
            ):
                delta = float(torch.as_tensor(q.delta).mean())
                zp = float(torch.as_tensor(q.zero_point).mean())
                nl = int(torch.as_tensor(q.n_levels).item())
                min_val = -zp * delta
                max_val = (nl - 1 - zp) * delta
                st.bin_edges = np.linspace(min_val, max_val, num=st.float_bins + 1, dtype=np.float32)
            else:
                min_val = float(w_1d.min().item())
                max_val = float(w_1d.max().item())
                if not math.isfinite(min_val) or not math.isfinite(max_val) or abs(max_val - min_val) < 1e-12:
                    min_val, max_val = -1.0, 1.0
                st.bin_edges = np.linspace(min_val, max_val, num=st.float_bins + 1, dtype=np.float32)

            w_np = self._torch_to_numpy_1d(w_1d)
            w_np = np.clip(w_np, st.bin_edges[0], st.bin_edges[-1])
            counts, _ = np.histogram(w_np, bins=st.bin_edges)
            st.pre_counts = counts.astype(np.int64)
            self._save_one(out_dir, key_base, st, do_plot=True)

            if q is not None:
                total_with_quant += 1
                q_cls = q.__class__.__name__
                inited_ok = True
                if hasattr(q, "inited"):
                    try:
                        if isinstance(q.inited, torch.Tensor) and q.inited.numel() == 1:
                            inited_ok = bool(q.inited.item())
                        elif isinstance(q.inited, (bool, int)):
                            inited_ok = bool(q.inited)
                    except Exception as exc:
                        logger.debug("Failed to read quantizer.inited flag ({}): {}", q_cls, str(exc))
                if inited_ok:
                    if (
                        q_cls in {"UniformQuantizer", "UniformQuantizerRepq"}
                        and hasattr(q, "delta")
                        and hasattr(q, "zero_point")
                        and hasattr(q, "n_levels")
                    ):
                        st_code = _HistState(float_bins=self.float_bins)
                        n_levels_i = int(torch.as_tensor(q.n_levels).item())
                        st_code.n_levels = n_levels_i
                        st_code.code_counts = np.zeros(n_levels_i, dtype=np.int64)
                        delta_f = float(torch.as_tensor(q.delta).mean().item())
                        zp_f = float(torch.as_tensor(q.zero_point).mean().item())
                        delta_t = torch.tensor(delta_f, dtype=torch.float32)
                        zp_t = torch.tensor(zp_f, dtype=torch.float32)
                        w_cpu = w_1d.detach().float().cpu()
                        chunk = 10_000_000  # ~40MB per chunk
                        for start in range(0, w_cpu.numel(), chunk):
                            part = w_cpu[start : start + chunk]
                            x_code = torch.round(part / (delta_t + 1e-12)) + zp_t
                            x_code = torch.clamp(x_code, 0, n_levels_i - 1).to(torch.int64)
                            bc = torch.bincount(x_code.reshape(-1), minlength=n_levels_i).float().numpy()
                            st_code.code_counts += bc.astype(np.int64)
                        self._save_one(out_dir, key_base, st_code, do_plot=True)
                    elif (
                        q_cls in {"LogSqrt2Quantizer", "LogSqrt2QuantizerRepq"}
                        and hasattr(q, "delta")
                        and hasattr(q, "n_levels")
                    ):
                        st_code = _HistState(float_bins=self.float_bins)
                        n_levels_i = int(torch.as_tensor(q.n_levels).item())
                        st_code.n_levels = n_levels_i
                        st_code.code_counts = np.zeros(n_levels_i, dtype=np.int64)
                        delta_f = float(torch.as_tensor(q.delta).mean().item())
                        delta_t = torch.tensor(delta_f, dtype=torch.float32)
                        sqrt2_t = torch.tensor(math.sqrt(2.0), dtype=torch.float32)
                        min_repr = delta_t / (sqrt2_t ** (n_levels_i - 1))
                        w_cpu = w_1d.detach().float().cpu()
                        chunk = 10_000_000
                        for start in range(0, w_cpu.numel(), chunk):
                            part = w_cpu[start : start + chunk]
                            x_abs = torch.clamp(torch.abs(part), min=float(min_repr.item()) + 1e-12)
                            levels = torch.round(-2.0 * torch.log2(x_abs / (delta_t + 1e-12)))
                            levels = torch.clamp(levels, 0, n_levels_i - 1).to(torch.int64)
                            bc = torch.bincount(levels.reshape(-1), minlength=n_levels_i).float().numpy()
                            st_code.code_counts += bc.astype(np.int64)
                        self._save_one(out_dir, key_base, st_code, do_plot=True)
        logger.info(
            "Weight histogram dump complete: modules_with_weight={}, with_quantizer={}",
            str(total_with_weight),
            str(total_with_quant),
        )

    def _save_activation_combined_plots(self, out_dir: str):
        if not _HAS_PLT:
            return
        groups: Dict[str, Dict[str, _HistState]] = {}
        for key, st in self._states.items():
            if key.endswith("_early"):
                base = key[: -len("_early")]
                groups.setdefault(base, {})["early"] = st
            elif key.endswith("_full"):
                base = key[: -len("_full")]
                groups.setdefault(base, {})["full"] = st

        for base, d in groups.items():
            e = d.get("early")
            f = d.get("full")
            if (e and e.pre_counts is not None and e.bin_edges is not None) or (
                f and f.pre_counts is not None and f.bin_edges is not None
            ):
                try:
                    fig = plt.figure(figsize=(6, 3.2), dpi=150)
                    if e and e.pre_counts is not None and e.bin_edges is not None:
                        centers_e = (e.bin_edges[:-1] + e.bin_edges[1:]) / 2.0
                        plt.bar(centers_e, e.pre_counts, width=centers_e[1] - centers_e[0], alpha=0.5, label="early")
                    if f and f.pre_counts is not None and f.bin_edges is not None:
                        centers_f = (f.bin_edges[:-1] + f.bin_edges[1:]) / 2.0
                        plt.bar(centers_f, f.pre_counts, width=centers_f[1] - centers_f[0], alpha=0.5, label="full")
                    plt.title(base + " pre-float (early vs full)")
                    plt.xlabel("value")
                    plt.ylabel("count")
                    plt.legend()
                    plt.tight_layout()
                    fig.savefig(os.path.join(out_dir, f"{base}_pre_float_combined.png"))
                    plt.close(fig)
                except Exception as exc:
                    logger.debug("Failed to save combined pre-float plot for {}: {}", base, str(exc))

    @staticmethod
    def _strip_group_suffix(key: str) -> str:
        for suf in ("_early", "_full"):
            if key.endswith(suf):
                return key[: -len(suf)]
        return key

    @staticmethod
    def _strip_quant_suffix(key: str) -> str:
        for suf in ("_input_quantizer", "_quantizer_A", "_quantizer_B"):
            if key.endswith(suf):
                return key[: -len(suf)]
        return key

    def _collect_activation_candidates(self) -> Dict[str, Dict[str, _HistState]]:
        cands: Dict[str, Dict[str, _HistState]] = {}
        for key, st in self._states.items():
            base = self._strip_group_suffix(key)
            grp = "early" if key.endswith("_early") else ("full" if key.endswith("_full") else None)
            if grp is None:
                continue
            cands.setdefault(base, {})[grp] = st
        return cands

    @staticmethod
    def _score_group(gs: Dict[str, _HistState]) -> int:
        s = 0
        for st in gs.values():
            if st.pre_counts is not None:
                s += int(st.pre_counts.sum())
            if st.code_counts is not None:
                s += int(st.code_counts.sum())
        return s

    def _choose_best_quantizer(self, per_quant: Dict[str, Dict[str, _HistState]]) -> Dict[str, Dict[str, _HistState]]:
        grouped: Dict[str, List[Tuple[str, Dict[str, _HistState]]]] = {}
        for base_with_quant, gs in per_quant.items():
            mod_base = self._strip_quant_suffix(base_with_quant)
            grouped.setdefault(mod_base, []).append((base_with_quant, gs))

        selected: Dict[str, Dict[str, _HistState]] = {}
        for mod_base, items in grouped.items():
            chosen: Optional[Dict[str, _HistState]] = None
            for bq, gs in items:
                if bq.endswith("_input_quantizer"):
                    chosen = gs
                    break
            if chosen is None:
                chosen = max(items, key=lambda it: self._score_group(it[1]))[1]
            selected[mod_base] = chosen
        return selected

    @staticmethod
    def _read_prefloat_csv_csv(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not os.path.exists(path):
            return np.array([]), np.array([]), np.array([])
        lefts: List[float] = []
        rights: List[float] = []
        ratios: List[float] = []
        with open(path, "r") as f:
            _ = f.readline()
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 4:
                    continue
                try:
                    left = float(parts[0])
                    right = float(parts[1])
                    ratio = float(parts[3])
                except Exception:
                    continue
                lefts.append(left)
                rights.append(right)
                ratios.append(ratio)
        return np.array(lefts), np.array(rights), np.array(ratios)

    @staticmethod
    def _read_postcode_csv_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
        if not os.path.exists(path):
            return np.array([]), np.array([])
        xs: List[int] = []
        ys: List[float] = []
        with open(path, "r") as f:
            _ = f.readline()
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 3:
                    continue
                try:
                    x = int(parts[0])
                    y = float(parts[2])
                except Exception:
                    continue
                xs.append(x)
                ys.append(y)
        return np.array(xs), np.array(ys)

    @staticmethod
    def _rebin_prefloat_to_edges(
        lefts: np.ndarray,
        rights: np.ndarray,
        ratios: np.ndarray,
        new_edges: np.ndarray,
    ) -> np.ndarray:
        """Re-bin a piecewise-constant PMF defined on [lefts, rights) with per-bin mass=ratios to new_edges.

        Assumes uniform mass within each original bin. Returns new per-bin ratios summing to ~1.
        """
        if lefts.size == 0 or rights.size == 0 or ratios.size == 0:
            return np.zeros(len(new_edges) - 1, dtype=np.float64)
        new_ratios = np.zeros(len(new_edges) - 1, dtype=np.float64)
        min_len = int(min(len(lefts), len(rights), len(ratios)))
        for i in range(min_len):
            left = float(lefts[i])
            right = float(rights[i])
            mass = float(ratios[i])
            w = right - left
            if not np.isfinite(w) or w <= 0:
                continue
            # indices of new bins overlapped by [l, r)
            j_start = max(0, int(np.searchsorted(new_edges, left, side="right") - 1))
            j_end = min(len(new_edges) - 1, int(np.searchsorted(new_edges, right, side="left") + 1))
            for j in range(j_start, j_end):
                nl = new_edges[j]
                nr = new_edges[j + 1]
                overlap = min(right, nr) - max(left, nl)
                if overlap > 0:
                    frac = float(overlap) / float(w)
                    new_ratios[j] += mass * frac
        new_ratios = np.clip(new_ratios, 0.0, None)
        s = new_ratios.sum()
        if s > 0:
            new_ratios = new_ratios / s
        return new_ratios

    def _unified_weight_prefloat(
        self,
        weights_before: str,
        weights_after: str,
        mod_base: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return unified (lefts, rights, ratios_before, ratios_after) if both sides exist; else None."""
        p_b = os.path.join(weights_before, f"{mod_base}_weight_pre_float.csv")
        p_a = os.path.join(weights_after, f"{mod_base}_weight_pre_float.csv")
        lb, rb, ratb = self._read_prefloat_csv_csv(p_b)
        la, ra, rata = self._read_prefloat_csv_csv(p_a)
        if lb.size == 0 or rb.size == 0 or ratb.size == 0 or la.size == 0 or ra.size == 0 or rata.size == 0:
            return None
        left_min = float(min(lb.min(), la.min()))
        right_max = float(max(rb.max(), ra.max()))
        if not np.isfinite(left_min) or not np.isfinite(right_max) or right_max <= left_min:
            return None
        new_edges = np.linspace(left_min, right_max, num=self.float_bins + 1, dtype=np.float32)
        ratb_u = self._rebin_prefloat_to_edges(lb, rb, ratb, new_edges)
        rata_u = self._rebin_prefloat_to_edges(la, ra, rata, new_edges)
        lefts = new_edges[:-1]
        rights = new_edges[1:]
        return lefts, rights, ratb_u, rata_u

    @staticmethod
    def _plot_bars_pref(ax, lefts, rights, ratios, label, color):
        if lefts.size == 0 or rights.size == 0 or ratios.size == 0:
            return
        widths = rights - lefts
        widths = np.maximum(widths, 1e-12)
        ax.bar(lefts, ratios, width=widths, align="edge", alpha=0.5, label=label, color=color, edgecolor="none")

    @staticmethod
    def _plot_bars_code(ax, idx, ratios, label, color):
        if idx.size == 0 or ratios.size == 0:
            return
        ax.bar(idx, ratios, width=1.0, alpha=0.5, label=label, color=color, edgecolor="none")

    def _save_gallery_and_index(self, out_dir: str):
        if not _HAS_PLT:
            return
        weights_before = os.path.join(out_dir, "weights_before")
        weights_after = os.path.join(out_dir, "weights_after")
        has_wb = os.path.isdir(weights_before)
        has_wa = os.path.isdir(weights_after)

        act_cands = self._collect_activation_candidates()
        act_by_mod = self._choose_best_quantizer(act_cands)

        gallery_dir = os.path.join(out_dir, "gallery")
        os.makedirs(gallery_dir, exist_ok=True)
        entries: List[Tuple[str, str]] = []

        for mod_base, gs in sorted(act_by_mod.items()):
            fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
            fig.suptitle(mod_base.replace("_", "."))
            ax = axes[0, 0]
            ax.set_title("Activations pre_float (ratio)")
            ax.set_xlabel("value")
            ax.set_ylabel("ratio")
            e = gs.get("early")
            f = gs.get("full")
            if e is not None and e.pre_counts is not None and e.bin_edges is not None:
                lefts = e.bin_edges[:-1]
                rights = e.bin_edges[1:]
                self._plot_bars_pref(ax, lefts, rights, e.pre_counts / max(int(e.pre_counts.sum()), 1), "early", "C0")
            if f is not None and f.pre_counts is not None and f.bin_edges is not None:
                lefts = f.bin_edges[:-1]
                rights = f.bin_edges[1:]
                self._plot_bars_pref(ax, lefts, rights, f.pre_counts / max(int(f.pre_counts.sum()), 1), "full", "C1")
            ax.legend(loc="best")

            ax = axes[0, 1]
            ax.set_title("Activations post_code (ratio)")
            ax.set_xlabel("code")
            ax.set_ylabel("ratio")
            if e is not None and e.code_counts is not None and e.n_levels is not None:
                idx = np.arange(len(e.code_counts))
                self._plot_bars_code(ax, idx, e.code_counts / max(int(e.code_counts.sum()), 1), "early", "C0")
            if f is not None and f.code_counts is not None and f.n_levels is not None:
                idx = np.arange(len(f.code_counts))
                self._plot_bars_code(ax, idx, f.code_counts / max(int(f.code_counts.sum()), 1), "full", "C1")
            ax.legend(loc="best")

            ax = axes[1, 0]
            ax.set_title("Weights pre_float (ratio)")
            ax.set_xlabel("value")
            ax.set_ylabel("ratio")
            have_w = False
            used_unified = False
            if has_wb and has_wa:
                uni = self._unified_weight_prefloat(weights_before, weights_after, mod_base)
                if uni is not None:
                    lft_u, rgt_u, ratb_u, rata_u = uni
                    self._plot_bars_pref(ax, lft_u, rgt_u, ratb_u, "before", "C0")
                    self._plot_bars_pref(ax, lft_u, rgt_u, rata_u, "after", "C1")
                    have_w = True
                    used_unified = True
            if not used_unified:
                if has_wb:
                    p = os.path.join(weights_before, f"{mod_base}_weight_pre_float.csv")
                    lft, rgt, rat = self._read_prefloat_csv_csv(p)
                    if lft.size:
                        have_w = True
                        self._plot_bars_pref(ax, lft, rgt, rat, "before", "C0")
                if has_wa:
                    p = os.path.join(weights_after, f"{mod_base}_weight_pre_float.csv")
                    lft, rgt, rat = self._read_prefloat_csv_csv(p)
                    if lft.size:
                        have_w = True
                        self._plot_bars_pref(ax, lft, rgt, rat, "after", "C1")
            if not have_w:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                if used_unified:
                    ax.legend(loc="best", title="unified bins")
                else:
                    ax.legend(loc="best")

            ax = axes[1, 1]
            ax.set_title("Weights post_code (ratio)")
            ax.set_xlabel("code")
            ax.set_ylabel("ratio")
            have_w2 = False
            if has_wb:
                p = os.path.join(weights_before, f"{mod_base}_weight_post_code.csv")
                x, y = self._read_postcode_csv_csv(p)
                if x.size:
                    have_w2 = True
                    self._plot_bars_code(ax, x, y, "before", "C0")
            if has_wa:
                p = os.path.join(weights_after, f"{mod_base}_weight_post_code.csv")
                x, y = self._read_postcode_csv_csv(p)
                if x.size:
                    have_w2 = True
                    self._plot_bars_code(ax, x, y, "after", "C1")
            if not have_w2:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.legend(loc="best")

            out_path = os.path.join(gallery_dir, f"{mod_base}__gallery.png")
            try:
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                fig.savefig(out_path, dpi=150)
            finally:
                plt.close(fig)
            entries.append((mod_base, os.path.relpath(out_path, out_dir)))

        self._write_index_html(safe_dir=out_dir, entries=entries)

    @staticmethod
    def _write_index_html(safe_dir: str, entries: List[Tuple[str, str]]):
        html: List[str] = []
        html.append("<html><head><meta charset='utf-8'><title>Quant Hist Gallery</title>")
        html.append(
            (
                "<style>"
                "body{font-family:Inter,system-ui,Arial,sans-serif;margin:24px;}"
                ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:18px;}"
                "figure{border:1px solid #e5e7eb;border-radius:8px;"
                "box-shadow:0 1px 2px rgba(0,0,0,0.04);padding:12px;background:#fff;}"
                "figcaption{font-size:13px;color:#374151;margin:6px 0 4px;word-break:break-all;}"
                "h1{font-size:20px;margin-bottom:16px;color:#111827;} .muted{color:#6b7280;font-size:12px;}"
                "img{max-width:100%;height:auto;border-radius:6px;}"
                "</style>"
            )
        )
        html.append("</head><body>")
        html.append("<h1>Quantization Histogram Gallery</h1>")
        html.append(
            "<p class=muted>Each card groups Activations (early/full) "
            "and Weights (before/after) for the same module.</p>"
        )
        html.append("<div class='grid'>")
        for mod_base, rel in entries:
            title = mod_base.replace("_", ".")
            html.append("<figure>")
            html.append(f"<figcaption>{title}</figcaption>")
            html.append(f"<img src='{rel}' alt='{title}'/>")
            html.append("</figure>")
        html.append("</div>")
        html.append("</body></html>")
        with open(os.path.join(safe_dir, "index.html"), "w", encoding="utf-8") as f:
            f.write("\n".join(html))


def collect_weight_histogram_data(
    model: torch.nn.Module,
    float_bins: int = 64,
    sample_rate: float = 0.02,
    max_modules: int = 96,
    max_samples_per_weight: int = 200_000,
) -> Dict[str, Dict[str, Any]]:
    """Collect weight histograms in-memory for HTML/Plotly report.

    This intentionally avoids any file I/O (CSV/PNG) and returns the same schema
    as QuantHistogramCollector.get_histogram_data(), with type='weight'.

    Args:
        model: torch.nn.Module
        float_bins: number of bins
        sample_rate: fraction of flattened weights to sample per module
        max_modules: cap number of modules to include (to keep report light)
        max_samples_per_weight: cap sampled elements per module

    Returns:
        Dict: key -> {'type': 'weight', 'bin_edges': [...], 'counts': [...]}
    """
    result: Dict[str, Dict[str, Any]] = {}
    seen = 0

    for name, m in model.named_modules():
        if seen >= max_modules:
            break
        w = getattr(m, "weight", None)
        if not isinstance(w, torch.Tensor):
            continue
        w = w.detach()
        if w.numel() == 0:
            continue

        flat = w.reshape(-1)
        numel = flat.numel()
        if numel == 0:
            continue

        sample_n = int(max(1, numel * float(sample_rate)))
        sample_n = min(sample_n, max_samples_per_weight)
        if sample_n < numel:
            flat_cpu = flat.float().cpu()
            idx = torch.randperm(numel)[:sample_n]
            sample = flat_cpu.index_select(0, idx)
        else:
            sample = flat.float().cpu()

        min_val = float(sample.min().item())
        max_val = float(sample.max().item())
        if not math.isfinite(min_val) or not math.isfinite(max_val) or abs(max_val - min_val) < 1e-12:
            min_val, max_val = -1.0, 1.0

        bin_edges = np.linspace(min_val, max_val, num=int(float_bins) + 1, dtype=np.float32)
        sample_np = sample.numpy()
        sample_np = np.clip(sample_np, bin_edges[0], bin_edges[-1])
        counts, _ = np.histogram(sample_np, bins=bin_edges)

        key = name.replace(".", "_") + "_weight"
        result[key] = {
            "type": "weight",
            "bin_edges": bin_edges.tolist(),
            "counts": counts.astype(np.int64).tolist(),
        }
        seen += 1

    return result


_collector: Optional[QuantHistogramCollector] = None


def enable_quant_hist(model: torch.nn.Module, out_dir: str):
    """Enable histogram collection on ERQ quantizers.

    Args:
        model: the quantized model
        out_dir: directory to save results when disabled
    """
    global _collector
    if _collector is not None:
        try:
            _collector.detach()
        except Exception as exc:
            logger.debug("Failed to detach existing QuantHistogramCollector: {}", str(exc))
    _collector = QuantHistogramCollector(max_batches=64, sample_rate=0.25, float_bins=128)
    _collector.attach(model)
    _collector._out_dir = out_dir  # type: ignore[attr-defined]
    logger.info(f"Quant hist collection enabled. Output dir: {out_dir}")


def disable_and_flush(out_dir: Optional[str] = None):
    global _collector
    if _collector is None:
        return
    try:
        _collector.detach()
    finally:
        target_dir = out_dir or getattr(_collector, "_out_dir", None) or "quant_hist"
        _collector.save(target_dir)
        _collector = None
    logger.info(f"Quant hist collection flushed to: {target_dir}")


def dump_weight_hists(model: torch.nn.Module, out_dir: str, float_bins: int = 128):
    """Dump weight histograms (pre-float and post-code if quantizer exists) to out_dir.

    This is a convenience wrapper around QuantHistogramCollector.dump_weight_hists
    so that scripts can import it directly without managing a collector instance.
    """
    collector = QuantHistogramCollector(max_batches=0, sample_rate=0.0, float_bins=float_bins)
    collector.dump_weight_hists(model, out_dir)
    logger.info(f"Standalone weight histogram dump finished. Output dir: {out_dir}")
