import math
import os
import pickle
import weakref
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as functional
from loguru import logger

from .erq_modules import QuantConv2d, QuantLinear


def _add_diagonal_jitter(a: torch.Tensor, jitter: float) -> torch.Tensor:
    if jitter == 0:
        return a
    identity = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    return a + identity * jitter


def _early_exit_disabled(model):
    if hasattr(model, "early_exit_disabled"):
        return model.early_exit_disabled()
    return nullcontext()


def _sanitize_finite(x: torch.Tensor, name: str) -> torch.Tensor:
    if torch.isfinite(x).all():
        return x
    finite_ratio = torch.isfinite(x).float().mean().item()
    logger.warning("{} contains non-finite values (finite_ratio={:.6f}); replacing them with zeros.", name, finite_ratio)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _ridge_project(a_mat: torch.Tensor, rhs_input: torch.Tensor, regularization: float) -> torch.Tensor:
    """Solve ``(A.T A + λI) β = A.T Y`` without materializing an inverse.

    ERQ previously formed an explicit inverse in float64.  On consumer GPUs
    that is both slower and less stable than an SPD solve.  The regularized
    Gram matrix is solved by Cholesky first, with increasingly robust
    fallbacks for pathological calibration batches.
    """

    out_device = a_mat.device
    out_dtype = a_mat.dtype
    solve_dtype = torch.float64 if a_mat.dtype == torch.float64 else torch.float32
    a_solve = _sanitize_finite(a_mat, "ridge A").to(dtype=solve_dtype)
    rhs_input_solve = _sanitize_finite(rhs_input, "ridge RHS input").to(dtype=solve_dtype)
    gram = a_solve.T @ a_solve
    rhs = a_solve.T @ rhs_input_solve
    eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    system = gram + float(regularization) * eye
    beta = _solve_spd(system, rhs)
    beta = _sanitize_finite(beta, "ridge beta")
    return beta.to(device=out_device, dtype=out_dtype)


def _solve_spd(a: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve a symmetric positive-definite system with robust fallbacks."""

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"_solve_spd expects a square 2D matrix, got shape={tuple(a.shape)}")
    if not torch.isfinite(a).all():
        finite_ratio = torch.isfinite(a).float().mean().item()
        logger.warning("Solve input contains non-finite values (finite_ratio={:.6f}); replacing them with zeros.", finite_ratio)
        a = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)
    except RuntimeError as exc_cholesky:
        logger.debug("Cholesky solve failed; trying generic linear solve. error={}", str(exc_cholesky))

    try:
        return torch.linalg.solve(a, rhs)
    except RuntimeError as exc_solve:
        logger.debug("Linear solve failed; trying jittered solves. error={}", str(exc_solve))

    for jitter in (1e-8, 1e-6, 1e-4, 1e-2):
        try:
            candidate = _add_diagonal_jitter(a, jitter)
            factor = torch.linalg.cholesky(candidate)
            return torch.cholesky_solve(rhs, factor)
        except RuntimeError as exc_jitter:
            logger.debug("Jittered solve failed; jitter={} error={}", jitter, str(exc_jitter))

    a_cpu = a.detach().cpu().to(torch.float64)
    rhs_cpu = rhs.detach().cpu().to(torch.float64)
    a_cpu = (a_cpu + a_cpu.T) * 0.5
    for jitter in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
        candidate = _add_diagonal_jitter(a_cpu, jitter)
        try:
            solution_cpu = torch.linalg.solve(candidate, rhs_cpu)
            return solution_cpu.to(device=a.device, dtype=a.dtype)
        except RuntimeError as exc_cpu:
            logger.debug("CPU float64 solve failed; jitter={} error={}", jitter, str(exc_cpu))

    try:
        solution_cpu = torch.linalg.lstsq(_add_diagonal_jitter(a_cpu, 1e-1), rhs_cpu).solution
        return solution_cpu.to(device=a.device, dtype=a.dtype)
    except RuntimeError as exc_cpu_pinv:
        raise RuntimeError("Failed to solve ridge system via Cholesky/solve/CPU fallback.") from exc_cpu_pinv


def _capture_cpu_snapshot(
    tensor: torch.Tensor,
    snapshot_cache: dict[int, tuple[weakref.ReferenceType, torch.Tensor]] | None,
) -> torch.Tensor:
    """Copy an activation to CPU, reusing snapshots of the same tensor object.

    Q/K/V projections consume the identical LayerNorm output.  Their hooks used
    to perform three synchronous device-to-host copies of that input.  Object
    identity plus a weak reference makes reuse safe even if Python later reuses
    an object id.
    """

    if snapshot_cache is None:
        return tensor.detach().cpu()

    key = id(tensor)
    cached = snapshot_cache.get(key)
    if cached is not None and cached[0]() is tensor:
        return cached[1]

    snapshot = tensor.detach().cpu()
    snapshot_cache[key] = (weakref.ref(tensor), snapshot)
    return snapshot


def activation_capture_hook(module, input_tensor, output_tensor, *, input_snapshot_cache=None):
    """Hook to capture input and output activations of a module (CPU by default)."""
    if not hasattr(module, "stored_input"):
        module.stored_input = []
    if not hasattr(module, "stored_output"):
        module.stored_output = []
    if isinstance(input_tensor, tuple) and input_tensor:
        module.stored_input.append(_capture_cpu_snapshot(input_tensor[0], input_snapshot_cache))
    elif torch.is_tensor(input_tensor):
        module.stored_input.append(_capture_cpu_snapshot(input_tensor, input_snapshot_cache))
    if torch.is_tensor(output_tensor):
        module.stored_output.append(output_tensor.detach().cpu())


def capture_fp_activations(model, calib_data, folder_path="temp/fp_activations", use_memory: bool = False):
    """Registers hooks, runs calibration data, saves activations, and removes hooks.

    Returns
    -------
    tuple[str | None, dict | None]
        folder_path (if writing to disk) and an in-memory cache when use_memory is True.
    """
    logger.debug("Capturing FP activations...")
    cache = {} if use_memory else None
    hooks = []
    input_snapshot_cache = {}
    for _, m in model.named_modules():
        if isinstance(m, (QuantLinear, QuantConv2d)):
            m.stored_input = []
            m.stored_output = []
            hooks.append(
                m.register_forward_hook(
                    partial(
                        activation_capture_hook,
                        input_snapshot_cache=input_snapshot_cache,
                    )
                )
            )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _early_exit_disabled(model):
            _ = model(calib_data)
    finally:
        for h in hooks:
            h.remove()
        input_snapshot_cache.clear()
        model.train(was_training)

    folder_path_path = Path(folder_path) if not use_memory else None
    if folder_path_path:
        folder_path_path.mkdir(parents=True, exist_ok=True)

    for name, m in model.named_modules():
        if isinstance(m, (QuantLinear, QuantConv2d)):
            if hasattr(m, "stored_input") and m.stored_input:
                if use_memory and cache is not None:
                    cache[f"{name}_input"] = m.stored_input
                else:
                    filepath = folder_path_path / f"{name}_input.pkl"
                    with open(filepath, "wb") as f:
                        pickle.dump(m.stored_input, f)
                del m.stored_input
            if hasattr(m, "stored_output") and m.stored_output:
                if use_memory and cache is not None:
                    cache[f"{name}_output"] = m.stored_output
                else:
                    filepath = folder_path_path / f"{name}_output.pkl"
                    with open(filepath, "wb") as f:
                        pickle.dump(m.stored_output, f)
                del m.stored_output

    logger.debug("Completed capturing FP activations.")
    folder_str = str(folder_path_path) if folder_path_path else None
    return folder_str, cache


def _load_cached_acts(cache, key):
    if cache is None:
        return None
    return cache.get(key, None)


def _get_acts(cache, folder_path, name):
    """Fetch cached activations or load from disk; raise if neither available."""
    if cache is not None:
        return _load_cached_acts(cache, f"{name}_input"), _load_cached_acts(cache, f"{name}_output")
    if folder_path is None:
        raise RuntimeError("Activation cache and folder_path are both None; cannot load activations.")
    input_path = os.path.join(folder_path, name + "_input.pkl")
    output_path = os.path.join(folder_path, name + "_output.pkl")
    if not os.path.exists(input_path) or not os.path.exists(output_path):
        return None, None
    with open(input_path, "rb") as f_in, open(output_path, "rb") as f_out:
        return pickle.load(f_in), pickle.load(f_out)


def _missing_acts(store_input, store_output) -> bool:
    return not store_input or not store_output


@torch.no_grad()
def replace_w(q_model, folder_path, args, cache=None):
    for n, m in q_model.named_modules():
        if isinstance(m, QuantLinear):
            device = m.weight.device
            store_input, store_output = _get_acts(cache, folder_path, n)
            if _missing_acts(store_input, store_output):
                logger.debug("[replace_w] skipping layer={} because no activations were captured.", n)
                continue

            fp_input = store_input[0]
            if len(fp_input.shape) == 2:
                num_of_inverse = 0.1
            else:
                num_of_inverse = 1e-1 * args.coe
            logger.debug("[replace_w] layer={} num_of_inverse={}", n, float(num_of_inverse))

            fp_output_shape = store_output[0].shape
            fp_output_flat = store_output[0].to(device).reshape(-1, fp_output_shape[-1])
            quan_output = m.input_quantizer(store_input[0].to(device))
            del store_input

            w = m.weight.clone()

            if m.bias is not None:
                b = m.bias.clone()
                w_cat = torch.cat((w, b.unsqueeze(1)), dim=1).to(device)

                quan_output_flat = quan_output.reshape(-1, quan_output.shape[-1])
                quan_output_cat = torch.cat(
                    (quan_output_flat, torch.ones(quan_output_flat.shape[0], 1, device=device)),
                    dim=1,
                )

                a_mat = quan_output_cat
                resid = fp_output_flat - (quan_output_cat @ w_cat.T)

                beta = _ridge_project(a_mat, resid, num_of_inverse)

                new_w, new_b_0 = torch.split(beta, [beta.shape[0] - 1, 1], dim=0)
                new_b = new_b_0.squeeze()
                m.weight.data = new_w.T + w
                m.bias.data = new_b + b
                del (
                    fp_output_flat,
                    quan_output,
                    w,
                    b,
                    w_cat,
                    quan_output_flat,
                    quan_output_cat,
                    a_mat,
                    resid,
                    beta,
                    new_w,
                    new_b_0,
                    new_b,
                )
            else:
                quan_output_flat = quan_output.reshape(-1, quan_output.shape[-1])
                quan_output_cat = quan_output_flat

                a_mat = quan_output_cat
                resid = fp_output_flat - (quan_output_cat @ w.T)

                beta = _ridge_project(a_mat, resid, num_of_inverse)

                new_w = beta
                m.weight.data = new_w.T + w

                del fp_output_flat, quan_output, w, quan_output_flat, quan_output_cat, a_mat, resid, beta, new_w

        if isinstance(m, QuantConv2d):
            device = m.weight.device
            if "embed" in n:
                logger.debug("[replace_w] skipping conv layer={} (embed)", n)
                continue

            store_input, store_output = _get_acts(cache, folder_path, n)
            if _missing_acts(store_input, store_output):
                logger.debug("[replace_w] skipping conv layer={} because no activations were captured.", n)
                continue

            quan_output = (
                m.input_quantizer(store_input[0].to(device))
                if hasattr(m, "input_quantizer")
                else store_input[0].to(device)
            )
            del store_input

            k_h = k_w = m.weight.shape[2]
            stride = m.stride[0]
            padding = m.padding[0]
            dilation = m.dilation[0]

            # (B, Cin*k*k, L) -> (B*L, Cin*k*k)
            cols = (
                functional.unfold(
                    quan_output,
                    kernel_size=(k_h, k_w),
                    dilation=(dilation, dilation),
                    padding=(padding, padding),
                    stride=(stride, stride),
                )
                .transpose(1, 2)
                .reshape(-1, m.in_channels * k_h * k_w)
            )

            cin, cout, groups = m.in_channels, m.out_channels, m.groups
            cin_pg, cout_pg = cin // groups, cout // groups
            k2 = k_h * k_w

            if groups == 1:
                weights_col = m.weight.reshape(cout, -1).T
            else:
                weights_col = torch.zeros(cin * k2, cout, device=m.weight.device, dtype=m.weight.dtype)
                for g in range(groups):
                    in_sl = slice(g * cin_pg * k2, (g + 1) * cin_pg * k2)
                    out_sl = slice(g * cout_pg, (g + 1) * cout_pg)
                    weights_col[in_sl, out_sl] = (
                        m.weight[out_sl]
                        .reshape(cout_pg, -1)  # (Cout_pg, Cin_pg*k2)
                        .T
                    )

            w = weights_col.clone()

            num_of_inverse = args.coe

            if m.bias is not None:
                ones = torch.ones(cols.shape[0], 1, device=cols.device)
                a_mat = torch.cat((cols, ones), dim=1)  # (N, Cin*k2 + 1)
                b = m.bias.clone()
                w_cat = torch.cat((w, b.unsqueeze(0)), dim=0)
                fp_out = store_output[0].to(device).permute(0, 2, 3, 1).reshape(a_mat.shape[0], -1)
                resid = fp_out - (a_mat @ w_cat)

                beta = _ridge_project(a_mat, resid, num_of_inverse)

                new_w, new_b = beta[:-1, :], beta[-1, :]

                delta_w = new_w + w  # (Cin*k2, Cout)
                k2 = k_h * k_w
                groups = m.groups
                cin_pg = m.in_channels // groups
                cout_pg = m.out_channels // groups
                weight_new = torch.empty_like(m.weight)
                for g in range(groups):
                    in_sl = slice(g * cin_pg * k2, (g + 1) * cin_pg * k2)
                    out_sl = slice(g * cout_pg, (g + 1) * cout_pg)
                    block = delta_w[in_sl, out_sl].T  # (Cout_pg, Cin_pg*k2)
                    weight_new[out_sl] = block.reshape(cout_pg, cin_pg, k_h, k_w)
                m.weight.data = weight_new
                m.bias.data = (new_b + b).reshape_as(m.bias)
            else:
                a_mat = cols  # (N, Cin*k2)
                fp_out = store_output[0].to(device).permute(0, 2, 3, 1).reshape(a_mat.shape[0], -1)
                resid = fp_out - (a_mat @ w)

                beta = _ridge_project(a_mat, resid, num_of_inverse)
                delta_w = beta + w  # (Cin*k2, Cout)
                k2 = k_h * k_w
                groups = m.groups
                cin_pg = m.in_channels // groups
                cout_pg = m.out_channels // groups
                weight_new = torch.empty_like(m.weight)
                for g in range(groups):
                    in_sl = slice(g * cin_pg * k2, (g + 1) * cin_pg * k2)
                    out_sl = slice(g * cout_pg, (g + 1) * cout_pg)
                    block = delta_w[in_sl, out_sl].T
                    weight_new[out_sl] = block.reshape(cout_pg, cin_pg, k_h, k_w)
                m.weight.data = weight_new

            logger.debug(f"[replace_w] finished {n}")
    return


@torch.no_grad()
def replace_w_afterquant_vector_twopart(q_model, folder_path, args, cache=None):
    for n, m in q_model.named_modules():
        if isinstance(m, QuantLinear):
            device = m.weight.device
            store_input, store_output = _get_acts(cache, folder_path, n)
            if _missing_acts(store_input, store_output):
                logger.debug("[replace_w_afterquant] skipping layer={} because no activations were captured.", n)
                continue

            logger.debug("[replace_w_afterquant] collected activations for {}", n)

            quan_output = m.input_quantizer(store_input[0].to(device))
            num_of_inverse = 1e-1 * args.coe
            logger.debug("[replace_w_afterquant] layer={} num_of_inverse={}", n, float(num_of_inverse))

            if m.bias is not None:
                w = m.weight.clone()
                b = m.bias.clone()

                logger.debug(
                    "[replace_w_afterquant] redistribute (bias) layer={} out_channels={}",
                    n,
                    int(w.shape[0]),
                )

                quan_output_flat = quan_output.reshape(-1, quan_output.shape[-1])
                quan_output_flat = torch.cat(
                    (quan_output_flat, torch.ones((quan_output_flat.shape[0], 1), device=device)),
                    dim=1,
                )

                current = torch.cat((w, b.clone().unsqueeze(1)), dim=1).detach().clone().to(device)
                feature_count = current.shape[1]
                processed_count = 0
                remaining_count = feature_count
                while remaining_count > 1:
                    number_of_quant = remaining_count // 2

                    x_dequant_floor = m.weight_quantizer(current, "floor")
                    w_error_floor = x_dequant_floor - current
                    w_error_floor[:, -1] = 0

                    x_dequant_ceil = m.weight_quantizer(current, "ceil")
                    w_error_ceil = x_dequant_ceil - current
                    w_error_ceil[:, -1] = 0

                    x_dequant = m.weight_quantizer(current, "round")
                    w_error = x_dequant - current
                    w_error[:, -1] = 0

                    outlier_indices = torch.arange(
                        processed_count,
                        processed_count + number_of_quant,
                        device=device,
                    )
                    if "swin" in type(q_model).__name__.lower():
                        b_size = 100
                    else:
                        b_size = 500

                    means = torch.mean(quan_output_flat[:, outlier_indices], dim=0)
                    covs = torch.cov(quan_output_flat[:, outlier_indices].T)
                    coes = means.unsqueeze(0).T @ means.unsqueeze(0) + covs

                    groups = math.ceil(len(current) / b_size)
                    for g in range(groups):
                        current_outputs = torch.arange(
                            g * b_size,
                            min((g + 1) * b_size, len(current)),
                            device=device,
                        )

                        sub_delta1 = w_error[current_outputs][:, outlier_indices].clone()
                        sub_delta_floor = w_error_floor[current_outputs][:, outlier_indices]
                        sub_delta_ceil = w_error_ceil[current_outputs][:, outlier_indices]

                        fail_dim = torch.zeros(len(sub_delta1), dtype=torch.bool, device=device)
                        count = 0
                        while count < 100 and torch.sum(~fail_dim) > 0:
                            count += 1

                            gradient = (2 * coes @ sub_delta1.T).T
                            same_sign = sub_delta1 * gradient > 0
                            gradient[~same_sign] = 0  # keep only dims that can reduce objective
                            has_candidate = torch.any(gradient != 0, dim=1)
                            max_diff_indexs = torch.argmax(torch.abs(gradient), dim=1, keepdim=True)

                            v = torch.gather(sub_delta1, 1, max_diff_indexs) - torch.gather(
                                gradient, 1, max_diff_indexs
                            )
                            ceils = torch.gather(sub_delta_ceil, 1, max_diff_indexs)
                            floors = torch.gather(sub_delta_floor, 1, max_diff_indexs)
                            distance_to_ceil = torch.abs(v - ceils)
                            distance_to_floor = torch.abs(v - floors)
                            v = torch.where(distance_to_ceil <= distance_to_floor, ceils, floors)

                            cur_min = torch.einsum("bi,ij,bj->b", sub_delta1, coes, sub_delta1)
                            tmp = torch.gather(sub_delta1, 1, max_diff_indexs).clone()
                            sub_delta1.scatter_(1, max_diff_indexs, v)

                            cur_min_v = torch.einsum("bi,ij,bj->b", sub_delta1, coes, sub_delta1)

                            fail_dim = (cur_min_v > cur_min) | ~has_candidate
                            temp = sub_delta1[fail_dim].clone()
                            temp.scatter_(1, max_diff_indexs[fail_dim], tmp[fail_dim])
                            sub_delta1[fail_dim] = temp

                        w_error[current_outputs.unsqueeze(1), outlier_indices] = sub_delta1

                    processed_count += number_of_quant
                    remaining_count -= number_of_quant
                    non_outliers_indices = torch.arange(processed_count, feature_count, device=device)
                    i1 = quan_output_flat[:, outlier_indices]
                    i2 = quan_output_flat[:, non_outliers_indices]
                    redistribution = -_ridge_project(i2, i1, num_of_inverse)
                    groups = math.ceil(len(current) / b_size)

                    for g in range(groups):
                        current_outputs = torch.arange(
                            g * b_size,
                            min((g + 1) * b_size, len(current)),
                            device=device,
                        )

                        w1 = current[current_outputs][:, outlier_indices]
                        w2 = current[current_outputs][:, non_outliers_indices]

                        delta1 = w_error[current_outputs][:, outlier_indices]
                        delta2 = redistribution @ delta1.T
                        w2 += delta2.T

                        if len(w2.shape) == 1:
                            w2 = w2.unsqueeze(1)

                        current[current_outputs.unsqueeze(1), outlier_indices] = w1 + delta1
                        current[current_outputs.unsqueeze(1), non_outliers_indices] = w2

                new_w, new_b = torch.split(current, [current.shape[1] - 1, 1], dim=1)

                w.copy_(new_w)
                b.copy_(new_b.squeeze())

                m.weight.data = w
                m.bias.data = b
                m.set_quant_state(True, False)

            else:
                w = m.weight.clone()

                logger.debug(
                    "[replace_w_afterquant] redistribute (no bias) layer={} out_channels={}",
                    n,
                    int(w.shape[0]),
                )

                quan_output_flat = quan_output.reshape(-1, quan_output.shape[-1])

                current = w.detach().clone().to(device)
                feature_count = current.shape[1]
                processed_count = 0
                remaining_count = feature_count
                while remaining_count > 1:
                    number_of_quant = remaining_count // 2

                    x_dequant_floor = m.weight_quantizer(current, "floor")
                    w_error_floor = x_dequant_floor - current

                    x_dequant_ceil = m.weight_quantizer(current, "ceil")
                    w_error_ceil = x_dequant_ceil - current

                    x_dequant = m.weight_quantizer(current, "round")
                    w_error = x_dequant - current

                    outlier_indices = torch.arange(
                        processed_count,
                        processed_count + number_of_quant,
                        device=device,
                    )

                    b_size = 500

                    means = torch.mean(quan_output_flat[:, outlier_indices], dim=0)
                    covs = torch.cov(quan_output_flat[:, outlier_indices].T)
                    coes = means.unsqueeze(0).T @ means.unsqueeze(0) + covs

                    groups = math.ceil(len(current) / b_size)
                    for g in range(groups):
                        current_outputs = torch.arange(
                            g * b_size,
                            min((g + 1) * b_size, len(current)),
                            device=device,
                        )

                        sub_delta1 = w_error[current_outputs][:, outlier_indices].clone()
                        sub_delta_floor = w_error_floor[current_outputs][:, outlier_indices]
                        sub_delta_ceil = w_error_ceil[current_outputs][:, outlier_indices]

                        fail_dim = torch.zeros(len(sub_delta1), dtype=torch.bool, device=device)
                        count = 0
                        while count < 100 and torch.sum(~fail_dim) > 0:
                            count += 1

                            gradient = (2 * coes @ sub_delta1.T).T
                            same_sign = sub_delta1 * gradient > 0
                            gradient[~same_sign] = 0  # keep only dims that can reduce objective
                            has_candidate = torch.any(gradient != 0, dim=1)
                            max_diff_indexs = torch.argmax(torch.abs(gradient), dim=1, keepdim=True)

                            v = torch.gather(sub_delta1, 1, max_diff_indexs) - torch.gather(
                                gradient, 1, max_diff_indexs
                            )
                            ceils = torch.gather(sub_delta_ceil, 1, max_diff_indexs)
                            floors = torch.gather(sub_delta_floor, 1, max_diff_indexs)
                            distance_to_ceil = torch.abs(v - ceils)
                            distance_to_floor = torch.abs(v - floors)
                            v = torch.where(distance_to_ceil <= distance_to_floor, ceils, floors)

                            cur_min = torch.einsum("bi,ij,bj->b", sub_delta1, coes, sub_delta1)
                            tmp = torch.gather(sub_delta1, 1, max_diff_indexs).clone()
                            sub_delta1.scatter_(1, max_diff_indexs, v)

                            cur_min_v = torch.einsum("bi,ij,bj->b", sub_delta1, coes, sub_delta1)

                            fail_dim = (cur_min_v > cur_min) | ~has_candidate
                            temp = sub_delta1[fail_dim].clone()
                            temp.scatter_(1, max_diff_indexs[fail_dim], tmp[fail_dim])
                            sub_delta1[fail_dim] = temp

                        w_error[current_outputs.unsqueeze(1), outlier_indices] = sub_delta1

                    processed_count += number_of_quant
                    remaining_count -= number_of_quant
                    non_outliers_indices = torch.arange(processed_count, feature_count, device=device)
                    i1 = quan_output_flat[:, outlier_indices]
                    i2 = quan_output_flat[:, non_outliers_indices]
                    redistribution = -_ridge_project(i2, i1, num_of_inverse)
                    groups = math.ceil(len(current) / b_size)

                    for g in range(groups):
                        current_outputs = torch.arange(
                            g * b_size,
                            min((g + 1) * b_size, len(current)),
                            device=device,
                        )

                        w1 = current[current_outputs][:, outlier_indices]
                        w2 = current[current_outputs][:, non_outliers_indices]

                        delta1 = w_error[current_outputs][:, outlier_indices]
                        delta2 = redistribution @ delta1.T
                        w2 += delta2.T

                        if len(w2.shape) == 1:
                            w2 = w2.unsqueeze(1)

                        current[current_outputs.unsqueeze(1), outlier_indices] = w1 + delta1
                        current[current_outputs.unsqueeze(1), non_outliers_indices] = w2

                new_w = current

                w.copy_(new_w)
                m.weight.data = w
                m.set_quant_state(True, False)

        if isinstance(m, QuantConv2d):
            device = m.weight.device
            store_input, store_output = _get_acts(cache, folder_path, n)
            if _missing_acts(store_input, store_output):
                logger.debug("[replace_w_afterquant] skipping conv layer={} because no activations were captured.", n)
                continue

            quan_output = (
                m.input_quantizer(store_input[0].to(device))
                if hasattr(m, "input_quantizer")
                else store_input[0].to(device)
            )
            del store_input

            k_h = k_w = m.weight.shape[2]
            stride = m.stride[0]
            padding = m.padding[0]
            dilation = m.dilation[0]

            cols = (
                functional.unfold(
                    quan_output,
                    kernel_size=(k_h, k_w),
                    dilation=(dilation, dilation),
                    padding=(padding, padding),
                    stride=(stride, stride),
                )
                .transpose(1, 2)
                .reshape(-1, m.in_channels * k_h * k_w)
            )

            cin, cout, groups = m.in_channels, m.out_channels, m.groups
            cin_pg, cout_pg = cin // groups, cout // groups
            k2 = k_h * k_w

            if groups == 1:
                weights_col = m.weight.reshape(cout, -1).T  # (Cin*k2, Cout)
            else:
                weights_col = torch.zeros(cin * k2, cout, device=m.weight.device, dtype=m.weight.dtype)
                for g in range(groups):
                    in_sl = slice(g * cin_pg * k2, (g + 1) * cin_pg * k2)
                    out_sl = slice(g * cout_pg, (g + 1) * cout_pg)
                    weights_col[in_sl, out_sl] = m.weight[out_sl].reshape(cout_pg, -1).T

            num_of_inverse = 1e-1 * args.coe * 10

            if m.bias is not None:
                ones = torch.ones(cols.shape[0], 1, device=cols.device)
                a_mat = torch.cat((cols, ones), dim=1)
                w_cat = torch.cat((weights_col, m.bias.unsqueeze(0)), dim=0)
                fp_out = store_output[0].to(device).permute(0, 2, 3, 1).reshape(a_mat.shape[0], -1)
                resid = fp_out - (a_mat @ w_cat)

                beta = _ridge_project(a_mat, resid, num_of_inverse)

                new_w, new_b = beta[:-1, :], beta[-1, :]

                delta_w = new_w + weights_col
                k2 = k_h * k_w
                groups = m.groups
                cin_pg = m.in_channels // groups
                cout_pg = m.out_channels // groups

                weight_new = torch.empty_like(m.weight)
                for g in range(groups):
                    in_sl = slice(g * cin_pg * k2, (g + 1) * cin_pg * k2)
                    out_sl = slice(g * cout_pg, (g + 1) * cout_pg)
                    block = delta_w[in_sl, out_sl].T
                    weight_new[out_sl] = block.reshape(cout_pg, cin_pg, k_h, k_w)

                m.weight.data = weight_new
                m.bias.data = (new_b + m.bias).reshape_as(m.bias)
            else:
                a_mat = cols  # (N, Cin*k2)
                fp_out = store_output[0].to(device).permute(0, 2, 3, 1).reshape(a_mat.shape[0], -1)
                resid = fp_out - (a_mat @ weights_col)

                beta = _ridge_project(a_mat, resid, num_of_inverse)

                delta_w = beta + weights_col
                k2 = k_h * k_w
                groups = m.groups
                cin_pg = m.in_channels // groups
                cout_pg = m.out_channels // groups

                weight_new = torch.empty_like(m.weight)
                for g in range(groups):
                    in_sl = slice(g * cin_pg * k2, (g + 1) * cin_pg * k2)
                    out_sl = slice(g * cout_pg, (g + 1) * cout_pg)
                    block = delta_w[in_sl, out_sl].T
                    weight_new[out_sl] = block.reshape(cout_pg, cin_pg, k_h, k_w)

                m.weight.data = weight_new
                m.set_quant_state(True, False)

    return


globals()["replace_W"] = replace_w
globals()["replace_W_afterquant_vector_twopart"] = replace_w_afterquant_vector_twopart
