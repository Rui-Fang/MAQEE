import copy
import tempfile
import os
from contextlib import nullcontext

import torch
from loguru import logger
from torch import nn
from torch.nn import Parameter

from quantization.common import layernorm_scale_reparameterization_hf, set_quant_state, prepare_hf_for_quantization
from quantization.quantization_manager import QuantizationManager

from .erq_modules import QuantConv2d, QuantLinear
from .erq_replace_modules import replace_with_quant_modules_hf
from .utils import capture_fp_activations, replace_w, replace_w_afterquant_vector_twopart


def _early_exit_disabled(model):
    if hasattr(model, "early_exit_disabled"):
        return model.early_exit_disabled()
    return nullcontext()


class ErqQuantizationManager(QuantizationManager):
    def __init__(self, model, calib_dataset, quant_args, device="cuda"):
        super().__init__(model, calib_dataset, quant_args, device)

    def _apply_injection(self, model):
        return prepare_hf_for_quantization(model)

    def _apply_quantization(
        self,
        model,
        quant_args=None,
        do_reparameterization=True,
        *,
        arch_output_dir: str | None = None,
    ):
        args = quant_args if quant_args else self.quant_args
        if not arch_output_dir:
            raise ValueError("arch_output_dir must be provided for ERQ quantization outputs")
        os.makedirs(arch_output_dir, exist_ok=True)
        calib_data = self.calib_data.to(self.device)
        calib_target = self.calib_target.to(self.device) if self.calib_target is not None else None
        with open(os.path.join(arch_output_dir, "arch_fp_model.txt"), "w") as f:
            f.write(str(model))
        logger.info("Setting up quantization for the provided model...")

        initial_fp_acc = self.compute_accuracy(model, calib_data, calib_target)
        if hasattr(model, "replaced"):
            logger.info("Model has been replaced before, skipping replacement step.")
            quantized_model = model
        else:
            quantized_model = self.replace_modules(model, args)

        initial_q_acc = self.compute_accuracy(quantized_model, calib_data, calib_target)
        initial_acc_delta = abs(initial_q_acc - initial_fp_acc)
        calib_samples = int(calib_data.shape[0]) if hasattr(calib_data, "shape") and len(calib_data.shape) > 0 else 0
        allowed_delta = 0.01 * max(abs(initial_fp_acc), 1e-6)
        if initial_acc_delta > allowed_delta:
            msg = (
                "Initial quantized model accuracy does not match FP model accuracy: "
                f"fp={initial_fp_acc:.4f}, quant_skeleton={initial_q_acc:.4f}, "
                f"delta={initial_acc_delta:.4f}, calib_samples={calib_samples}."
            )
            if calib_samples < 32:
                logger.warning(f"{msg} Continuing because the calibration batch is too small for a stable check.")
            else:
                raise AssertionError(msg)
        logger.info(f"* Initial accuracy on calib batch: {initial_q_acc:.4f}")

        logger.info("Starting quantization process...")
        with open(os.path.join(arch_output_dir, "arch_before_quantize.txt"), "w") as f:
            f.write(str(quantized_model))
        logger.info("Step 1: Initial activation quantization...")
        set_quant_state(quantized_model, input_quant=True, weight_quant=False)

        with torch.no_grad(), _early_exit_disabled(quantized_model):
            _ = quantized_model(calib_data)

        logger.info("Step 2: Reparameterization...")

        if do_reparameterization:
            layernorm_scale_reparameterization_hf(quantized_model, model.__class__.__name__.lower())
            set_quant_state(quantized_model, input_quant=True, weight_quant=False)
            repar_acc_after = self.compute_accuracy(quantized_model, calib_data, calib_target)
            logger.info(f"* Accuracy after reparameterization (quantized): {repar_acc_after:.4f}")
        else:
            logger.info("Reparameterization skipped for this round.")

        logger.info("Step 3: Capturing FP activations...")
        storage = nullcontext(None) if args.activation_cache_in_memory else tempfile.TemporaryDirectory(dir=arch_output_dir)
        with storage as directory:
            fp_activations_path = os.path.join(directory, "fp_activations") if directory else None
            set_quant_state(quantized_model, input_quant=False, weight_quant=False)
            fp_activations_path, fp_activations_cache = capture_fp_activations(
                quantized_model, calib_data, fp_activations_path, use_memory=args.activation_cache_in_memory
            )

            logger.info("Step 4: Replacing weights (ERQ Step 1)...")
            set_quant_state(quantized_model, input_quant=True, weight_quant=False)
            replace_w(quantized_model, fp_activations_path, args, cache=fp_activations_cache)

            logger.info("Step 5: Final quantization and re-calibration...")
            set_quant_state(quantized_model, input_quant=True, weight_quant=True)
            with torch.no_grad(), _early_exit_disabled(quantized_model):
                _ = quantized_model(calib_data)
            calib_acc_1 = self.compute_accuracy(quantized_model, calib_data, calib_target)
            logger.info(f"* Accuracy after replace_w: {calib_acc_1:.4f}")

            logger.info("Step 6: Replacing weights after quantization (ERQ Step 2)...")
            replace_w_afterquant_vector_twopart(quantized_model, fp_activations_path, args, cache=fp_activations_cache)
            set_quant_state(quantized_model, input_quant=True, weight_quant=True)
            calib_acc_2 = self.compute_accuracy(quantized_model, calib_data, calib_target)
            logger.info(f"* Final calibration accuracy: {calib_acc_2:.4f}")

            with open(os.path.join(arch_output_dir, "arch_quantized_model.txt"), "w") as f:
                f.write(str(quantized_model))
            set_quant_state(quantized_model, input_quant=True, weight_quant=True)
        return quantized_model

    def replace_modules(self, model, quant_args=None):
        args = quant_args if quant_args else self.quant_args
        wq_params = {"n_bits": args.w_bits, "channel_wise": True}
        aq_params = {"n_bits": args.a_bits, "channel_wise": False}
        mpq_dict = {
            "a_precision_distribution": args.a_precision_distribution,
            "w_precision_distribution": args.w_precision_distribution,
        }
        quantized_model = replace_with_quant_modules_hf(
            model,
            aq_params,
            wq_params,
            args,
            mpq_dict if args.mpq else None,
        )
        quantized_model.to(self.device)
        quantized_model.eval()
        quantized_model.replaced = True
        return quantized_model

    def re_quantize_model(
        self,
        fp_model,
        quantized_model_dict,
        next_quant_args,
        previous_quant_args,
        *,
        arch_output_dir: str | None = None,
    ):
        """
        Re-quantize the quantized model with the provided quantization arguments.
        """
        injected_model = self._apply_injection(copy.deepcopy(fp_model))
        next_stage_model = self.replace_modules(copy.deepcopy(fp_model), next_quant_args)
        behavior = str(next_quant_args.re_quantize_behavior).lower()
        if behavior not in {"fp_anchor", "recover_all", "recover_highway"}:
            raise ValueError(
                "Unsupported re_quantize_behavior. Expected one of "
                "'fp_anchor', 'recover_all', or 'recover_highway', "
                f"got {next_quant_args.re_quantize_behavior!r}."
            )
        logger.info("ERQ re-quantize weight source policy: {}", behavior)
        match behavior:
            case "recover_all" | "recover_highway":
                pseudo_model = self.replace_modules(copy.deepcopy(injected_model), previous_quant_args)
                load_result = pseudo_model.load_state_dict(quantized_model_dict, strict=False)
                logger.debug(f"Load result for pseudo model: {load_result}")
                pseudo_model.exit_threshold = 10.0

                pseudo_model = pseudo_model.to(self.device)
                pseudo_model.eval()
                for name, module in pseudo_model.named_modules():
                    if isinstance(module, (QuantLinear, QuantConv2d)):
                        pure_module = get_pure_module(module)
                        pure_state_dict = pure_module.state_dict()
                        for k, v in pure_state_dict.items():
                            quantized_model_dict["{}.{}".format(name, k)] = v
                del pseudo_model

                include_keys = ["highway"] if behavior == "recover_highway" else []
                exclude_keys = ["quantizer"]
                quantized_model_dict = {
                    k: v
                    for k, v in quantized_model_dict.items()
                    if (
                        any(include_key in k for include_key in include_keys)
                        or behavior == "recover_all"
                    )
                    and not any(exclude_key in k for exclude_key in exclude_keys)
                }

                next_stage_model.load_state_dict(quantized_model_dict, strict=False)
            case "fp_anchor":
                pass

        original_threshold = next_stage_model.exit_threshold
        next_stage_model.exit_threshold = 10.0
        next_stage_model = next_stage_model.to(self.device)
        next_stage_model = self._apply_quantization(
            next_stage_model,
            next_quant_args,
            do_reparameterization=True,
            arch_output_dir=arch_output_dir,
        )
        next_stage_model.exit_threshold = original_threshold

        set_quant_state(next_stage_model, input_quant=True, weight_quant=True)
        next_stage_model.to(self.device)
        return next_stage_model

    @torch.no_grad()
    def _set_replaced_modules(self, q_model):
        from utils import get_encoder_blocks

        for layer in get_encoder_blocks(q_model):
            if hasattr(layer.attention, "q_proj"):
                attention = layer.attention
                attention_modules = (attention.q_proj, attention.k_proj, attention.v_proj)
                next_module_dense = layer.mlp.fc1
            else:
                attention = layer.attention.attention
                attention_modules = (attention.query, attention.key, attention.value)
                next_module_dense = layer.intermediate.dense
            for next_module in attention_modules:
                if next_module.bias is None:
                    next_module.bias = Parameter(
                        torch.zeros(next_module.out_features, device=next_module.weight.device)
                    )
                next_module.input_quantizer.channel_wise = False
                if hasattr(next_module.weight_quantizer, "inited"):
                    next_module.weight_quantizer.inited.fill_(0)
            for next_module in attention_modules:
                next_module._share_qkv_input_quant = True

            if next_module_dense.bias is None:
                next_module_dense.bias = Parameter(
                    torch.zeros(next_module_dense.out_features, device=next_module_dense.weight.device)
                )
            next_module_dense.input_quantizer.channel_wise = False
            if hasattr(next_module_dense.weight_quantizer, "inited"):
                next_module_dense.weight_quantizer.inited.fill_(0)

        return q_model


@torch.no_grad()
def get_pure_module(q_layer):
    if isinstance(q_layer, QuantLinear):
        w = q_layer.weight_quantizer(q_layer.weight).detach()
        new = nn.Linear(
            q_layer.in_features,
            q_layer.out_features,
            bias=q_layer.bias is not None,
            device=q_layer.weight.device,
            dtype=w.dtype,
        )
        new.weight.data.copy_(w)
        if q_layer.bias is not None:
            new.bias.data.copy_(q_layer.bias.data)
        return new
    elif isinstance(q_layer, QuantConv2d):
        w = q_layer.weight_quantizer(q_layer.weight).detach()
        new = nn.Conv2d(
            in_channels=q_layer.in_channels,
            out_channels=q_layer.out_channels,
            kernel_size=q_layer.kernel_size,
            stride=q_layer.stride,
            padding=q_layer.padding,
            dilation=q_layer.dilation,
            groups=q_layer.groups,
            bias=q_layer.bias is not None,
            device=q_layer.weight.device,
            dtype=w.dtype,
        )
        new.weight.data.copy_(w)
        if q_layer.bias is not None:
            new.bias.data.copy_(q_layer.bias.data)
        return new
    else:
        return q_layer.clone()
