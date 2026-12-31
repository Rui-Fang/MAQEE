import copy
import dataclasses
import json
import os

import torch
from loguru import logger
from torch import nn
from torch.nn import Parameter

from args.quant_args import QuantArguments
from quantization.common import layernorm_scale_reparameterization_hf, set_quant_state, prepare_hf_for_quantization
from quantization.quantization_manager import QuantizationManager

from .repq_modules import QuantConv2d, QuantLinear
from .repq_replace_modules import replace_with_quant_modules_hf


class RepqQuantizationManager(QuantizationManager):
    def __init__(self, model, calib_dataset, quant_args: QuantArguments, device="cuda"):
        super().__init__(model, calib_dataset, quant_args, device)

    def _apply_injection(self, model):
        return prepare_hf_for_quantization(model)

    def replace_modules(self, model, quant_args=None):
        args = quant_args if quant_args else self.quant_args

        if args.reparam:
            wq_params = {"n_bits": args.w_bits, "channel_wise": True}
            aq_params = {"n_bits": args.a_bits, "channel_wise": False}
        else:
            wq_params = {"n_bits": args.w_bits, "channel_wise": False}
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
            mpq_dict if getattr(args, "mpq", False) else None,
        )

        quantized_model.to(self.device)
        quantized_model.eval()
        quantized_model.replaced = True
        return quantized_model

    def _apply_quantization(self, model, quant_args=None, *, arch_output_dir: str | None = None):
        args = quant_args if quant_args else self.quant_args
        if not arch_output_dir:
            raise ValueError("arch_output_dir must be provided for REPQ quantization outputs")
        os.makedirs(arch_output_dir, exist_ok=True)
        calib_data = self.calib_data.to(self.device)
        calib_target = self.calib_target.to(self.device) if self.calib_target is not None else None
        with open(os.path.join(arch_output_dir, "quant_args.json"), "w") as f:
            json.dump(dataclasses.asdict(args), f, indent=4)
        logger.info("Setting up quantization for the provided model...")

        initial_fp_acc = self.compute_accuracy(model, calib_data, calib_target)

        if hasattr(model, "replaced"):
            logger.info("Model has been replaced before, skipping replacement step.")
            quantized_model = model
        else:
            quantized_model = self.replace_modules(model, args)

        with open(os.path.join(arch_output_dir, "arch_quantized_model.txt"), "w") as f:
            f.write(str(quantized_model))

        initial_q_acc = self.compute_accuracy(model, calib_data, calib_target)
        assert initial_q_acc == initial_fp_acc, "Initial quantized model accuracy does not match FP model accuracy."
        logger.info(f"* Initial accuracy on calib batch: {initial_q_acc:.4f}")

        logger.info("Starting quantization process...")

        logger.info("Step 1: Initial activation quantization...")
        set_quant_state(quantized_model, input_quant=True, weight_quant=False)
        with torch.no_grad():
            _ = quantized_model(calib_data)

        if args.reparam:
            logger.info("Step 2: Reparameterization...")
            layernorm_scale_reparameterization_hf(quantized_model, model.__class__.__name__.lower())
            logger.info(
                f"* Accuracy after reparameterization: {self.compute_accuracy(model, calib_data, calib_target):.4f}"
            )
        else:
            logger.info("Step 2: Skipping reparameterization as per configuration.")

        logger.info("Step 3: Re-Calibration...")
        set_quant_state(quantized_model, input_quant=True, weight_quant=True)
        repar_acc_after = self.compute_accuracy(quantized_model, calib_data, calib_target)
        logger.info(f"* Final Calibration Accuracy: {repar_acc_after:.4f}")

        set_quant_state(quantized_model, input_quant=True, weight_quant=True)
        final_acc = self.compute_accuracy(quantized_model, calib_data, calib_target)
        logger.info(f"Quantization completed. Final accuracy: {final_acc:.4f}")
        self._save_architecture(quantized_model, os.path.join(arch_output_dir, "arch_quantized_model.txt"))
        return quantized_model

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
                next_module.weight_quantizer.inited = torch.tensor(False, device=next_module.weight.device)

            if next_module_dense.bias is None:
                next_module_dense.bias = Parameter(
                    torch.zeros(next_module_dense.out_features, device=next_module_dense.weight.device)
                )
            next_module_dense.input_quantizer.channel_wise = False
            next_module_dense.weight_quantizer.inited = torch.tensor(False)

        return q_model

    def load_quantized_model(self, fp_model, quantized_state_dict, quantized_args):
        timm_model = self._apply_injection(fp_model)

        wq_params = {"n_bits": quantized_args.w_bits, "channel_wise": True}
        aq_params = {"n_bits": quantized_args.a_bits, "channel_wise": False}

        quantized_model = replace_with_quant_modules_hf(timm_model, aq_params, wq_params, quantized_args)
        quantized_model = self._set_replaced_modules(quantized_model).to(self.device)

        exclude_keys = ["full_model", "teacher_model"]
        state_dict = {
            k: v for k, v in quantized_state_dict.items() if not any(exclude_key in k for exclude_key in exclude_keys)
        }
        load_result = quantized_model.load_state_dict(state_dict, strict=False)
        logger.debug(f"Load result: {load_result}")
        set_quant_state(quantized_model, input_quant=True, weight_quant=True)
        logger.info(f"Loading Model wbits: {quantized_args.w_bits}, abits: {quantized_args.a_bits}")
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
        next_stage_model = self._apply_injection(copy.deepcopy(fp_model))
        wq_params = {"n_bits": previous_quant_args.w_bits, "channel_wise": True}
        aq_params = {"n_bits": previous_quant_args.a_bits, "channel_wise": False}

        pseudo_model = replace_with_quant_modules_hf(
            copy.deepcopy(next_stage_model), aq_params, wq_params, previous_quant_args
        )
        load_result = pseudo_model.load_state_dict(quantized_model_dict, strict=False)
        logger.debug(f"Load result for pseudo model: {load_result}")
        pseudo_model.exit_threshold = 10.0
        assert pseudo_model.cls_classifier.input_quantizer.inited == 1, "Input quantizer should be initialized to 1"

        pseudo_model = pseudo_model.to(self.device)
        pseudo_model.eval()
        for name, module in pseudo_model.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                pure_module = get_pure_module(module)
                pure_state_dict = pure_module.state_dict()
                for k, v in pure_state_dict.items():
                    quantized_model_dict["{}.{}".format(name, k)] = v
        del pseudo_model

        include_keys = ["highway"] if next_quant_args.re_quantize_behavior == "highway" else []
        exclude_keys = ["quantizer"]
        quantized_model_dict = {
            k: v
            for k, v in quantized_model_dict.items()
            if (any(include_key in k for include_key in include_keys) or next_quant_args.re_quantize_behavior == "all")
            and not any(exclude_key in k for exclude_key in exclude_keys)
        }
        next_stage_model.load_state_dict(quantized_model_dict, strict=False)
        if next_quant_args.re_quantize_behavior == "all":
            logger.info("Re-quantizing the entire model.")
        elif next_quant_args.re_quantize_behavior == "highway":
            logger.info("Re-quantizing only the highway modules.")
        elif next_quant_args.re_quantize_behavior == "none":
            logger.info("Quantize from FP weights.")

        original_threshold = next_stage_model.exit_threshold
        next_stage_model.exit_threshold = 10.0
        next_stage_model = next_stage_model.to(self.device)

        next_stage_model = self._apply_quantization(next_stage_model, next_quant_args, arch_output_dir=arch_output_dir)
        next_stage_model.exit_threshold = original_threshold
        set_quant_state(next_stage_model, input_quant=True, weight_quant=True)
        next_stage_model.to(self.device)
        return next_stage_model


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
