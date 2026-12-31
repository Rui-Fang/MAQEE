from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any, Dict, Type

import torch
from loguru import logger
from safetensors.torch import load_file as load_safetensors


def _infer_backbone_from_name(model_name_or_path: str) -> str:
    name = (model_name_or_path or "").lower()
    if "swin" in name:
        return "swin"
    if "vit" in name:
        return "vit"
    return "deit"


class ModelFactory:
    _BACKBONE_CONFIGS = {
        "deit": ("models.deit_highway.configuration_highway_deit", "DeiTHighwayConfig"),
        "vit": ("models.vit_highway.configuration_highway_vit", "ViTHighwayConfig"),
        "swin": ("models.swin_highway.configuration_highway_swin", "SwinHighwayConfig"),
    }

    _BACKBONE_MODELS = {
        "deit": ("models.deit_highway.modeling_highway_deit", "DeiTHighwayForImageClassificationWithTeacher"),
        "vit": ("models.vit_highway.modeling_highway_vit", "ViTHighwayForImageClassification"),
        "swin": ("models.swin_highway.modeling_highway_swin", "SwinHighwayForImageClassification"),
    }

    _BACKBONE_PROCESSORS = {
        "deit": ("transformers", "AutoImageProcessor"),
        "vit": ("transformers", "AutoImageProcessor"),
        "swin": ("transformers", "AutoImageProcessor"),
    }

    _BACKBONE_PROCESSORS_FALLBACK = {
        "deit": ("transformers.models.deit", "DeiTImageProcessor"),
        "vit": ("transformers.models.vit", "ViTImageProcessor"),
    }

    @classmethod
    def _resolve_backbone(cls, model_args: Any) -> str:
        backbone = getattr(model_args, "backbone", None)
        if not backbone:
            backbone = _infer_backbone_from_name(getattr(model_args, "model_name_or_path", ""))
        key = str(backbone).lower()
        if key not in ("deit", "swin", "vit"):
            supported = ", ".join(sorted(cls._BACKBONE_MODELS))
            raise ValueError(f"Unsupported backbone '{backbone}'. Supported backbones: {supported}.")
        return key

    @staticmethod
    def _import_class(module_path: str, class_name: str) -> Type:
        import importlib

        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    @staticmethod
    def _load_and_clean_state_dict(model_name_or_path: str) -> Dict[str, Any] | None:
        """
        Load state_dict from path and remove '_orig_mod.' prefix if present.
        Returns None if path is not local or loading fails, letting from_pretrained handle it.
        """
        if not model_name_or_path or not os.path.exists(model_name_or_path):
            return None

        state_dict = None
        try:
            if os.path.isdir(model_name_or_path):
                st_path = os.path.join(model_name_or_path, "model.safetensors")
                bin_path = os.path.join(model_name_or_path, "pytorch_model.bin")
                if os.path.exists(st_path):
                    state_dict = load_safetensors(st_path)
                elif os.path.exists(bin_path):
                    state_dict = torch.load(bin_path, map_location="cpu")
            elif os.path.isfile(model_name_or_path):
                if model_name_or_path.endswith(".safetensors"):
                    state_dict = load_safetensors(model_name_or_path)
                else:
                    state_dict = torch.load(model_name_or_path, map_location="cpu")
        except Exception as e:
            logger.warning(f"Failed to load state_dict manually from {model_name_or_path}: {e}")
            return None

        if state_dict is None:
            return None

        cleaned_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace("_orig_mod.", "")
            cleaned_state_dict[new_key] = v

        return cleaned_state_dict

    @classmethod
    def build_config(cls, model_args: Any, labels_meta: Dict[str, Any], bf16: bool = False) -> Any:
        """
        Build config for the resolved backbone.

        Args:
            model_args: Model arguments
            labels_meta: Dictionary with num_labels, label2id, id2label
            bf16: Whether to use bfloat16

        Returns:
            Configuration object for the model
        """
        backbone = cls._resolve_backbone(model_args)
        base = dict(
            num_labels=labels_meta.get("num_labels"),
            label2id=labels_meta.get("label2id"),
            id2label=labels_meta.get("id2label"),
            finetuning_task="image-classification",
            cache_dir=getattr(model_args, "cache_dir", None),
            revision=getattr(model_args, "model_revision", None),
            trust_remote_code=getattr(model_args, "trust_remote_code", False),
        )

        model_args_dict = {k: v for k, v in asdict(model_args).items() if v is not None}
        base.update(model_args_dict)

        if backbone in cls._BACKBONE_CONFIGS:
            module_path, class_name = cls._BACKBONE_CONFIGS[backbone]
            config_cls = cls._import_class(module_path, class_name)
            return config_cls.from_pretrained(
                getattr(model_args, "config_name", None) or getattr(model_args, "model_name_or_path", None),
                **base,
            )
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'")

    @classmethod
    def build_model(cls, model_args: Any, config: Any, bf16: bool = False) -> Any:
        """
        Build model for the resolved backbone.

        Args:
            model_args: Model arguments
            config: Model configuration
            bf16: Whether to use bfloat16

        Returns:
            The instantiated model
        """
        backbone = cls._resolve_backbone(model_args)
        pretrained = model_args.model_name_or_path

        if backbone in cls._BACKBONE_MODELS:
            module_path, class_name = cls._BACKBONE_MODELS[backbone]
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'")

        model_cls = cls._import_class(module_path, class_name)
        state_dict = cls._load_and_clean_state_dict(pretrained)
        model_path = pretrained if state_dict is None else None

        # Custom Swin models do not inherit Transformers' checkpoint key conversion.
        key_mapping = None
        if backbone == "swin":
            key_mapping = {
                "attention.self.query": "attention.q_proj",
                "attention.self.key": "attention.k_proj",
                "attention.self.value": "attention.v_proj",
                "attention.self.relative_position_bias_table": "attention.relative_position_bias.relative_position_bias_table",
                "attention.output.dense": "attention.o_proj",
                "intermediate.dense": "mlp.fc1",
                "output.dense": "mlp.fc2",
            }
        model = model_cls.from_pretrained(
            model_path,
            key_mapping=key_mapping,
            config=config,
            state_dict=state_dict,
            cache_dir=getattr(model_args, "cache_dir", None),
            revision=getattr(model_args, "model_revision", None),
            ignore_mismatched_sizes=getattr(model_args, "ignore_mismatched_sizes", False),
        )
        # Rebuild derived buffers that the pretrained checkpoint may omit.
        with torch.no_grad():
            if hasattr(model, "highway_weights") and hasattr(model, "_calc_highway_weights"):
                expected_highway_weights = model._calc_highway_weights().to(
                    device=model.highway_weights.device,
                    dtype=model.highway_weights.dtype,
                )
                model.highway_weights.copy_(expected_highway_weights)
            if hasattr(model, "step") and torch.is_tensor(model.step):
                model.step.zero_()
        return model

    @classmethod
    def get_processor_cls(cls, model_args: Any) -> Type:
        """
        Get processor class for the resolved backbone.

        Args:
            model_args: Model arguments

        Returns:
            The image processor class
        """
        backbone = cls._resolve_backbone(model_args)
        if backbone in cls._BACKBONE_PROCESSORS:
            module_path, class_name = cls._BACKBONE_PROCESSORS[backbone]
            return cls._import_class(module_path, class_name)

        from transformers import AutoImageProcessor

        return AutoImageProcessor

    @classmethod
    def build_image_processor(cls, model_args: Any):
        """Build an image processor with a safe fallback strategy."""

        primary_id = getattr(model_args, "image_processor_name", None) or getattr(
            model_args, "model_name_or_path", None
        )
        if not primary_id:
            raise ValueError("image_processor_name/model_name_or_path is required to build image processor")

        cache_dir = getattr(model_args, "cache_dir", None)
        revision = getattr(model_args, "model_revision", None)
        trust_remote_code = getattr(model_args, "trust_remote_code", False)

        processor_cls = cls.get_processor_cls(model_args)
        try:
            return processor_cls.from_pretrained(
                primary_id,
                cache_dir=cache_dir,
                revision=revision,
                trust_remote_code=trust_remote_code,
                use_fast=True,
            )
        except Exception as e:
            backbone = cls._resolve_backbone(model_args)
            logger.warning(
                f"Auto image processor load failed for '{primary_id}' (backbone={backbone}). "
                f"Falling back to default processor class. Error: {e}"
            )

            fb = cls._BACKBONE_PROCESSORS_FALLBACK.get(backbone)
            if fb is None:
                raise

            fb_module, fb_class = fb
            fb_cls = cls._import_class(fb_module, fb_class)
            return fb_cls.from_pretrained(
                primary_id,
                cache_dir=cache_dir,
                revision=revision,
                trust_remote_code=trust_remote_code,
                use_fast=True,
            )
