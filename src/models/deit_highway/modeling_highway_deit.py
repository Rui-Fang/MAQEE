"""DeiT with intermediate classifiers and a distillation token."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from loguru import logger
from transformers.models.deit.modeling_deit import (
    DeiTForImageClassificationWithTeacher,
    DeiTForImageClassificationWithTeacherOutput,
    DeiTModel,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import check_model_inputs

from ..vit_highway.transformers_v5_compat import ViTEncoder
from ..common import (
    ExitOutput,
    HighwayModelOutput,
    HighwayModelOutputWithPooling,
    HighwayEncoderMixin,
    HighwayClassificationMixin,
    maybe_cast_tensor_dtype,
    prepare_head_mask,
)
from .configuration_highway_deit import DeiTHighwayConfig
from .highway_modules import DeiTAttnHighway, DeiTConvHighway, DeiTLinearHighway


@dataclass
class DeiTHighwayImageClassifierWithTeacherOutput(DeiTForImageClassificationWithTeacherOutput):
    loss: Optional[torch.FloatTensor] = None
    loss_dict: Optional[List[Dict[str, float]]] = None
    exit_outputs: Optional[ExitOutput] = None


class DeiTHighwayEncoder(ViTEncoder, HighwayEncoderMixin):
    """Use the nested encoder layout shared by ViT and DeiT quantized checkpoints."""

    def __init__(self, config: DeiTHighwayConfig):
        super().__init__(config)
        self._init_highway_components(config)

    def _init_highway_modules(self):
        """Initialize highway exit modules based on config"""
        config = self.config
        highway_type = config.highway_type.lower()
        if highway_type == "linear":
            self.highway = nn.ModuleList([DeiTLinearHighway(config) for _ in range(4)])
        elif "lgvit" in highway_type:
            layernorm = "ln" in highway_type
            self.highway = nn.ModuleList(
                [
                    DeiTConvHighway(config, layernorm=layernorm, use_proj=True),
                    DeiTConvHighway(config, layernorm=layernorm, use_proj=False),
                    DeiTAttnHighway(config, layernorm=layernorm, sr_ratio=2),
                    DeiTAttnHighway(config, layernorm=layernorm, sr_ratio=3),
                ]
            )
        else:
            self.highway = None
            logger.warning("No highway module initialized.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        return_exit_outputs: bool = False,
    ):
        all_highway_logits = ()
        all_highway_hidden_states = ()
        all_scores = ()

        store_hidden_states = bool(return_exit_outputs) and (not self.training)

        exit_logits = None
        for i, layer_module in enumerate(self.layer):
            hidden_states = layer_module(hidden_states)

            if i + 1 in self.position_exits and self.highway is not None:
                highway_idx = self.position_exits[i + 1]
                highway_logits, highway_hidden_states = self.highway[highway_idx](hidden_states)
                if store_hidden_states:
                    all_highway_hidden_states = all_highway_hidden_states + (highway_hidden_states,)
                all_highway_logits = all_highway_logits + (highway_logits,)

                exit_score = self.score_func(highway_logits)
                all_scores = all_scores + (exit_score,)

                if not self.training:
                    if (exit_score >= self.early_exit_threshold[highway_idx]).all():
                        exit_logits = highway_logits
                        break

        return HighwayModelOutput(
            last_hidden_state=hidden_states,
            exit_logits=exit_logits,
            exit_layer=torch.tensor(i + 1, device=hidden_states.device),
            exit_outputs=ExitOutput(
                all_highway_logits=all_highway_logits,
                all_highway_hidden_states=all_highway_hidden_states if store_hidden_states else (),
                all_scores=all_scores,
            )
            if return_exit_outputs
            else None,
        )


class DeiTHighwayModel(DeiTModel):
    """
    DeiT Model with highway/early-exit capabilities.
    Inherits from DeiTModel and replaces encoder with DeiTHighwayEncoder.
    """

    def __init__(self, config: DeiTHighwayConfig, add_pooling_layer: bool = True, use_mask_token: bool = False):
        DeiTModel.__init__(self, config, add_pooling_layer, use_mask_token)
        del self.layers
        self.encoder = DeiTHighwayEncoder(config)
        self.post_init()

    def _init_weights(self, module) -> None:
        super()._init_weights(module)
        if isinstance(module, nn.BatchNorm2d):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    @check_model_inputs
    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        interpolate_pos_encoding: bool = False,
        return_exit_outputs: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> HighwayModelOutputWithPooling:
        r"""
        bool_masked_pos (`torch.BoolTensor` of shape `(batch_size, num_patches)`, *optional*):
            Boolean masked positions. Indicates which patches are masked (1) and which aren't (0).
        """

        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        head_mask = prepare_head_mask(self, head_mask, self.config.num_hidden_layers)

        expected_dtype = self.embeddings.patch_embeddings.projection.weight.dtype
        pixel_values = maybe_cast_tensor_dtype(pixel_values, expected_dtype)

        embedding_output = self.embeddings(
            pixel_values, bool_masked_pos=bool_masked_pos, interpolate_pos_encoding=interpolate_pos_encoding
        )

        encoder_outputs: HighwayModelOutput = self.encoder(
            embedding_output, head_mask=head_mask, return_exit_outputs=return_exit_outputs
        )

        sequence_output = encoder_outputs.last_hidden_state
        sequence_output = self.layernorm(sequence_output)
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None

        return HighwayModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            exit_logits=encoder_outputs.exit_logits,
            exit_layer=encoder_outputs.exit_layer,
            exit_outputs=encoder_outputs.exit_outputs if return_exit_outputs else None,
        )


class DeiTHighwayForImageClassificationWithTeacher(DeiTForImageClassificationWithTeacher, HighwayClassificationMixin):
    config: DeiTHighwayConfig
    base_model_prefix = "deit"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    _no_split_modules = ["ViTLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: DeiTHighwayConfig):
        config.keys_to_ignore_at_inference = ["exit_outputs", "loss_dict"]
        super().__init__(config)
        self.deit = DeiTHighwayModel(config, add_pooling_layer=False)
        self._init_exit_positions()
        self.model_type = config.backbone.lower()

    @property
    def main_model(self):
        return self.deit

    @main_model.setter
    def main_model(self, model):
        self.deit = model

    def _init_exit_positions(self):
        self.sorted_exit_layers = sorted(self.position_exits.keys())
        self.register_buffer("highway_weights", self._calc_highway_weights())

    def _calc_highway_weights(self):
        highway_weights = [idx for idx in list(self.position_exits.keys())]
        highway_weights = torch.tensor(highway_weights)
        highway_weights = highway_weights / highway_weights.sum() * len(highway_weights)
        return highway_weights

    @property
    def position_exits(self) -> Dict[int, int]:
        """Get the mapping of layer index to exit index"""
        return self.deit.encoder.position_exits

    @property
    def exit_threshold(self) -> List[float]:
        """Get current exit thresholds"""
        return self.deit.encoder.early_exit_threshold

    @exit_threshold.setter
    def exit_threshold(self, thresholds):
        """Set exit thresholds"""
        self.deit.encoder.set_early_exit_threshold(thresholds)

    @property
    def total_layers(self) -> int:
        """Get total number of layers"""
        return self.config.num_hidden_layers

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        interpolate_pos_encoding: bool = False,
        return_exit_outputs: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> DeiTHighwayImageClassifierWithTeacherOutput:
        outputs: HighwayModelOutputWithPooling = self.deit(
            pixel_values,
            head_mask=head_mask,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_exit_outputs=return_exit_outputs or self.training,
            **kwargs,
        )

        if (
            self.teacher_model is not None
            and labels is not None
            and self.training
            and bool(getattr(self, "_teacher_distill_enabled", True))
        ):
            with torch.inference_mode():
                if hasattr(self.teacher_model, "early_exit_disabled"):
                    with self.teacher_model.early_exit_disabled():
                        teacher_outputs = self.teacher_model(pixel_values=pixel_values)
                else:
                    teacher_outputs = self.teacher_model(pixel_values=pixel_values)
                teacher_logits = teacher_outputs.logits
        else:
            teacher_logits = None

        sequence_output = outputs.last_hidden_state
        exit_outputs = outputs.exit_outputs
        exit_logits = outputs.exit_logits

        if exit_logits is None:
            cls_logits = self.cls_classifier(sequence_output[:, 0, :])
            distillation_logits = self.distillation_classifier(sequence_output[:, 1, :])
            logits = (cls_logits + distillation_logits) / 2
        else:
            logits = exit_logits
            cls_logits = None
            distillation_logits = None

        loss, loss_dict = torch.tensor(0.0, device=sequence_output.device), None

        if labels is not None:
            if self.training:
                loss, loss_dict = self.compute_loss(labels, logits, exit_outputs, teacher_logits)
            else:
                loss = F.cross_entropy(logits, labels) if labels is not None else None

        return DeiTHighwayImageClassifierWithTeacherOutput(
            logits=(logits, outputs.exit_layer),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            loss=loss,
            loss_dict=loss_dict,
            exit_outputs=exit_outputs if return_exit_outputs else None,
        )
