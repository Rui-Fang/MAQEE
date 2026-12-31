from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from loguru import logger
from transformers.modeling_outputs import ImageClassifierOutput
from transformers.models.vit.modeling_vit import ViTForImageClassification, ViTModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import check_model_inputs

from ..common import (
    ExitOutput,
    HighwayClassificationMixin,
    HighwayEncoderMixin,
    HighwayModelOutput,
    HighwayModelOutputWithPooling,
    maybe_cast_tensor_dtype,
    prepare_head_mask,
)
from ..common.highway_mixin import select_posthoc_exit
from .configuration_highway_vit import ViTHighwayConfig
from .highway_modules import ViTAttnHighway, ViTConvHighway, ViTLinearHighway
from .transformers_v5_compat import ViTEncoder


@dataclass
class ViTHighwayImageClassifierWithTeacherOutput(ImageClassifierOutput):
    loss: Optional[torch.FloatTensor] = None
    loss_dict: Optional[List[Dict[str, float]]] = None
    exit_outputs: Optional[ExitOutput] = None


class ViTHighwayEncoder(ViTEncoder, HighwayEncoderMixin):
    def __init__(self, config: ViTHighwayConfig):
        ViTEncoder.__init__(self, config)
        self._init_highway_components(config)

    def _init_highway_modules(self):
        config = self.config
        highway_type = config.highway_type.lower()
        if not hasattr(self, "position_exits") or not self.position_exits:
            self.highway = None
            return
        num_exits = max(self.position_exits.values()) + 1

        if highway_type == "linear":
            self.highway = nn.ModuleList([ViTLinearHighway(config) for _ in range(num_exits)])
        elif "lgvit" in highway_type:
            layernorm = "ln" in highway_type
            self.highway = nn.ModuleList(
                [
                    ViTConvHighway(config, layernorm=layernorm, use_proj=True),
                    ViTConvHighway(config, layernorm=layernorm, use_proj=False),
                    ViTAttnHighway(config, layernorm=layernorm, sr_ratio=2),
                    ViTAttnHighway(config, layernorm=layernorm, sr_ratio=3),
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
            layer_outputs = layer_module(hidden_states)
            hidden_states = layer_outputs

            if i + 1 in self.position_exits and self.highway is not None:
                highway_idx = self.position_exits[i + 1]
                highway_logits, highway_hidden_states = self.highway[highway_idx](hidden_states)
                if store_hidden_states:
                    all_highway_hidden_states = all_highway_hidden_states + (highway_hidden_states,)
                all_highway_logits = all_highway_logits + (highway_logits,)

                exit_score = self.score_func(highway_logits)
                all_scores = all_scores + (exit_score,)

                if not self.training and not return_exit_outputs:
                    if (exit_score >= self.early_exit_threshold[highway_idx]).all():
                        exit_logits = highway_logits
                        break
            training_max_layer = getattr(self, "training_max_layer", None)
            if self.training and training_max_layer is not None and i + 1 >= int(training_max_layer):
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


class ViTHighwayModel(ViTModel):
    def __init__(self, config: ViTHighwayConfig, add_pooling_layer: bool = True, use_mask_token: bool = False):
        ViTModel.__init__(self, config, add_pooling_layer, use_mask_token)

        # Quantized checkpoints use encoder.layer instead of layers.
        if hasattr(self, "layers"):
            del self.layers
        self.encoder = ViTHighwayEncoder(config)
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


class ViTHighwayForImageClassification(ViTForImageClassification, HighwayClassificationMixin):
    config: ViTHighwayConfig
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    _no_split_modules = ["ViTLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    @property
    def main_model(self):
        return self.vit

    @main_model.setter
    def main_model(self, model):
        self.vit = model

    def __init__(self, config: ViTHighwayConfig):
        super().__init__(config)
        self.vit = ViTHighwayModel(config, add_pooling_layer=False)
        self._init_exit_positions()
        self.model_type = config.backbone.lower()
        self._posthoc_eval_enabled = True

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
        return self.vit.encoder.position_exits

    @property
    def exit_threshold(self) -> List[float]:
        return self.vit.encoder.early_exit_threshold

    @exit_threshold.setter
    def exit_threshold(self, thresholds):
        self.vit.encoder.set_early_exit_threshold(thresholds)

    @property
    def total_layers(self) -> int:
        return self.config.num_hidden_layers

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        interpolate_pos_encoding: bool = False,
        return_exit_outputs: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> ViTHighwayImageClassifierWithTeacherOutput:
        explicit_exit_outputs = bool(return_exit_outputs)
        posthoc_eval = (
            not self.training
            and bool(getattr(self, "_posthoc_eval_enabled", True))
            and not explicit_exit_outputs
        )
        outputs: HighwayModelOutputWithPooling = self.vit(
            pixel_values,
            head_mask=head_mask,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_exit_outputs=explicit_exit_outputs or self.training or posthoc_eval,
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

        if self.training and bool(getattr(self, "_skip_frozen_backbone_loss", False)):
            if exit_outputs is None or not exit_outputs.all_highway_logits:
                raise RuntimeError("Frozen-depth training requires at least one highway exit output.")
            logits = exit_outputs.all_highway_logits[-1]
        elif exit_logits is None:
            logits = self.classifier(sequence_output[:, 0, :])
        else:
            logits = exit_logits
        reported_exit_layer = outputs.exit_layer
        compact_posthoc_payload = None

        if posthoc_eval:
            if exit_outputs is None:
                raise RuntimeError("Post-hoc validation requires complete exit outputs.")
            final_logits = logits
            logits, reported_exit_layer = select_posthoc_exit(
                highway_logits=exit_outputs.all_highway_logits,
                final_logits=final_logits,
                highway_scores=exit_outputs.all_scores,
                thresholds=self.exit_threshold,
                exit_layers=self.sorted_exit_layers,
                final_layer=self.total_layers,
                patience=int(getattr(self, "mcqueen_patience", 1)),
            )
            if bool(getattr(self, "_posthoc_sweep_metrics_enabled", False)):
                highway_predictions = torch.stack(
                    [head_logits.argmax(dim=-1) for head_logits in exit_outputs.all_highway_logits],
                    dim=1,
                )
                highway_scores = torch.stack(exit_outputs.all_scores, dim=1)
                if highway_scores.ndim == 3 and highway_scores.shape[-1] == 1:
                    highway_scores = highway_scores.squeeze(-1)
                compact_posthoc_payload = (
                    highway_predictions,
                    highway_scores,
                    final_logits.argmax(dim=-1),
                )

        loss, loss_dict = torch.tensor(0.0, device=sequence_output.device), None

        if labels is not None:
            if self.training:
                loss, loss_dict = self.compute_loss(labels, logits, exit_outputs, teacher_logits)
            else:
                loss = F.cross_entropy(logits, labels)

        metric_logits = (logits, reported_exit_layer)
        if compact_posthoc_payload is not None:
            metric_logits = (*metric_logits, *compact_posthoc_payload)

        return ViTHighwayImageClassifierWithTeacherOutput(
            logits=metric_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            loss=loss,
            loss_dict=loss_dict,
            exit_outputs=exit_outputs if return_exit_outputs else None,
        )
