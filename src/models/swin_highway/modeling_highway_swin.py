import ast
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
from loguru import logger
from torch.nn import functional as F  # noqa: N812
from transformers.models.swin.modeling_swin import (
    SwinEncoder,
    SwinEncoderOutput,
    SwinForImageClassification,
    SwinImageClassifierOutput,
    SwinModel,
    SwinModelOutput,
    SwinPatchMerging,
    SwinStage,
)

from ..common import (
    ExitOutput,
    HighwayClassificationMixin,
    HighwayEncoderMixin,
    HighwayOutput,
    AutoMergeOutputMixin,
    prepare_head_mask,
)
from .highway_modules_swin import SwinAttnHighway, SwinConvHighway, SwinLinearHighway
from dataclasses import dataclass


def _parse_position_exits(position_exits) -> Dict[int, int]:
    """Normalize raw exit positions into a global layer→exit-index mapping."""
    if position_exits is None:
        return {}

    if isinstance(position_exits, str):
        try:
            position_exits = ast.literal_eval(position_exits)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Could not parse position_exits string: {position_exits}") from exc

    if isinstance(position_exits, dict):
        return {int(k): int(v) for k, v in position_exits.items()}

    if isinstance(position_exits, (list, tuple)):
        sorted_positions = sorted(int(p) for p in position_exits)
        return {pos: idx for idx, pos in enumerate(sorted_positions)}

    raise TypeError(f"Unsupported type for position_exits: {type(position_exits)}")


@dataclass
class SwinHighwayImageClassifierOutput(SwinImageClassifierOutput):
    loss_dict: Optional[List[Dict[str, float]]] = None
    exit_outputs: Optional[ExitOutput] = None


class SwinHighwayModelOutput(AutoMergeOutputMixin, SwinModelOutput, HighwayOutput):
    pass


class SwinHighwayEncoderOutput(AutoMergeOutputMixin, SwinEncoderOutput, HighwayOutput):
    pass


class SwinHighwayStage(SwinStage, HighwayEncoderMixin):
    def __init__(self, stage: int, *args, **kwargs) -> None:
        SwinStage.__init__(self, *args, **kwargs)
        self.stage = stage
        self.previous_layer_num = sum(self.config.depths[:stage])
        self._init_highway_components(self.config)

    def _set_early_exit_position(self):
        parsed_positions = getattr(self.config, "_parsed_position_exits", None)
        if parsed_positions is None:
            parsed_positions = _parse_position_exits(getattr(self.config, "position_exits", None))
            setattr(self.config, "_parsed_position_exits", parsed_positions)

        if not parsed_positions:
            self.position_exits = {}
            self.global_position_exits = {}
            self.stage_exit_global_indices: List[int] = []
            self.num_early_exits = 0
            return

        stage_start = self.previous_layer_num + 1
        stage_end = self.previous_layer_num + len(self.blocks)

        stage_positions = [pos for pos in sorted(parsed_positions.keys()) if stage_start <= pos <= stage_end]

        self.stage_exit_global_indices = [parsed_positions[pos] for pos in stage_positions]
        self.global_position_exits = {pos: parsed_positions[pos] for pos in stage_positions}
        self.position_exits = {
            pos - self.previous_layer_num: local_idx for local_idx, pos in enumerate(stage_positions)
        }
        self.num_early_exits = len(stage_positions)

    def _init_highway_modules(self):
        """Initialize highway exit modules based on config"""
        config = self.config
        highway_type = config.highway_type.lower()
        stage_exit_count = getattr(self, "num_early_exits", 0)

        if stage_exit_count == 0:
            self.highway = None
            return
        match highway_type:
            case "linear":
                if self.stage == 0 or self.stage == 1:
                    candidates = [
                        SwinLinearHighway(config, stage=self.stage),
                    ]
                elif self.stage == 2:
                    candidates = [
                        SwinLinearHighway(config, stage=self.stage),
                        SwinLinearHighway(config, stage=self.stage),
                    ]
                else:
                    candidates = []
                modules = candidates[:stage_exit_count]

            case "lgvit" | "lgvit_ln":
                layernorm = "ln" in highway_type
                if self.stage == 0 or self.stage == 1:
                    candidates = [
                        SwinConvHighway(config, stage=self.stage, layernorm=layernorm, use_proj=(self.stage == 0)),
                    ]

                elif self.stage == 2:
                    candidates = [
                        SwinAttnHighway(config, stage=self.stage, layernorm=layernorm, sr_ratio=2),
                        SwinAttnHighway(config, stage=self.stage, layernorm=layernorm, sr_ratio=3),
                    ]
                else:
                    candidates = []

                if stage_exit_count > len(candidates):
                    raise ValueError(
                        f"Stage {self.stage} requires {stage_exit_count} highway exits but only {len(candidates)} "
                        f"are defined for highway_type={highway_type}."
                    )

                modules = candidates[:stage_exit_count]
            case _:
                self.highway = None
                logger.warning("No highway module initialized.")
                return

        self.highway = nn.ModuleList(modules)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: tuple[int, int],
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = False,
        always_partition: Optional[bool] = False,
        return_exit_outputs: Optional[bool] = False,
    ) -> tuple[torch.Tensor]:
        height, width = input_dimensions

        all_highway_logits = ()
        all_highway_hidden_states = ()
        all_scores = ()

        store_hidden_states = bool(return_exit_outputs) and (not self.training)

        exit_logits = None
        for i, layer_module in enumerate(self.blocks):
            layer_head_mask = head_mask[i] if head_mask is not None else None

            layer_outputs = layer_module(
                hidden_states, input_dimensions, always_partition=always_partition, head_mask=layer_head_mask
            )

            if self.highway is not None and i + 1 in self.position_exits:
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

            hidden_states = layer_outputs[0]

        hidden_states_before_downsampling = hidden_states
        if self.downsample is not None:
            height_downsampled, width_downsampled = (height + 1) // 2, (width + 1) // 2
            output_dimensions = (height, width, height_downsampled, width_downsampled)
            hidden_states = self.downsample(hidden_states_before_downsampling, input_dimensions)
        else:
            output_dimensions = (height, width, height, width)

        stage_outputs = (hidden_states, hidden_states_before_downsampling, output_dimensions)

        exit_layer = torch.tensor(i + 1 + self.previous_layer_num, device=hidden_states.device)
        exit_outputs = (
            ExitOutput(
                all_highway_logits=all_highway_logits,
                all_highway_hidden_states=all_highway_hidden_states if store_hidden_states else (),
                all_scores=all_scores,
            )
            if return_exit_outputs
            else None
        )

        if output_attentions:
            raise NotImplementedError("Currently we do not support output_attentions.")
        return stage_outputs + ((exit_logits, exit_layer, exit_outputs),)


class SwinHighwayEncoder(SwinEncoder):
    def __init__(self, config, grid_size):
        super().__init__(config, grid_size)
        self.num_layers = len(config.depths)
        self.config = config
        self.position_exits = _parse_position_exits(getattr(config, "position_exits", None))
        setattr(self.config, "_parsed_position_exits", self.position_exits)
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, sum(config.depths), device="cpu")]
        self.layers = nn.ModuleList(
            [
                SwinHighwayStage(
                    config=config,
                    dim=int(config.embed_dim * 2**i_layer),
                    input_resolution=(grid_size[0] // (2**i_layer), grid_size[1] // (2**i_layer)),
                    depth=config.depths[i_layer],
                    num_heads=config.num_heads[i_layer],
                    drop_path=dpr[sum(config.depths[:i_layer]) : sum(config.depths[: i_layer + 1])],
                    downsample=SwinPatchMerging if (i_layer < self.num_layers - 1) else None,
                    stage=i_layer,
                )
                for i_layer in range(self.num_layers)
            ]
        )

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: tuple[int, int],
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = False,
        output_hidden_states: Optional[bool] = False,
        output_hidden_states_before_downsampling: Optional[bool] = False,
        always_partition: Optional[bool] = False,
        return_dict: Optional[bool] = True,
        return_exit_outputs=None,
    ) -> Union[tuple, SwinHighwayEncoderOutput]:
        """Modified from transformers.models.swin.modeling_swin.SwinEncoder.forward"""
        assert not output_hidden_states and not output_attentions, (
            "Currently we do not support output_hidden_states and output_attentions."
        )

        all_highway_logits = ()
        all_highway_hidden_states = ()
        all_scores = ()
        exit_logits = None
        exit_layer = None

        for i, layer_module in enumerate(self.layers):
            layer_head_mask = head_mask[i] if head_mask is not None else None

            layer_outputs = layer_module(
                hidden_states,
                input_dimensions,
                layer_head_mask,
                output_attentions,
                always_partition,
                return_exit_outputs,
            )

            hidden_states = layer_outputs[0]
            output_dimensions = layer_outputs[2]
            exit_tuple = layer_outputs[-1]
            exit_logits, exit_layer, exit_outputs = exit_tuple if exit_tuple is not None else (None, None, None)

            if return_exit_outputs:
                all_highway_logits += exit_outputs.all_highway_logits
                all_highway_hidden_states += exit_outputs.all_highway_hidden_states
                all_scores += exit_outputs.all_scores

            if exit_logits is not None:
                break
            input_dimensions = (output_dimensions[-2], output_dimensions[-1])

        if not return_dict:
            raise NotImplementedError("Currently we only support return_dict=True.")

        return SwinHighwayEncoderOutput(
            last_hidden_state=hidden_states,
            hidden_states=None,
            attentions=None,
            reshaped_hidden_states=None,
            exit_logits=exit_logits,
            exit_layer=exit_layer,
            exit_outputs=ExitOutput(
                all_highway_logits=all_highway_logits,
                all_highway_hidden_states=all_highway_hidden_states,
                all_scores=all_scores,
            )
            if return_exit_outputs
            else None,
        )


class SwinHighwayModel(SwinModel):
    def __init__(self, config, add_pooling_layer=True, use_mask_token=False):
        super().__init__(config, add_pooling_layer, use_mask_token)
        self.encoder = SwinHighwayEncoder(config, self.embeddings.patch_grid)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.BatchNorm2d):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
        return_dict: Optional[bool] = None,
        return_exit_outputs: Optional[bool] = None,
    ) -> Union[tuple, SwinModelOutput]:
        r"""
        bool_masked_pos (`torch.BoolTensor` of shape `(batch_size, num_patches)`, *optional*):
            Boolean masked positions. Indicates which patches are masked (1) and which aren't (0).
        """

        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        head_mask = prepare_head_mask(self, head_mask, len(self.config.depths))

        embedding_output, input_dimensions = self.embeddings(
            pixel_values,
            bool_masked_pos=bool_masked_pos,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        encoder_outputs = self.encoder(
            embedding_output,
            input_dimensions,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            return_exit_outputs=return_exit_outputs,
        )

        if encoder_outputs.exit_logits is None:
            sequence_output = encoder_outputs.last_hidden_state
            sequence_output = self.layernorm(sequence_output)

            pooled_output = None
            if self.pooler is not None:
                pooled_output = self.pooler(sequence_output.transpose(1, 2))
                pooled_output = torch.flatten(pooled_output, 1)
        else:
            sequence_output = None
            pooled_output = None

        if not return_dict:
            raise NotImplementedError("Currently we only support return_dict=True.")

        return SwinHighwayModelOutput(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
            reshaped_hidden_states=encoder_outputs.reshaped_hidden_states,
            exit_logits=encoder_outputs.exit_logits,
            exit_layer=encoder_outputs.exit_layer,
            exit_outputs=encoder_outputs.exit_outputs if return_exit_outputs else None,
        )


class SwinHighwayForImageClassification(SwinForImageClassification, HighwayClassificationMixin):
    base_model_prefix = "swin"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    _no_split_modules = ["SwinHighwayStage"]

    def __init__(self, config):
        config.keys_to_ignore_at_inference = ["exit_outputs", "loss_dict"]
        super().__init__(config)
        self.swin = SwinHighwayModel(config)
        if isinstance(config.threshold, (list, tuple)):
            self.exit_threshold = config.threshold
        logger.info(f"Exit Positions: {self.position_exits}")
        self.sorted_exit_layers = sorted(self.position_exits.keys())
        self.register_buffer("highway_weights", self._calc_highway_weights())
        self.post_init()
        self.model_type = config.backbone.lower()

    def _calc_highway_weights(self):
        exit_layers = sorted(self.position_exits.keys())
        if not exit_layers:
            return torch.empty(0)

        weights = torch.tensor(exit_layers, dtype=torch.float32)
        total = weights.sum()
        if total <= 0:
            return torch.ones_like(weights)

        return weights / total * len(exit_layers)

    @property
    def main_model(self):
        return self.swin

    @main_model.setter
    def main_model(self, model):
        self.swin = model

    @property
    def position_exits(self) -> Dict[int, int]:
        encoder = getattr(self.swin, "encoder", None)
        if encoder is None:
            return {}
        return dict(getattr(encoder, "position_exits", {}))

    @property
    def exit_threshold(self) -> List[float]:
        thresholds = [self.swin.encoder.layers[i].early_exit_threshold for i in range(len(self.swin.encoder.layers))]
        return [th for sublist in thresholds for th in sublist]

    @exit_threshold.setter
    def exit_threshold(self, thresholds):
        total_exits = sum(layer.num_early_exits for layer in self.swin.encoder.layers)

        if total_exits == 0:
            return

        if isinstance(thresholds, (float, int)):
            thresholds = [float(thresholds)] * total_exits

        thresholds = list(thresholds)
        if len(thresholds) < total_exits:
            raise ValueError(f"Provided {len(thresholds)} thresholds but {total_exits} exits are configured.")

        exit_head_num = 0
        for i in range(len(self.swin.encoder.layers)):
            layer = self.swin.encoder.layers[i]
            layer.early_exit_threshold = thresholds[exit_head_num : layer.num_early_exits + exit_head_num]
            exit_head_num += layer.num_early_exits

    @property
    def total_layers(self) -> int:
        """Get total number of layers"""
        return sum(self.swin.encoder.config.depths)

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
        return_dict: Optional[bool] = None,
        return_exit_outputs: Optional[bool] = False,
    ) -> Union[tuple, SwinImageClassifierOutput]:
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        outputs: SwinHighwayModelOutput = self.swin(
            pixel_values,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_dict=return_dict,
            return_exit_outputs=return_exit_outputs or self.training,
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

        exit_outputs = outputs.exit_outputs
        exit_logits = outputs.exit_logits

        if exit_logits is None:
            pooled_output = outputs.pooler_output
            logits = self.classifier(pooled_output)
        else:
            logits = exit_logits

        loss, loss_dict = torch.tensor(0.0, device=pixel_values.device), None

        if labels is not None:
            if self.training:
                loss, loss_dict = self.compute_loss(labels, logits, exit_outputs, teacher_logits)
            else:
                loss = F.cross_entropy(logits, labels) if labels is not None else None

        return SwinHighwayImageClassifierOutput(
            loss=loss,
            logits=(logits, outputs.exit_layer),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            reshaped_hidden_states=outputs.reshaped_hidden_states,
            loss_dict=loss_dict,
            exit_outputs=outputs.exit_outputs if return_exit_outputs else None,
        )
