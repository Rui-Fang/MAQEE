from dataclasses import dataclass
from typing import Optional

import torch
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, ModelOutput


class AutoMergeOutputMixin:
    def __init__(self, *args, **kwargs):
        all_fields = set()
        for base in self.__class__.__mro__:
            fields = getattr(base, "__dataclass_fields__", {})
            all_fields.update(fields)

        if args:
            for field, value in zip(all_fields, args):
                kwargs[field] = value

        for field in all_fields:
            value = kwargs.get(field, None)
            setattr(self, field, value)
        self._fields = all_fields


@dataclass
class ExitOutput(ModelOutput):
    all_highway_logits: Optional[tuple[torch.FloatTensor]] = None
    all_highway_hidden_states: Optional[tuple[torch.FloatTensor]] = None
    all_scores: Optional[tuple[torch.Tensor]] = None


@dataclass
class HighwayOutput(ModelOutput):
    exit_logits: Optional[torch.FloatTensor] = None
    exit_layer: Optional[torch.LongTensor] = None
    exit_outputs: Optional[ExitOutput] = None
    exit_predictions: Optional[object] = None


@dataclass
class HighwayModelOutput(AutoMergeOutputMixin, BaseModelOutput, HighwayOutput):
    exit_logits: Optional[torch.FloatTensor] = None
    exit_layer: Optional[torch.LongTensor] = None
    exit_outputs: Optional[ExitOutput] = None


@dataclass
class HighwayModelOutputWithPooling(AutoMergeOutputMixin, BaseModelOutputWithPooling, HighwayOutput):
    pass
