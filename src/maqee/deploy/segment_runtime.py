from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class SegmentOutput:
    logits: torch.Tensor
    exit_layer: int | torch.Tensor


class _CapturedSegment:
    def __init__(
        self,
        fn: Callable[
            [torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ],
        sample: torch.Tensor,
        *,
        use_cuda_graph: bool,
        pool=None,
        clone_input: bool = True,
        autocast_dtype: torch.dtype | None = None,
    ):
        self.fn = fn
        self.use_cuda_graph = bool(use_cuda_graph)
        self.autocast_dtype = autocast_dtype
        self.static_input = sample.clone() if clone_input else sample
        self.graph = None
        if not self.use_cuda_graph:
            self.static_output = None
            return

        warm_stream = torch.cuda.Stream(device=sample.device)
        warm_stream.wait_stream(torch.cuda.current_stream(sample.device))
        with (
            torch.cuda.stream(warm_stream),
            torch.inference_mode(),
            torch.autocast(
                device_type="cuda",
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ),
        ):
            for _ in range(3):
                fn(self.static_input)
        torch.cuda.current_stream(sample.device).wait_stream(warm_stream)
        self.graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(self.graph, pool=pool),
            torch.inference_mode(),
            torch.autocast(
                device_type="cuda",
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ),
        ):
            self.static_output = fn(self.static_input)

    def __call__(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_cuda_graph:
            with torch.autocast(
                device_type=self.static_input.device.type,
                dtype=self.autocast_dtype,
                enabled=self.autocast_dtype is not None,
            ):
                return self.fn(value)
        # Adjacent graphs share the previous segment's output buffer.
        if value.data_ptr() != self.static_input.data_ptr():
            self.static_input.copy_(value)
        self.graph.replay()
        return self.static_output


class ViTSegmentRuntime:
    """Static segment executor for batch-1 MAQEE ViT early exit."""

    def __init__(
        self,
        model,
        *,
        batch_size: int = 1,
        use_cuda_graph: bool = True,
        compute_dtype: torch.dtype | None = None,
        compile_modules: bool = True,
    ):
        if int(batch_size) != 1:
            raise ValueError(
                "ViTSegmentRuntime currently optimizes latency-mode batch=1; "
                "throughput batching requires an exit-aware scheduler."
            )
        device = next(model.parameters()).device
        if device.type != "cuda" and use_cuda_graph:
            raise ValueError("CUDA Graph capture requires a CUDA model.")
        self.model = model
        self.device = device
        self.exit_layers = sorted(int(layer) for layer in model.position_exits)
        self.thresholds = [float(value) for value in model.exit_threshold]
        self.total_layers = int(model.total_layers)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.compute_dtype = compute_dtype
        if compute_dtype is not None and device.type != "cuda":
            raise ValueError("Mixed-precision segment execution currently requires CUDA.")
        self.compiled_modules = 0
        if compile_modules:
            compile_targets = [
                *list(model.vit.encoder.layer),
                *list(model.vit.encoder.highway),
            ]
            for module in compile_targets:
                module.forward = torch.compile(
                    module.forward,
                    backend="inductor",
                    fullgraph=False,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
            self.compiled_modules = len(compile_targets)

        image_size = int(getattr(model.config, "image_size", 224))
        hidden_size = int(model.config.hidden_size)
        patch_size = int(model.config.patch_size)
        tokens = (image_size // patch_size) ** 2 + 1
        image = torch.zeros(
            (1, 3, image_size, image_size),
            device=device,
            dtype=model.vit.embeddings.patch_embeddings.projection.weight.dtype,
        )
        hidden = torch.zeros((1, tokens, hidden_size), device=device, dtype=image.dtype)
        pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None

        self.segments: list[_CapturedSegment] = []
        start = 0
        boundaries = [*self.exit_layers, self.total_layers]
        sample = image
        for segment_index, end_one_based in enumerate(boundaries):
            end = int(end_one_based)
            is_first = segment_index == 0
            is_final = end == self.total_layers
            threshold = None if is_final else self.thresholds[segment_index]
            fn = self._make_segment(
                start,
                end,
                is_first=is_first,
                is_final=is_final,
                threshold=threshold,
            )
            segment = _CapturedSegment(
                fn,
                sample,
                use_cuda_graph=self.use_cuda_graph,
                pool=pool,
                clone_input=is_first,
                autocast_dtype=compute_dtype,
            )
            self.segments.append(segment)
            if self.use_cuda_graph:
                sample = segment.static_output[0]
            else:
                sample = hidden
            start = end

    def _make_segment(
        self,
        start: int,
        end: int,
        *,
        is_first: bool,
        is_final: bool,
        threshold: float | None,
    ):
        model = self.model
        layers = model.vit.encoder.layer
        highway_index = model.position_exits.get(end)

        def execute(
            value: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hidden = model.vit.embeddings(value) if is_first else value
            for layer_index in range(start, end):
                hidden = layers[layer_index](hidden)
            if is_final:
                normalized = model.vit.layernorm(hidden)
                logits = model.classifier(normalized[:, 0, :])
                should_exit = logits.new_ones((), dtype=torch.bool)
            else:
                logits, _ = model.vit.encoder.highway[highway_index](hidden)
                # Capture the confidence test in the graph to avoid launches at each exit.
                confidence = torch.softmax(logits.float(), dim=-1).amax(dim=-1)
                should_exit = (confidence >= threshold).all()
            return hidden, logits, should_exit

        return execute

    @torch.inference_mode()
    def __call__(self, pixel_values: torch.Tensor) -> SegmentOutput:
        hidden_or_image = pixel_values
        for index, segment in enumerate(self.segments):
            hidden_or_image, logits, should_exit = segment(hidden_or_image)
            if index == len(self.exit_layers):
                return SegmentOutput(logits=logits, exit_layer=self.total_layers)
            if bool(should_exit):
                return SegmentOutput(logits=logits, exit_layer=self.exit_layers[index])
        raise RuntimeError("Segment runtime exhausted its execution plan.")


class ViTCompactBatchRuntime:
    """Per-sample early exit with active-batch compaction between segments."""

    def __init__(self, model):
        self.model = model
        self.exit_layers = sorted(int(layer) for layer in model.position_exits)
        self.thresholds = [float(value) for value in model.exit_threshold]
        self.total_layers = int(model.total_layers)

    @torch.inference_mode()
    def __call__(self, pixel_values: torch.Tensor) -> SegmentOutput:
        batch_size = int(pixel_values.shape[0])
        num_labels = int(self.model.config.num_labels)
        output_logits = torch.empty(
            (batch_size, num_labels),
            device=pixel_values.device,
            dtype=self.model.classifier.weight.dtype,
        )
        output_layers = torch.full(
            (batch_size,),
            self.total_layers,
            device=pixel_values.device,
            dtype=torch.long,
        )
        active_indices = torch.arange(batch_size, device=pixel_values.device)
        hidden = self.model.vit.embeddings(pixel_values)
        start = 0

        for exit_index, end in enumerate(self.exit_layers):
            for layer_index in range(start, end):
                hidden = self.model.vit.encoder.layer[layer_index](hidden)
            highway_index = self.model.position_exits[end]
            logits, _ = self.model.vit.encoder.highway[highway_index](hidden)
            confidence = torch.softmax(logits.float(), dim=-1).amax(dim=-1)
            exiting = confidence >= self.thresholds[exit_index]
            if exiting.any():
                selected = active_indices[exiting]
                output_logits[selected] = logits[exiting]
                output_layers[selected] = end
            continuing = ~exiting
            if not continuing.any():
                return SegmentOutput(logits=output_logits, exit_layer=output_layers)
            hidden = hidden[continuing].contiguous()
            active_indices = active_indices[continuing]
            start = end

        for layer_index in range(start, self.total_layers):
            hidden = self.model.vit.encoder.layer[layer_index](hidden)
        normalized = self.model.vit.layernorm(hidden)
        final_logits = self.model.classifier(normalized[:, 0, :])
        output_logits[active_indices] = final_logits
        return SegmentOutput(logits=output_logits, exit_layer=output_layers)
