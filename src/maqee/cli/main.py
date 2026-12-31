from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

from maqee.utils.runtime import patched_argv


COMMANDS = {
    "train-fp": "maqee.workflows.train_fp",
    "train-spq": "maqee.workflows.train_spq",
    "search-mpq": "maqee.workflows.search_mpq",
    "eval": "maqee.workflows.evaluate",
    "export-layer-bank": "maqee.workflows.export_layer_bank",
    "pre-quantize": "maqee.workflows.pre_quantize",
    "train-mcqueen": "maqee.workflows.train_mcqueen",
    "train-quee": "maqee.workflows.train_quee",
}

UTILITY_COMMANDS = {"validate-config"}
DEPLOY_COMMANDS = {
    "deploy-export-route-a",
    "deploy-inspect",
    "deploy-benchmark",
    "deploy-benchmark-model",
}


def _looks_like_config(value: str | None) -> bool:
    return bool(value and value.endswith((".yaml", ".yml", ".json")))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maqee")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in COMMANDS:
        sub = subparsers.add_parser(command)
        sub.add_argument("config", nargs="?")
        sub.add_argument("overrides", nargs=argparse.REMAINDER)

    validate = subparsers.add_parser("validate-config")
    validate.add_argument("configs", nargs="+")

    export = subparsers.add_parser("deploy-export-route-a")
    export.add_argument("checkpoint")
    export.add_argument("output")
    export.add_argument("--bits", required=True, help="Per-encoder-layer logical weight bits.")
    export.add_argument("--exit-layers", default="", help="Comma-separated 1-based exit layers.")
    export.add_argument("--activation-bits", type=int, default=4)
    export.add_argument("--default-weight-bits", type=int, default=4)
    export.add_argument("--overwrite", action="store_true")

    inspect = subparsers.add_parser("deploy-inspect")
    inspect.add_argument("artifact")

    benchmark = subparsers.add_parser("deploy-benchmark")
    benchmark.add_argument("artifact")
    benchmark.add_argument("--module", required=True)
    benchmark.add_argument("--batch-size", type=int, default=1)
    benchmark.add_argument("--tokens", type=int, default=197)
    benchmark.add_argument("--warmup", type=int, default=20)
    benchmark.add_argument("--iterations", type=int, default=100)
    benchmark.add_argument("--device", default="cuda")

    model_benchmark = subparsers.add_parser("deploy-benchmark-model")
    model_benchmark.add_argument("stage")
    model_benchmark.add_argument("artifact")
    model_benchmark.add_argument("--bits", required=True)
    model_benchmark.add_argument(
        "--policy",
        choices=(
            "none",
            "qkv",
            "qkv-w4",
            "mlp",
            "mlp-w4",
            "outputs",
            "outputs-w4",
            "all-linears",
            "hybrid",
            "hybrid-w4",
            "hybrid-outputs",
            "hybrid-all-linears",
            "all",
        ),
        default="hybrid-all-linears",
    )
    model_benchmark.add_argument("--threshold", type=float)
    model_benchmark.add_argument("--warmup", type=int, default=20)
    model_benchmark.add_argument("--iterations", type=int, default=100)
    model_benchmark.add_argument("--device", default="cuda")
    model_benchmark.add_argument("--segment-runtime", action="store_true")
    model_benchmark.add_argument("--cuda-graphs", action="store_true")

    return parser


def run_deploy_command(args: argparse.Namespace) -> None:
    import json

    if args.command == "deploy-export-route-a":
        from maqee.deploy import export_route_a_artifact

        manifest = export_route_a_artifact(
            args.checkpoint,
            args.output,
            logical_bits=args.bits,
            exit_layers=args.exit_layers,
            activation_bits=args.activation_bits,
            default_weight_bits=args.default_weight_bits,
            overwrite=args.overwrite,
        )
        print(json.dumps(manifest, indent=2))
        return

    if args.command == "deploy-inspect":
        from maqee.deploy import RouteAArtifact

        artifact = RouteAArtifact(args.artifact)
        manifest = artifact.manifest
        summary = {
            "format": manifest["format"],
            "version": manifest["version"],
            "activation_bits": manifest["activation_bits"],
            "logical_bits_by_layer": manifest["logical_bits_by_layer"],
            "container_bits_by_layer": manifest["container_bits_by_layer"],
            "exit_layers": manifest["exit_layers"],
            "segments": manifest["segments"],
            "module_count": len(manifest["modules"]),
            "kernel_counts": {},
            "packed_weight_bytes": manifest["storage"]["packed_weight_bytes"],
        }
        for module in manifest["modules"]:
            kernel = module["kernel"]
            summary["kernel_counts"][kernel] = summary["kernel_counts"].get(kernel, 0) + 1
        print(json.dumps(summary, indent=2))
        return

    if args.command == "deploy-benchmark":
        from maqee.deploy.route_a import benchmark_route_a_linear

        result = benchmark_route_a_linear(
            args.artifact,
            args.module,
            batch_size=args.batch_size,
            tokens=args.tokens,
            warmup=args.warmup,
            iterations=args.iterations,
            device=args.device,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "deploy-benchmark-model":
        import torch

        from maqee.deploy import ViTSegmentRuntime, load_route_a_vit

        model, report = load_route_a_vit(
            args.stage,
            args.artifact,
            logical_bits=args.bits,
            device=args.device,
            policy=args.policy,
            thresholds=args.threshold,
        )
        target_device = torch.device(args.device)
        image_size = int(getattr(model.config, "image_size", 224))
        sample = torch.randn(1, 3, image_size, image_size, device=target_device)
        runtime = (
            ViTSegmentRuntime(model, use_cuda_graph=args.cuda_graphs)
            if args.segment_runtime
            else None
        )

        def infer():
            return runtime(sample) if runtime is not None else model(pixel_values=sample)

        with torch.inference_mode():
            for _ in range(args.warmup):
                infer()
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                output = None
                for _ in range(args.iterations):
                    output = infer()
                end.record()
                end.synchronize()
                latency_ms = start.elapsed_time(end) / args.iterations
            else:
                import time

                started = time.perf_counter()
                output = None
                for _ in range(args.iterations):
                    output = infer()
                latency_ms = (time.perf_counter() - started) * 1000 / args.iterations
        if runtime is not None:
            logits, exit_layer = output.logits, output.exit_layer
        else:
            logits, exit_layer = output.logits
        result = {
            "policy": report["policy"],
            "replaced_modules": len(report["replaced"]),
            "fused_qkv_modules": len(report["fused_qkv"]),
            "skipped_modules": len(report["skipped"]),
            "latency_ms": latency_ms,
            "exit_layer": int(exit_layer),
            "prediction": int(logits.argmax(dim=-1)),
            "true_early_exit": report["true_early_exit_enabled"],
            "segment_runtime": runtime is not None,
            "cuda_graphs": bool(runtime is not None and args.cuda_graphs),
            "device": str(target_device),
        }
        print(json.dumps(result, indent=2))
        return

    raise ValueError(f"Unknown deployment command: {args.command}")


def validate_configs(paths: Sequence[str]) -> None:
    try:
        from maqee.config import load_sections
    except ImportError as exc:
        raise SystemExit("Config validation requires project dependencies to be installed.") from exc

    for path in paths:
        sections = load_sections(path)
        quant = sections.quant.quantization_approach if sections.quant is not None else "none"
        print(f"{path}: ok dataset={sections.data.dataset_name} backbone={sections.model.backbone} quant={quant}")


def dispatch(command: str, config: str | None = None, overrides: Sequence[str] = ()) -> None:
    workflow_module = COMMANDS[command]
    module = importlib.import_module(workflow_module)

    effective_overrides = list(overrides)
    effective_config = config
    if effective_config and not _looks_like_config(effective_config):
        effective_overrides = [effective_config, *effective_overrides]
        effective_config = None

    workflow_argv = [f"maqee {command}"]
    if effective_config:
        from maqee.config import load_sections

        load_sections(effective_config)
        workflow_argv.append(effective_config)
    workflow_argv.extend(effective_overrides)

    with patched_argv(workflow_argv):
        module.main()


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in UTILITY_COMMANDS:
        validate_configs(args.configs)
        return
    if args.command in DEPLOY_COMMANDS:
        run_deploy_command(args)
        return
    dispatch(args.command, args.config, args.overrides)


if __name__ == "__main__":
    main()
