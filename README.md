# Amortized-Precision Quantization for Early-Exit Vision Transformers

Rui Fang, Hsi-Wen Chen, and Ming-Syan Chen · NeurIPS 2026 · [arXiv:2605.07317](https://arxiv.org/abs/2605.07317)

Official PyTorch implementation of **MAQEE** for early-exit Vision Transformer image classification, including the three-stage training and bi-level Amortized-Precision Quantization (APQ) search pipeline and Route-A packed GPU deployment.

| Dataset | Backbone | Exit blocks (one-based) | Target accuracy | Config directory |
| --- | --- | --- | --- | --- |
| CIFAR-100 | ViT-B | 4, 6, 8, 10 | 87% | `configs/cifar/vit` |
| CIFAR-100 | DeiT-B | 4, 6, 8, 10 | 87% | `configs/cifar/deit` |
| CIFAR-100 | Swin-B | 2, 4, 14, 20 | 87% | `configs/cifar/swin` |
| ImageNet-1K | ViT-B | 4, 6, 8, 10 | 79% | `configs/imagenet/vit` |
| ImageNet-1K | ViT-L | 8, 12, 16, 20 | 79% | `configs/imagenet/vit_large` |

## Installation

Use Python 3.12 and `uv`. The `cu128` extra installs PyTorch and torchvision with CUDA 12.8 support; Route-A packed GPU inference requires CUDA and Triton.

```bash
uv sync --extra cu128
```

Run commands from the repository root. Provide access to the datasets and Hugging Face models named in the configs. For local ImageNet-1K data, pass `data.local_dataset_path=/path/to/imagenet` as a CLI override. For CIFAR-100 DeiT-B, replace `<deit-cifar100-teacher>` in `configs/cifar/deit/shared.yaml` (or override `model.teacher_model_ckpt=...`).

## Config Validation

Each experiment config imports its directory's `shared.yaml`. Validate merged configurations before running:

```bash
uv run --extra cu128 maqee validate-config configs/cifar/vit/stage{1,2,3}.yaml
```

## Training & Bi-Level Search

The example below runs CIFAR-100 with ViT-B. Replace `<stage1-run>` and `<stage2-run>` in downstream configs (or pass dotted CLI overrides such as `training.seed=777`):

1. **Stage 1**: Train the full-precision early-exit backbone and intermediate exit heads.
2. **Stage 2**: Quantize to uniform W4A4 and recover with quantization-aware training.
3. **Stage 3**: Alternate self-distillation recovery, threshold search, and discrete bit-width allocation for up to 10 rounds (starting from round 0).

```bash
uv run --extra cu128 maqee train-fp configs/cifar/vit/stage1.yaml
uv run --extra cu128 maqee train-spq configs/cifar/vit/stage2.yaml
uv run --extra cu128 maqee search-mpq configs/cifar/vit/stage3.yaml
```

Among threshold policies meeting the accuracy target, search minimizes expected bit operations (BOPs), breaking ties by boundary sensitivity risk (BSR, margin 0.02), exit loss, and accuracy overshoot. Dynamic programming allocates 3–6 weight bits per block subject to an exact total budget of 4 bits per block on average, with activations fixed at 4 bits.

## Evaluation

Update the checkpoint paths in `infer.yaml` before evaluating a Stage 2 checkpoint. Stage 3 records the selected round, bit allocation, and thresholds in `mpq_best_selection.json` and `deployment_manifest.json`.

```bash
uv run --extra cu128 maqee eval configs/cifar/vit/infer.yaml
```

## Route-A GPU Deployment

Route A packs logical W2–W4 weights into packed INT4 containers and W5–W8 weights into INT8 containers while keeping activations at A4. Set `ROUND` to the selected Stage 3 round directory and `BITS` to its comma-separated per-layer weight bits:

```bash
uv run --extra cu128 maqee deploy-export-route-a "$ROUND/model.safetensors" out/route_a \
  --bits "$BITS" --exit-layers 4,6,8,10
uv run --extra cu128 maqee deploy-inspect out/route_a
uv run --extra cu128 maqee deploy-benchmark-model "$ROUND" out/route_a \
  --bits "$BITS" --segment-runtime --cuda-graphs
```

## Citation

```bibtex
@inproceedings{fang2026maqee,
  title = {Amortized-Precision Quantization for Early-Exit Vision Transformers},
  author = {Fang, Rui and Chen, Hsi-Wen and Chen, Ming-Syan},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://arxiv.org/abs/2605.07317}
}
```

## Acknowledgments

This implementation builds on [LGViT](https://github.com/falcon-xu/LGViT) and [PTQ4ViT](https://github.com/hahnyuan/PTQ4ViT).
