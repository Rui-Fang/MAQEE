from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger


@dataclass
class BOPsSwinConfig:
    image_size: int = 224
    patch_size: int = 4
    num_channels: int = 3
    num_classes: int = 1000
    embed_dim: int = 128
    depths: List[int] = field(default_factory=lambda: [2, 2, 18, 2])
    num_heads: List[int] = field(default_factory=lambda: [4, 8, 16, 32])
    window_size: int = 7
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    patch_merging: bool = True
    embedding_bits: Tuple[int, int] = (4, 4)
    stage_layer_bits: Optional[List[Tuple[int, int]]] = None
    final_classifier_bits: Tuple[int, int] = (4, 4)
    exit_head_configs: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def num_hidden_layers(self):
        return sum(self.depths)

    @property
    def transformer_layer_bits(self) -> List[Tuple[int, int]]:
        """Compatibility alias to behave like DeiT's `transformer_layer_bits`.

        Returns per-block (flattened) bits list with length == num_hidden_layers.
        Accepts that `stage_layer_bits` may be specified per-stage or per-block.
        """
        total_blocks = int(self.num_hidden_layers)
        bits = self.stage_layer_bits

        if bits is None:
            return [(4, 4)] * total_blocks

        bits_list = list(bits)
        if not bits_list:
            return [(4, 4)] * total_blocks

        if len(bits_list) == len(self.depths):
            expanded: List[Tuple[int, int]] = []
            for stage_bits, depth in zip(bits_list, self.depths):
                expanded.extend([stage_bits] * int(depth))
            bits_list = expanded

        if len(bits_list) < total_blocks:
            bits_list = bits_list + [bits_list[-1]] * (total_blocks - len(bits_list))
        elif len(bits_list) > total_blocks:
            bits_list = bits_list[:total_blocks]

        return bits_list

    @transformer_layer_bits.setter
    def transformer_layer_bits(self, value: List[Tuple[int, int]]) -> None:
        self.stage_layer_bits = value


class BopsSwinMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bops_config = BOPsSwinConfig()

    def _calculate_conv2d_bops(self, c_in, c_out, k_h, k_w, h_out, w_out, bits_w, bits_a, groups=1):
        macs = (c_out / groups) * c_in * k_h * k_w * h_out * w_out
        return macs * bits_w * bits_a

    def _calculate_linear_bops(self, in_features, out_features, seq_len, bits_w, bits_a):
        macs = seq_len * in_features * out_features
        return macs * bits_w * bits_a

    def _calculate_matmul_bops(self, seq_len_a, dim_common, seq_len_b, num_heads, bits_act1, bits_act2):
        macs = num_heads * seq_len_a * dim_common * seq_len_b
        return macs * bits_act1 * bits_act2

    def compute_bops(self, model_config, eval_exit_counts, is_early_exit_model=True):
        """
        Compute total BOPs and average BOPs per sample for Swin Transformer.
        Args:
            model_config: BOPsSwinConfig instance.
            eval_exit_counts: Dict mapping exit stage/block indices to counts.
            is_early_exit_model: bool, whether the model has early exits.
        Returns:
            Dict with total_bops, avg_bops_per_sample.
        """
        img_size = model_config.image_size
        patch_size = model_config.patch_size
        in_chans = model_config.num_channels
        num_classes = model_config.num_classes
        embed_dim = model_config.embed_dim
        depths = model_config.depths
        num_heads = model_config.num_heads
        window_size = model_config.window_size
        mlp_ratio = model_config.mlp_ratio
        embedding_bits = model_config.embedding_bits
        stage_layer_bits = model_config.stage_layer_bits or [(4, 4)] * sum(depths)
        final_classifier_bits = model_config.final_classifier_bits
        exit_configs = model_config.exit_head_configs

        depths = list(depths)
        total_blocks = sum(depths)
        if total_blocks == 0:
            logger.error("Swin configuration must include at least one transformer block.")
            return {"total_bops": 0, "avg_bops_per_sample": 0}

        if isinstance(num_heads, int):
            num_heads_per_stage = [num_heads] * len(depths)
        else:
            num_heads_per_stage = list(num_heads)
            if len(num_heads_per_stage) == 1:
                num_heads_per_stage *= len(depths)
            elif len(num_heads_per_stage) < len(depths):
                num_heads_per_stage.extend([num_heads_per_stage[-1]] * (len(depths) - len(num_heads_per_stage)))
            elif len(num_heads_per_stage) > len(depths):
                num_heads_per_stage = num_heads_per_stage[: len(depths)]

        if isinstance(window_size, int):
            window_sizes = [window_size] * len(depths)
        else:
            window_sizes = list(window_size)
            if len(window_sizes) == 1:
                window_sizes *= len(depths)
            elif len(window_sizes) < len(depths):
                window_sizes.extend([window_sizes[-1]] * (len(depths) - len(window_sizes)))
            elif len(window_sizes) > len(depths):
                window_sizes = window_sizes[: len(depths)]

        stage_layer_bits_list = list(stage_layer_bits)
        if len(stage_layer_bits_list) == len(depths):
            expanded_bits: List[Tuple[int, int]] = []
            for bits, depth in zip(stage_layer_bits_list, depths):
                expanded_bits.extend([bits] * depth)
            stage_layer_bits_list = expanded_bits
        elif len(stage_layer_bits_list) < total_blocks:
            last_bits = stage_layer_bits_list[-1] if stage_layer_bits_list else (4, 4)
            stage_layer_bits_list = stage_layer_bits_list + [last_bits] * (total_blocks - len(stage_layer_bits_list))
        elif len(stage_layer_bits_list) > total_blocks:
            stage_layer_bits_list = stage_layer_bits_list[:total_blocks]

        num_patches_h = img_size // patch_size
        num_patches_w = img_size // patch_size
        bops_embedding = self._calculate_conv2d_bops(
            in_chans, embed_dim, patch_size, patch_size, num_patches_h, num_patches_w, *embedding_bits
        )

        h, w = num_patches_h, num_patches_w
        c = embed_dim
        block_idx = 0
        backbone_bops_per_block: List[float] = []
        block_shapes: List[Tuple[int, int, int]] = []
        block_stage_indices: List[int] = []
        pre_block_extra_bops: Dict[int, float] = defaultdict(float)

        for stage_idx, (depth, nh, win_size) in enumerate(zip(depths, num_heads_per_stage, window_sizes)):
            if nh == 0:
                logger.error(f"Stage {stage_idx} has zero attention heads; skipping stage in BOPs computation.")
                continue
            win_size = int(win_size)
            num_windows_h = max(math.ceil(h / win_size), 1)
            num_windows_w = max(math.ceil(w / win_size), 1)
            num_windows = num_windows_h * num_windows_w
            seq_len = win_size * win_size
            spatial_tokens = h * w
            head_dim = c // nh

            for _ in range(depth):
                w_bit, a_bit = stage_layer_bits_list[min(block_idx, len(stage_layer_bits_list) - 1)]
                bops_qkv = self._calculate_linear_bops(c, 3 * c, num_windows * seq_len, w_bit, a_bit)
                bops_attn_scores = (
                    self._calculate_matmul_bops(seq_len, head_dim, seq_len, nh, a_bit, a_bit) * num_windows
                )
                bops_attn_context = (
                    self._calculate_matmul_bops(seq_len, seq_len, head_dim, nh, a_bit, a_bit) * num_windows
                )
                bops_attn_out = self._calculate_linear_bops(c, c, num_windows * seq_len, w_bit, a_bit)
                bops_attention = bops_qkv + bops_attn_scores + bops_attn_context + bops_attn_out

                mlp_hidden = int(c * mlp_ratio)
                bops_mlp1 = self._calculate_linear_bops(c, mlp_hidden, spatial_tokens, w_bit, a_bit)
                bops_mlp2 = self._calculate_linear_bops(mlp_hidden, c, spatial_tokens, w_bit, a_bit)
                backbone_bops_per_block.append(bops_attention + bops_mlp1 + bops_mlp2)

                block_shapes.append((h, w, c))
                block_stage_indices.append(stage_idx)
                block_idx += 1

            if stage_idx < len(depths) - 1 and model_config.patch_merging:
                out_h, out_w = h // 2, w // 2
                out_c = c * 2
                merge_bits = stage_layer_bits_list[min(block_idx, len(stage_layer_bits_list) - 1)]
                merge_w_bit, merge_a_bit = merge_bits
                bops_merge = self._calculate_linear_bops(4 * c, out_c, out_h * out_w, merge_w_bit, merge_a_bit)
                pre_block_extra_bops[block_idx + 1] += bops_merge
                h, w, c = out_h, out_w, out_c

        # Cumulative backbone BOPs per block (1-based index for blocks)
        cumulative_backbone_bops = [bops_embedding]
        running_sum = bops_embedding
        for idx, block_bops in enumerate(backbone_bops_per_block, start=1):
            running_sum += pre_block_extra_bops[idx]
            running_sum += block_bops
            cumulative_backbone_bops.append(running_sum)

        exit_head_bops_map = {}
        if is_early_exit_model:
            per_exit_head_bops: Dict[int, float] = {}
            for config in exit_configs:
                block_idx_1_based = config["transformer_layer_1_based"]
                if not (1 <= block_idx_1_based <= len(block_shapes)):
                    logger.error(
                        f"Invalid transformer_layer_1_based {block_idx_1_based} for exit head; total blocks = {len(block_shapes)}."
                    )
                    continue
                head_w_bit, head_a_bit = config["bits"]
                head_type = config["type"]
                h_blk, w_blk, c_blk = block_shapes[block_idx_1_based - 1]
                stage_idx = block_stage_indices[block_idx_1_based - 1]
                nh_blk = num_heads_per_stage[min(stage_idx, len(num_heads_per_stage) - 1)]
                nh_blk = max(nh_blk, 1)
                head_dim = c_blk // nh_blk

                current_head_bops = 0
                if head_type == "conv_v1":
                    current_head_bops += self._calculate_conv2d_bops(
                        c_blk, c_blk, 1, 1, h_blk, w_blk, head_w_bit, head_a_bit
                    )
                    current_head_bops += self._calculate_conv2d_bops(
                        c_blk, c_blk, 3, 3, h_blk, w_blk, head_w_bit, head_a_bit, groups=c_blk
                    )
                    current_head_bops += self._calculate_conv2d_bops(
                        c_blk, c_blk, 1, 1, h_blk, w_blk, head_w_bit, head_a_bit
                    )
                elif head_type == "conv_v2":
                    current_head_bops += self._calculate_conv2d_bops(
                        c_blk, c_blk, 1, 1, h_blk, w_blk, head_w_bit, head_a_bit
                    )
                    current_head_bops += self._calculate_conv2d_bops(
                        c_blk, c_blk, 1, 1, h_blk, w_blk, head_w_bit, head_a_bit
                    )
                elif head_type.startswith("sparse_attn"):
                    stride = int(head_type.split("_s")[-1])
                    s_sparse_h = max(math.ceil(h_blk / stride), 1)
                    s_sparse_w = max(math.ceil(w_blk / stride), 1)
                    s_sparse = s_sparse_h * s_sparse_w
                    current_head_bops += self._calculate_linear_bops(c_blk, 3 * c_blk, s_sparse, head_w_bit, head_a_bit)
                    current_head_bops += self._calculate_matmul_bops(
                        s_sparse, head_dim, s_sparse, nh_blk, head_a_bit, head_a_bit
                    )
                    current_head_bops += self._calculate_matmul_bops(
                        s_sparse, s_sparse, head_dim, nh_blk, head_a_bit, head_a_bit
                    )
                    current_head_bops += self._calculate_linear_bops(c_blk, c_blk, s_sparse, head_w_bit, head_a_bit)
                elif head_type.startswith("linear"):
                    current_head_bops += self._calculate_linear_bops(c_blk, num_classes, 1, head_w_bit, head_a_bit)
                current_head_bops += self._calculate_linear_bops(c_blk, num_classes, 1, head_w_bit, head_a_bit)
                per_exit_head_bops[block_idx_1_based] = current_head_bops

            cumulative = 0.0
            for k in sorted(per_exit_head_bops.keys()):
                cumulative += per_exit_head_bops[k]
                exit_head_bops_map[k] = cumulative

        final_clf_w_bit, final_clf_a_bit = final_classifier_bits
        bops_final_cls = self._calculate_linear_bops(c, num_classes, 1, final_clf_w_bit, final_clf_a_bit)

        total_samples = sum(eval_exit_counts.values())
        if total_samples == 0:
            return 0, 0, {}
        accumulated_total_bops = 0
        bops_per_exit_path = {}
        for reported_block_idx_1_based, count in eval_exit_counts.items():
            path_bops = 0
            if count == 0:
                continue
            if not (1 <= reported_block_idx_1_based <= total_blocks):
                logger.error(f"Invalid exit block idx: {reported_block_idx_1_based}")
                continue
            backbone_bops = cumulative_backbone_bops[reported_block_idx_1_based]
            if is_early_exit_model and reported_block_idx_1_based in exit_head_bops_map:
                path_bops = backbone_bops + exit_head_bops_map[reported_block_idx_1_based]
            elif reported_block_idx_1_based == len(cumulative_backbone_bops) - 1:
                final_path_bops = bops_final_cls
                if is_early_exit_model and exit_head_bops_map:
                    final_path_bops += list(exit_head_bops_map.values())[-1]
                path_bops = backbone_bops + final_path_bops
            accumulated_total_bops += count * path_bops
            bops_per_exit_path[reported_block_idx_1_based] = path_bops
        avg_bops_per_sample = accumulated_total_bops / total_samples
        return {
            "total_bops": accumulated_total_bops,
            "avg_bops_per_sample": avg_bops_per_sample,
            "bops_per_exit_path": bops_per_exit_path,
        }
