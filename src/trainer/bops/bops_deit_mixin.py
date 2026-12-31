from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger


@dataclass
class BOPsDeiTConfig:
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    image_size: int = 224
    patch_size: int = 16
    num_channels: int = 3
    num_classes: int = 100
    # Special tokens counted in the transformer sequence length.
    # - ViT: CLS => 1
    # - DeiT: CLS + DIST => 2
    num_special_tokens: int = 2
    has_pooler: bool = False
    has_distillation_head: bool = True
    embedding_bits: Tuple[int, int] = (32, 32)
    transformer_layer_bits: Optional[List] = None
    final_classifier_bits: Tuple[int, int] = (4, 4)
    exit_head_configs: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {"transformer_layer_1_based": 4, "type": "conv_v1", "bits": (4, 4)},
            {"transformer_layer_1_based": 6, "type": "conv_v2", "bits": (4, 4)},
            {"transformer_layer_1_based": 8, "type": "sparse_attn_s2", "bits": (4, 4)},
            {"transformer_layer_1_based": 10, "type": "sparse_attn_s3", "bits": (4, 4)},
        ]
    )

    def __post_init__(self):
        if self.transformer_layer_bits is None:
            self.transformer_layer_bits = [(4, 4)] * int(self.num_hidden_layers)
        if len(self.transformer_layer_bits) != int(self.num_hidden_layers):
            raise ValueError(
                "transformer_layer_bits length mismatch: "
                f"got {len(self.transformer_layer_bits)} expected {int(self.num_hidden_layers)}"
            )


class BopsDeiTMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bops_config = BOPsDeiTConfig()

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
        Compute total BOPs and average BOPs per sample based on the model configuration and evaluation exit counts.

        Args:
            model_config: A config object containing model parameters. Expected attributes:
                          - hidden_size, num_hidden_layers, num_attention_heads, intermediate_size
                          - image_size, patch_size, num_channels, num_classes
                          - embedding_bits: Tuple[int, int] (w_bit, a_bit) for patch embedding.
                          - transformer_layer_bits: List[Tuple[int, int]] for each transformer layer.
                          - exit_head_configs: List of dicts, each describing an exit head:
                              - 'transformer_layer_1_based': int, after which transformer layer this exit is.
                              - 'type': str, e.g., 'conv_v1', 'conv_v2', 'sparse_attn_s2', 'sparse_attn_s3'.
                              - 'bits': Tuple[int, int] (w_bit, a_bit) for this head.
                          - final_classifier_bits: Tuple[int, int] (w_bit, a_bit) for the final classifier.
            eval_exit_counts: A dict mapping exit layer indices (1-based, corresponding to transformer layer index)
                              to counts. e.g., {3: 121, 6: 69, 12: 3487}.
                              Key `L` means exit after L-th transformer layer.
            is_early_exit_model: bool, whether the model has early exits. If False, exit head BOPs are not calculated.

        Returns:
            total_bops: Total BOPs across all samples.
            avg_bops_per_sample: Average BOPs per sample.
            bops_per_exit_path: Dict mapping exit layer indices to cumulative BOPs for that path.
        """
        H = model_config.hidden_size
        L = model_config.num_hidden_layers
        Nh = model_config.num_attention_heads
        I = model_config.intermediate_size
        img_size = model_config.image_size
        p_size = model_config.patch_size
        C_in_img = model_config.num_channels
        num_classes = model_config.num_classes

        emb_w_bit, emb_a_bit = getattr(model_config, "embedding_bits", (32, 32))
        tf_layer_bits_list = model_config.transformer_layer_bits
        exit_configs = getattr(model_config, "exit_head_configs", [])
        final_clf_w_bit, final_clf_a_bit = model_config.final_classifier_bits

        num_patches_h = img_size // p_size
        num_patches_w = img_size // p_size
        num_patches = num_patches_h * num_patches_w
        S_transformer = num_patches + getattr(model_config, "num_special_tokens", 2)
        Dh = H // Nh

        bops_embedding = self._calculate_conv2d_bops(
            C_in_img, H, p_size, p_size, num_patches_h, num_patches_w, emb_w_bit, emb_a_bit
        )

        transformer_layer_bops_list = []
        for i in range(L):
            w_bit, a_bit = tf_layer_bits_list[i]

            bops_qkv = self._calculate_linear_bops(H, 3 * H, S_transformer, w_bit, a_bit)

            # Attn scores (Q @ K^T): (Nh, S, Dh) @ (Nh, Dh, S) -> (Nh, S, S)
            bops_attn_scores = self._calculate_matmul_bops(S_transformer, Dh, S_transformer, Nh, a_bit, a_bit)

            # Attn context (Scores @ V): (Nh, S, S) @ (Nh, S, Dh) -> (Nh, S, Dh)
            bops_attn_context = self._calculate_matmul_bops(
                S_transformer, S_transformer, Dh, Nh, a_bit, a_bit
            )

            bops_attn_output = self._calculate_linear_bops(H, H, S_transformer, w_bit, a_bit)
            bops_attention = bops_qkv + bops_attn_scores + bops_attn_context + bops_attn_output

            bops_mlp_intermediate = self._calculate_linear_bops(H, I, S_transformer, w_bit, a_bit)
            bops_mlp_output = self._calculate_linear_bops(I, H, S_transformer, w_bit, a_bit)
            bops_mlp = bops_mlp_intermediate + bops_mlp_output

            transformer_layer_bops_list.append(bops_attention + bops_mlp)

        # cumulative_backbone_bops[k] = BOPs for embedding + first k transformer layers (0 to k-1)
        cumulative_backbone_bops = [0.0] * (L + 1)
        cumulative_backbone_bops[0] = bops_embedding
        current_sum = bops_embedding
        for i in range(L):
            layer_sum = current_sum + transformer_layer_bops_list[i]
            cumulative_backbone_bops[i + 1] = layer_sum
            current_sum = layer_sum

        exit_head_bops_map = {}
        if is_early_exit_model:
            for config in exit_configs:
                l_idx_1_based = config["transformer_layer_1_based"]
                head_w_bit, head_a_bit = config["bits"]
                head_type = config["type"]
                current_head_bops = 0

                S_conv_h, S_conv_w = num_patches_h, num_patches_w

                if head_type == "conv_v1":
                    current_head_bops += self._calculate_conv2d_bops(
                        H, H, 1, 1, S_conv_h, S_conv_w, head_w_bit, head_a_bit
                    )
                    current_head_bops += self._calculate_conv2d_bops(
                        H, H, 3, 3, S_conv_h, S_conv_w, head_w_bit, head_a_bit, groups=H
                    )
                    current_head_bops += self._calculate_conv2d_bops(
                        H, H, 1, 1, S_conv_h, S_conv_w, head_w_bit, head_a_bit
                    )
                elif head_type == "conv_v2":
                    current_head_bops += self._calculate_conv2d_bops(
                        H, H, 1, 1, S_conv_h, S_conv_w, head_w_bit, head_a_bit
                    )
                    current_head_bops += self._calculate_conv2d_bops(
                        H, H, 1, 1, S_conv_h, S_conv_w, head_w_bit, head_a_bit
                    )
                elif head_type.startswith("sparse_attn"):
                    stride = int(head_type.split("_s")[-1])
                    S_sparse_h = (S_conv_h - 1) // stride + 1
                    S_sparse_w = (S_conv_w - 1) // stride + 1
                    S_sparse = S_sparse_h * S_sparse_w

                    current_head_bops += self._calculate_linear_bops(H, 3 * H, S_sparse, head_w_bit, head_a_bit)
                    current_head_bops += self._calculate_matmul_bops(S_sparse, Dh, S_sparse, Nh, head_a_bit, head_a_bit)
                    current_head_bops += self._calculate_matmul_bops(S_sparse, S_sparse, Dh, Nh, head_a_bit, head_a_bit)
                    current_head_bops += self._calculate_linear_bops(H, H, S_sparse, head_w_bit, head_a_bit)

                current_head_bops += self._calculate_linear_bops(
                    H, num_classes, 1, head_w_bit, head_a_bit
                )
                exit_head_bops_map[l_idx_1_based] = current_head_bops

            # Cumulate the exit head bops as each exit decision depends on previous ones
            cumulative_head_bops = 0
            sorted_exit_layers = sorted(exit_head_bops_map.keys())
            for key in sorted_exit_layers:
                cumulative_head_bops += exit_head_bops_map[key]
                exit_head_bops_map[key] = cumulative_head_bops

        bops_final_pooler = 0.0
        if bool(getattr(model_config, "has_pooler", False)):
            bops_final_pooler = self._calculate_linear_bops(H, H, 1, final_clf_w_bit, final_clf_a_bit)

        bops_final_cls = self._calculate_linear_bops(H, num_classes, 1, final_clf_w_bit, final_clf_a_bit)

        bops_final_dist = 0.0
        if bool(getattr(model_config, "has_distillation_head", False)):
            bops_final_dist = self._calculate_linear_bops(H, num_classes, 1, final_clf_w_bit, final_clf_a_bit)

        bops_final_head_total = bops_final_pooler + bops_final_cls + bops_final_dist

        total_samples = sum(eval_exit_counts.values())
        if total_samples == 0:
            return 0, 0, {}

        accumulated_total_bops = 0
        bops_per_exit_path = {}

        total_intermediate_head_bops = 0
        if is_early_exit_model and exit_head_bops_map:
            last_exit_layer = max(exit_head_bops_map.keys())
            total_intermediate_head_bops = exit_head_bops_map[last_exit_layer]

        for reported_exit_layer_1_based, count in eval_exit_counts.items():
            if not (1 <= reported_exit_layer_1_based <= L):
                logger.error(
                    f"Invalid reported_exit_layer_1_based: {reported_exit_layer_1_based}. "
                    f"Must be between 1 and {L}. Skipping."
                )
                continue

            backbone_bops_for_path = cumulative_backbone_bops[reported_exit_layer_1_based]

            path_total_bops = 0
            if is_early_exit_model and reported_exit_layer_1_based in exit_head_bops_map:
                path_total_bops = backbone_bops_for_path + exit_head_bops_map[reported_exit_layer_1_based]
            elif reported_exit_layer_1_based == L:
                final_path_head_bops = bops_final_head_total
                if is_early_exit_model:
                    final_path_head_bops += total_intermediate_head_bops
                path_total_bops = backbone_bops_for_path + final_path_head_bops
            else:
                exit_head_bops_map.get(reported_exit_layer_1_based)

            accumulated_total_bops += count * path_total_bops
            bops_per_exit_path[reported_exit_layer_1_based] = path_total_bops

        avg_bops_per_sample = accumulated_total_bops / total_samples if total_samples > 0 else 0

        return {
            "total_bops": accumulated_total_bops,
            "avg_bops_per_sample": avg_bops_per_sample,
            "bops_per_exit_path": bops_per_exit_path,
        }
