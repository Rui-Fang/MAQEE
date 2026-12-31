from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union


@dataclass
class QuantArguments:
    """
    Arguments pertaining to quantization configuration.
    """

    quantization_approach: str = field(
        default="erq",
        metadata={"help": "Quantization approach to use (e.g., 'erq', 'repq')"},
    )
    calib_batch_size: int = field(
        default=256,
        metadata={"help": "Batch size for calibration data (number of samples per calibration step)."},
    )
    w_bits: int = field(default=4, metadata={"help": "Bit-precision for weights"})
    a_bits: int = field(default=4, metadata={"help": "Bit-precision for activations"})
    coe: int = field(default=10000, metadata={"help": "Coefficient"})
    activation_cache_in_memory: bool = field(
        default=False,
        metadata={"help": "Store captured FP activations in memory instead of writing pickle files during ERQ."},
    )

    quantized_model_ckpt: Optional[str] = field(default=None)
    quantized_model_w_bits: Optional[int] = field(
        default=None,
        metadata={"help": "Weight precision of quantized_model_ckpt."},
    )
    quantized_model_a_bits: Optional[int] = field(
        default=None,
        metadata={"help": "Activation precision of quantized_model_ckpt."},
    )
    reparam: Optional[bool] = field(default=True)
    post_erq_recalibration: bool = field(
        default=True,
        metadata={
            "help": (
                "Reset and recalibrate activation quantizers after fresh ERQ materialization "
                "for an MPQ stage. Disable only for controlled ablations."
            )
        },
    )
    log_quant_matmal2: Optional[bool] = field(default=True)

    calib_size: Optional[int] = field(
        default=None,
        metadata={"help": "Optional calibration sample cap. Falls back to calib_batch_size when unset."},
    )

    use_layer_bank: bool = field(
        default=False,
        metadata={"help": "Use LayerBank to assemble mixed-precision models without re-quantization."},
    )
    layer_bank_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to LayerBank .pt exported by `maqee export-layer-bank`."},
    )
    layer_bank_bits: str = field(
        default="3,4,5,6",
        metadata={"help": "Comma-separated bits included in the LayerBank (e.g., '3,4,5,6')."},
    )
    layer_bank_source: str = field(
        default="fp",
        metadata={
            "help": "Source for exporting LayerBank: 'fp' (quantize from FP model) or 'prequant' (extract from out/pre_quant checkpoints)."
        },
    )

    mpq: Optional[bool] = field(default=False)
    w_precision_distribution: Optional[Union[str, List[int]]] = field(default="4,4,4,4,4,4,4,4,4,4,4,4")
    a_precision_distribution: Optional[Union[str, List[int]]] = field(default="4,4,4,4,4,4,4,4,4,4,4,4")

    mpq_threshold_risk_margin: float = field(
        default=0.02,
        metadata={"help": "[MPQ] Boundary margin for BSR/risk_ratios: |score-threshold| < margin."},
    )
    mpq_threshold_candidates_per_head: int = field(
        default=17,
        metadata={"help": "[MPQ] Empirical quantile candidates per exit before exact-boundary refinement."},
    )
    mpq_threshold_search_chunk_size: int = field(
        default=256,
        metadata={"help": "[MPQ] Number of threshold policies evaluated per GPU chunk."},
    )
    mpq_threshold_min: float = field(
        default=0.0,
        metadata={
            "help": (
                "[MPQ] Hard lower bound for every learned early-exit threshold. "
                "Set above zero to prevent an exit head from becoming unconditional."
            )
        },
    )
    mpq_threshold_max: float = field(
        default=1.0,
        metadata={"help": "[MPQ] Hard upper bound for every learned early-exit threshold."},
    )

    mpq_bits_risk_w_sqnr: float = field(
        default=1.0,
        metadata={"help": "[MPQ] Weight for SQNR-derived risk in bitwidth search."},
    )
    mpq_bits_risk_w_pgr: float = field(
        default=0.5,
        metadata={"help": "[MPQ] Weight for PGR-derived risk in bitwidth search."},
    )
    mpq_bits_risk_w_bsr: float = field(
        default=0.5,
        metadata={"help": "[MPQ] Weight for BSR/risk_ratios-derived risk in bitwidth search."},
    )
    mpq_bits_risk_w_qid: float = field(
        default=0.5,
        metadata={"help": "[MPQ] Weight for QID (drift) risk in bitwidth search."},
    )
    mpq_bits_target_bops_ratio: float = field(
        default=1.0,
        metadata={"help": "[MPQ] Expected-BOP budget as a ratio of the current allocation's expected BOPs."},
    )
    mpq_bits_target_average: Optional[float] = field(
        default=4.0,
        metadata={
            "help": (
                "[MPQ] Optional hard arithmetic-mean weight-bit constraint across encoder "
                "layers. For example, 4.0 on a 12-layer model requires the selected bits "
                "to sum to exactly 48. When set, this replaces the expected-BOP budget as "
                "the allocation constraint; expected BOPs remain an audited metric."
            )
        },
    )
    mpq_bits_sensitivity_floor: float = field(
        default=0.05,
        metadata={"help": "[MPQ] Minimum normalized layer sensitivity; avoids zeroing a layer from a finite sample."},
    )

    mpq_rounds: int = field(
        default=10,
        metadata={"help": "[MPQ] Number of MPQ allocation/training rounds."},
    )
    mpq_until_convergence: bool = field(
        default=False,
        metadata={"help": "[MPQ] Ignore mpq_rounds and continue until the bit allocation repeats."},
    )
    mpq_start_round: int = field(
        default=0,
        metadata={"help": "[MPQ] Round to start from when resuming a completed MPQ round."},
    )
    mpq_resume_previous_round_dir: Optional[str] = field(
        default=None,
        metadata={"help": "[MPQ] Trained previous-round directory used to initialize mpq_start_round > 0."},
    )
    mpq_resume_round_bitwidth: Optional[Union[str, List[int]]] = field(
        default=None,
        metadata={"help": "[MPQ] Bitwidth distribution to train at mpq_start_round."},
    )
    mpq_resume_current_round_checkpoint: Optional[str] = field(
        default=None,
        metadata={"help": "[MPQ] Optional Trainer checkpoint within mpq_start_round."},
    )
    mpq_initial_bitwidth: Optional[Union[str, List[int]]] = field(
        default=None,
        metadata={"help": "[MPQ] Optional fixed initial per-layer weight-bit distribution."},
    )
    mpq_skip_threshold_search: bool = field(
        default=False,
        metadata={
            "help": (
                "[MPQ] Train and evaluate the configured initial allocation at fixed model thresholds, "
                "without threshold simulation, threshold optimization, or another bit-allocation step. "
                "Requires mpq_rounds=1."
            )
        },
    )
    mpq_skip_qat: bool = field(
        default=False,
        metadata={
            "help": (
                "[MPQ] Evaluate the freshly materialized ERQ allocation without any "
                "optimizer updates."
            )
        },
    )
    mpq_allocation_only_checkpoint: Optional[str] = field(
        default=None,
        metadata={
            "help": "[MPQ] Load this fully trained current-stage checkpoint, recompute allocation diagnostics, and exit without training."
        },
    )
    mpq_run_fp_sanity: bool = field(
        default=True,
        metadata={"help": "[MPQ] Run repeated FP early-exit sanity curves before the search loop."},
    )
    mpq_pretrain_health_min_acc: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "[MPQ] Optional minimum full-depth validation accuracy required after stage "
                "materialization and before training."
            )
        },
    )
    mpq_bits_min_bits: int = field(
        default=3,
        metadata={"help": "[MPQ] Minimum bitwidth for weights in stage3 MPQ bitwidth search."},
    )
    mpq_bits_max_bits: int = field(
        default=6,
        metadata={"help": "[MPQ] Maximum bitwidth for weights in stage3 MPQ bitwidth search."},
    )

    stages: Optional[List[Dict[str, Any]]] = field(
        default=None, metadata={"help": "List of quantization stages configuration."}
    )

    def get_precision_list(self, type="w") -> List[int]:
        dist = self.w_precision_distribution if type == "w" else self.a_precision_distribution
        if not dist:
            return []
        if isinstance(dist, list):
            return [int(x) for x in dist]
        if isinstance(dist, str):
            return [int(x) for x in dist.split(",")]
        return []

    def get_checkpoint_bits(self) -> tuple[Optional[int], Optional[int]]:
        return self.quantized_model_w_bits, self.quantized_model_a_bits

    full_model_distillation: Optional[bool] = field(
        default=True,
        metadata={"help": "Whether to use quantization distillation"},
    )
    qdistill_coeff: Optional[float] = field(
        default=0.1,
        metadata={"help": "Coefficient for quantization distillation"},
    )

    quant_hist_enable: Optional[bool] = field(
        default=False,
        metadata={"help": "Enable activation quantization histogram collection."},
    )

    mcqueen_enabled: bool = field(
        default=False,
        metadata={"help": "Enable McQueen-style differentiable precision search on ERQ fake-quant modules."},
    )
    mcqueen_min_bits: float = field(
        default=2.0,
        metadata={"help": "Minimum learnable weight/activation precision during McQueen search."},
    )
    mcqueen_max_bits: float = field(
        default=8.0,
        metadata={"help": "Maximum learnable weight/activation precision during McQueen search."},
    )
    mcqueen_target_bits: float = field(
        default=4.0,
        metadata={"help": "Equivalent uniform precision used to define the target BOP budget."},
    )
    mcqueen_budget_start_bits: float = field(
        default=8.0,
        metadata={"help": "Initial equivalent-bit BOP budget before progressive tightening."},
    )
    mcqueen_budget_warmup_ratio: float = field(
        default=0.05,
        metadata={"help": "Fraction of search steps that keep the initial McQueen BOP budget."},
    )
    mcqueen_budget_tighten_ratio: float = field(
        default=0.75,
        metadata={"help": "Fraction of search steps used to tighten the BOP budget to its target."},
    )
    mcqueen_bops_gamma: float = field(
        default=0.1,
        metadata={"help": "Initial primal-dual multiplier for the normalized McQueen BOP constraint."},
    )
    mcqueen_bops_gamma_lr: float = field(
        default=1.0e-2,
        metadata={"help": "Dual-ascent learning rate used to increase gamma while McQueen is over budget."},
    )
    mcqueen_bops_gamma_max: float = field(
        default=20.0,
        metadata={"help": "Maximum adaptive McQueen BOP multiplier."},
    )
    mcqueen_bops_rho: float = field(
        default=0.25,
        metadata={"help": "Quadratic augmented-Lagrangian coefficient for the McQueen BOP constraint."},
    )
    mcqueen_precision_lr: float = field(
        default=3.0e-3,
        metadata={"help": "Dedicated learning rate for differentiable precision parameters."},
    )
    mcqueen_constant_precision_lr: bool = field(
        default=True,
        metadata={"help": "Keep precision LR constant instead of applying the backbone LR scheduler."},
    )
    mcqueen_search_budget_tolerance: float = field(
        default=0.05,
        metadata={"help": "Maximum relative continuous-BOP error accepted before McQueen hardening."},
    )
    mcqueen_exit_loss_coeff: float = field(
        default=1.0,
        metadata={"help": "Weight applied to the summed early-exit classification loss."},
    )
    mcqueen_gradient_masking: bool = field(
        default=True,
        metadata={"help": "Mask exit gradients whose sign conflicts with the final-classifier gradient."},
    )
    mcqueen_gradient_mask_interval: int = field(
        default=1,
        metadata={"help": "Apply exact McQueen gradient masking every N optimizer steps."},
    )
    mcqueen_patience: int = field(
        default=2,
        metadata={"help": "Number of consecutive agreeing classifiers required for an early exit."},
    )
    mcqueen_ee_epochs: float = field(
        default=20.0,
        metadata={"help": "Full-precision multi-exit training epochs before ERQ quantization."},
    )
    mcqueen_search_epochs: float = field(
        default=20.0,
        metadata={"help": "Number of differentiable precision-search epochs."},
    )
    mcqueen_finetune_epochs: float = field(
        default=10.0,
        metadata={"help": "Number of epochs after rounding and freezing learned precision."},
    )
    quee_enabled: bool = field(
        default=False,
        metadata={"help": "Enable QuEE post-training multi-path routing."},
    )
    quee_bit_levels: str = field(
        default="6,8",
        metadata={"help": "Candidate QuEE computation levels; paths may stay constant or decrease."},
    )
    quee_num_clusters: int = field(
        default=70,
        metadata={"help": "K-means clusters used to approximate per-path probabilities of error."},
    )
    quee_kmeans_n_init: int = field(default=10)
    quee_kmeans_max_iter: int = field(default=50)
    quee_cluster_samples: int = field(
        default=600,
        metadata={"help": "Disjoint samples used to fit QuEE probability clusters."},
    )
    quee_predictor_train_samples: int = field(
        default=5000,
        metadata={"help": "Disjoint samples used to train QuEE error predictors."},
    )
    quee_predictor_epochs: int = field(default=20)
    quee_predictor_lr: float = field(default=1.0e-3)
    quee_predictor_weight_decay: float = field(default=1.0e-4)
    quee_predictor_validation_fraction: float = field(default=0.1)
    quee_predictor_early_stopping_patience: int = field(default=3)
    quee_path_embedding_dim: int = field(default=8)
    quee_hidden_dim: int = field(default=32)
    quee_max_paths: int = field(default=50)
    quee_cost_lambdas: str = field(
        default="0,0.01,0.03,0.05,0.1,0.2,0.3,0.5,0.8,1,1.5,2,3,5,8,10",
        metadata={"help": "Inference-only cost multipliers used for the QuEE accuracy/BitOPS curve."},
    )

    re_quantize_behavior: Optional[str] = field(
        default="fp_anchor",
        metadata={
            "help": "Weight source when the quantization layout changes: "
            "'fp_anchor', 'recover_all', or 'recover_highway'."
        },
    )

    def __post_init__(self) -> None:
        if self.w_bits is None or self.a_bits is None:
            raise ValueError("quant.w_bits and quant.a_bits must be set")
        if self.mcqueen_enabled:
            if not 2.0 <= float(self.mcqueen_min_bits) <= float(self.mcqueen_max_bits) <= 8.0:
                raise ValueError("McQueen precision bounds must satisfy 2 <= min_bits <= max_bits <= 8")
            if not float(self.mcqueen_min_bits) <= float(self.mcqueen_target_bits) <= float(self.mcqueen_max_bits):
                raise ValueError("mcqueen_target_bits must lie within the configured precision bounds")
            if (
                not float(self.mcqueen_target_bits)
                <= float(self.mcqueen_budget_start_bits)
                <= float(self.mcqueen_max_bits)
            ):
                raise ValueError("mcqueen_budget_start_bits must lie between target_bits and max_bits")
            warmup = float(self.mcqueen_budget_warmup_ratio)
            tighten = float(self.mcqueen_budget_tighten_ratio)
            if warmup < 0 or tighten <= 0 or warmup + tighten > 1:
                raise ValueError("McQueen budget schedule ratios must satisfy warmup>=0, tighten>0, sum<=1")
            if float(self.mcqueen_precision_lr) <= 0:
                raise ValueError("mcqueen_precision_lr must be positive")
            if float(self.mcqueen_bops_gamma_lr) <= 0 or float(self.mcqueen_bops_gamma_max) <= 0:
                raise ValueError("McQueen adaptive-gamma learning rate and maximum must be positive")
            if float(self.mcqueen_bops_rho) < 0:
                raise ValueError("mcqueen_bops_rho must be non-negative")
            if not 0 <= float(self.mcqueen_search_budget_tolerance) < 1:
                raise ValueError("mcqueen_search_budget_tolerance must lie in [0, 1)")
            if int(self.mcqueen_gradient_mask_interval) < 1:
                raise ValueError("mcqueen_gradient_mask_interval must be >= 1")
            if int(self.mcqueen_patience) < 1:
                raise ValueError("mcqueen_patience must be >= 1")
            if (
                min(
                    float(self.mcqueen_ee_epochs),
                    float(self.mcqueen_search_epochs),
                    float(self.mcqueen_finetune_epochs),
                )
                < 0
            ):
                raise ValueError("McQueen stage epoch counts must be non-negative")
        if self.quee_enabled:
            quee_bits = [int(value) for value in str(self.quee_bit_levels).split(",") if value.strip()]
            if not quee_bits or any(bit < 2 or bit > 8 for bit in quee_bits):
                raise ValueError("quee_bit_levels must contain comma-separated values in [2, 8]")
            if int(self.quee_num_clusters) < 1 or int(self.quee_cluster_samples) < 1:
                raise ValueError("QuEE requires positive cluster count and cluster sample count")
            if int(self.quee_predictor_train_samples) < 1 or int(self.quee_predictor_epochs) < 1:
                raise ValueError("QuEE predictor sample and epoch counts must be positive")
            if float(self.quee_predictor_lr) <= 0 or float(self.quee_predictor_weight_decay) < 0:
                raise ValueError("QuEE predictor optimizer settings are invalid")
            if not 0 < float(self.quee_predictor_validation_fraction) < 1:
                raise ValueError("quee_predictor_validation_fraction must lie in (0, 1)")
            if int(self.quee_predictor_early_stopping_patience) < 1:
                raise ValueError("quee_predictor_early_stopping_patience must be positive")
            if min(int(self.quee_path_embedding_dim), int(self.quee_hidden_dim), int(self.quee_max_paths)) < 1:
                raise ValueError("QuEE embedding, hidden, and max-path sizes must be positive")
            lambdas = [float(value) for value in str(self.quee_cost_lambdas).split(",") if value.strip()]
            if not lambdas or any(value < 0 for value in lambdas):
                raise ValueError("quee_cost_lambdas must contain non-negative values")

        checkpoint_w_bits, checkpoint_a_bits = self.get_checkpoint_bits()
        if self.quantized_model_ckpt and (checkpoint_w_bits is None or checkpoint_a_bits is None):
            raise ValueError(
                "quant.quantized_model_ckpt requires quantized_model_w_bits and quantized_model_a_bits."
            )
        valid_requantize_behaviors = {
            "fp_anchor",
            "recover_all",
            "recover_highway",
        }
        if str(self.re_quantize_behavior).lower() not in valid_requantize_behaviors:
            raise ValueError(
                "quant.re_quantize_behavior must be one of fp_anchor, recover_all, or recover_highway."
            )

        w_list = self.get_precision_list("w")
        a_list = self.get_precision_list("a")
        if not self.mpq:
            if w_list and any(int(b) != int(self.w_bits) for b in w_list):
                raise ValueError(
                    "quant.mpq=False but quant.w_precision_distribution is non-uniform. "
                    "Either set quant.mpq=True or remove w_precision_distribution."
                )
            if a_list and any(int(b) != int(self.a_bits) for b in a_list):
                raise ValueError(
                    "quant.mpq=False but quant.a_precision_distribution is non-uniform. "
                    "Either set quant.mpq=True or remove a_precision_distribution."
                )

        if self.stages:
            for i, stage in enumerate(self.stages):
                if not isinstance(stage, dict):
                    raise TypeError(f"quant.stages[{i}] must be a dict")

                if "w_bits" in stage and isinstance(stage["w_bits"], list):
                    raise ValueError(
                        f"quant.stages[{i}].w_bits must be an int. "
                        "Use quant.stages[].w_precision_distribution for per-layer bits."
                    )
                if "a_bits" in stage and isinstance(stage["a_bits"], list):
                    raise ValueError(
                        f"quant.stages[{i}].a_bits must be an int. "
                        "Use quant.stages[].a_precision_distribution for per-layer bits."
                    )

                has_w_dist = "w_precision_distribution" in stage and stage["w_precision_distribution"] is not None
                has_a_dist = "a_precision_distribution" in stage and stage["a_precision_distribution"] is not None
                if (has_w_dist or has_a_dist) and stage.get("mpq", None) is False:
                    raise ValueError(
                        f"quant.stages[{i}] defines per-layer precision distribution but mpq is False. "
                        "Set quant.stages[].mpq: true (or omit it) when using *_precision_distribution."
                    )
