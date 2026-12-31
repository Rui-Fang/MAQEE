from transformers.models.vit.configuration_vit import ViTConfig


class ViTHighwayConfig(ViTConfig):
    model_type = "vit"

    def __init__(
        self,
        num_early_exits=4,
        position_exits=None,
        encoder_ensemble=False,
        exit_strategy="entropy",
        train_strategy="normal",
        highway_type="linear",
        homo_coefficient=0.01,
        hete_coefficient=0.01,
        output_hidden_states=False,
        backbone="ViT",
        threshold=None,
        highway_distill_coeff=0.1,
        backbone_distill_coeff=0.1,
        label_smoothing=0.0,
        highway_loss_coeff=0.3,
        frozen_highway_loss_coeff=None,
        task_type="classification",
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.num_early_exits = num_early_exits
        self.position_exits = position_exits
        self.encoder_ensemble = encoder_ensemble
        self.exit_strategy = exit_strategy
        self.train_strategy = train_strategy
        self.highway_type = highway_type
        self.highway_loss_coeff = highway_loss_coeff
        self.frozen_highway_loss_coeff = frozen_highway_loss_coeff
        self.homo_coefficient = homo_coefficient
        self.hete_coefficient = hete_coefficient
        self.output_hidden_states = output_hidden_states
        self.backbone = backbone
        self.threshold = threshold
        self.highway_distill_coeff = highway_distill_coeff
        self.label_smoothing = label_smoothing
        self.backbone_distill_coeff = backbone_distill_coeff
        self.task_type = task_type
