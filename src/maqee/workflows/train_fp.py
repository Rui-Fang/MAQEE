from loguru import logger

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, TrainingArguments
from maqee.search.bops import create_bops_config_from_model
from maqee.training import ExperimentHelper, HighwayTrainer


def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments)
    exp_helper = ExperimentHelper(
        parser_classes=parser_classes,
        default_config_path="configs/cifar/vit/stage1.yaml",
        pipeline_stage="stage1_fp",
    )
    model_args, data_args, training_args, _ = exp_helper.get_args()
    dataset = exp_helper.prepare_data_and_processor()
    config = exp_helper.prepare_highway_model_config()
    model = exp_helper.get_highway_model(config)
    trainer: HighwayTrainer = exp_helper.setup_highwaytrainer(model, dataset)

    if training_args.do_train:
        if model_args.teacher_model_ckpt is not None:
            teacher_model = exp_helper.prepare_teacher_model()
            exp_helper.teacher_sanity_test(trainer=trainer, teacher_model=teacher_model, max_batches=2)
            trainer.model.set_teacher_model(teacher_model)

        last_checkpoint = exp_helper.check_output_dir_and_checkpoint()
        logger.info("Starting training...")
        exp_helper.run_train(trainer, last_checkpoint_detected=last_checkpoint)
        logger.info("Training finished.")

    if training_args.do_eval:
        logger.info("Starting evaluation after fine-tuning...")
        trainer.bops_config = create_bops_config_from_model(trainer.model, w_bits=32, a_bits=32)

        metrics_after_ft = trainer.simulate_and_plot(model_args.target_acc, dataset.get("validation"))
        if metrics_after_ft:
            trainer.log_metrics("eval", metrics_after_ft)
            trainer.save_metrics("eval", metrics_after_ft)
        logger.info("Evaluation finished.")


if __name__ == "__main__":
    main()
