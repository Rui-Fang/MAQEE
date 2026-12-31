"""Output directory, run logging, and checkpoint cleanup utilities."""

from __future__ import annotations

import datetime
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

from loguru import logger
from omegaconf import OmegaConf

from utils.init_logger import init_logger


class OutputManager:
    """
    Manages output directory structure and logging.

    The output directory structure follows the pattern:
    {root_dir}/{dataset}/{backbone}/{stage}/{date}-{run_name}/
    """

    def __init__(
        self,
        dataset_name: str,
        backbone: str,
        stage: str,
        run_name: str,
        root_dir: str = "out/train",
        quant_args=None,
    ):
        """
        Initialize the OutputManager.

        Args:
            dataset_name: Name of the dataset (e.g., cifar100, imagenet)
            backbone: Model backbone name (e.g., deit, swin)
            stage: Pipeline stage (e.g., stage1_fp, stage2_spq)
            run_name: Name for this run
            root_dir: Root output directory
            quant_args: Optional quantization arguments for stage inference
        """
        self.dataset_name = dataset_name
        self.backbone = backbone
        self.stage = stage
        self.run_name = run_name
        self.root_dir = root_dir
        self.quant_args = quant_args

        self._output_dir = None
        self._is_setup = False

    def _infer_dataset_dir(self) -> str:
        """Infer dataset directory name from dataset_name."""
        name = self.dataset_name.lower()
        if "cifar" in name:
            return "cifar100" if "100" in name else "cifar10"
        elif "imagenet" in name:
            return "imagenet"
        return name

    def _infer_stage_dir(self) -> str:
        """Infer stage directory if not provided."""
        if self.stage:
            return self.stage

        if self.quant_args:
            if getattr(self.quant_args, "mpq", False):
                return "stage3_mpq"
            elif getattr(self.quant_args, "w_bits", 32) < 32:
                return "stage2_spq"
        return "stage1_fp32"

    def _construct_output_dir(self) -> str:
        """
        Construct the full output directory path.

        Structure: {root}/{dataset}/{backbone}/{stage}/{date}-{run_name}/
        """
        dataset_dir = self._infer_dataset_dir()
        backbone_dir = self.backbone.lower() if self.backbone else "unknown_backbone"
        stage_dir = self._infer_stage_dir()

        current_date = datetime.datetime.now().strftime("%m%d")
        run_dir = f"{current_date}-{self.run_name}"

        return str(Path(self.root_dir) / dataset_dir / backbone_dir / stage_dir / run_dir)

    @property
    def output_dir(self) -> str:
        """Get the output directory path."""
        if self._output_dir is None:
            self._output_dir = self._construct_output_dir()
        return self._output_dir

    def setup(self) -> str:
        """
        Set up the output directory and initialize logging.

        Returns:
            The output directory path
        """
        if self._is_setup:
            return self.output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        init_logger(self.output_dir, stdout_level="INFO")

        self._is_setup = True
        return self.output_dir

    def save_config(self, config, args_dict: Optional[Dict] = None):
        """
        Save configuration to files.

        Args:
            config: OmegaConf DictConfig to save as YAML
            args_dict: Optional dict to save as JSON
        """
        import json

        with open(f"{self.output_dir}/args.yaml", "w") as f:
            f.write(OmegaConf.to_yaml(config))

        if args_dict:
            with open(f"{self.output_dir}/args.json", "w") as f:
                json.dump(args_dict, f, indent=4)

    def cleanup_checkpoints(self, trainer) -> None:
        """
        Clean up redundant checkpoints and organize logs.

        Args:
            trainer: The trainer instance with state information
        """
        if trainer.args.load_best_model_at_end and trainer.state.best_model_checkpoint:
            best_ckpt_path = Path(trainer.state.best_model_checkpoint)
            if best_ckpt_path.is_dir() and Path(self.output_dir).resolve() in best_ckpt_path.resolve().parents:
                logger.info(f"Removing redundant best checkpoint folder to save space: {best_ckpt_path}")
                try:
                    shutil.rmtree(best_ckpt_path)
                except Exception as e:
                    logger.warning(f"Failed to remove checkpoint {best_ckpt_path}: {e}")

        self._organize_logs()

    def _organize_logs(self) -> None:
        """Move TensorBoard event files to logs subdirectory."""
        logs_dir = os.path.join(self.output_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)

        for filename in os.listdir(self.output_dir):
            if "events.out.tfevents" in filename:
                src = os.path.join(self.output_dir, filename)
                dst = os.path.join(logs_dir, filename)
                try:
                    shutil.move(src, dst)
                except Exception as e:
                    logger.warning(f"Failed to move log file {filename}: {e}")

        logger.info(f"Organized logs into {logs_dir}")
