"""Parse experiment settings and load checkpoints."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, Tuple, Type

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file as load_safetensors

from .config_loader import load_and_resolve_config


class ConfigManager:
    """Resolve experiment arguments once and serialize the merged settings."""

    def __init__(self, parser_classes: Tuple[Type, ...], default_config_path: str | None = None):
        """
        Initialize the ConfigManager.

        Args:
            parser_classes: Tuple of argument dataclass types to parse
            default_config_path: Default config file path if not provided via CLI
        """
        self.parser_classes = parser_classes
        self.default_config_path = default_config_path
        self._args_tuple = None
        self._resolved_cfg = None

    def parse(self) -> Tuple:
        """
        Parse configuration from CLI and config files.

        Returns:
            Tuple of instantiated argument objects
        """
        if self._args_tuple is None:
            self._args_tuple, self._resolved_cfg = load_and_resolve_config(
                self.parser_classes, self.default_config_path
            )
        return self._args_tuple

    @property
    def args_tuple(self) -> Tuple:
        """Get the parsed arguments tuple, parsing if necessary."""
        if self._args_tuple is None:
            self.parse()
        return self._args_tuple

    @property
    def resolved_config(self):
        """Get the resolved OmegaConf configuration."""
        if self._resolved_cfg is None:
            self.parse()
        return self._resolved_cfg

    def as_dict(self) -> Dict[str, Any]:
        """
        Convert all arguments to a dictionary.

        Returns:
            Dictionary mapping class names to their argument dicts
        """
        return {args.__class__.__name__: dataclasses.asdict(args) for args in self.args_tuple}

    def to_yaml(self) -> str:
        """
        Convert resolved config to YAML string.

        Returns:
            YAML string representation
        """
        return OmegaConf.to_yaml(self.resolved_config)

    def save(self, output_dir: str):
        """
        Save configuration to files.

        Args:
            output_dir: Directory to save config files
        """
        import json

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        with open(output_path / "args.yaml", "w") as f:
            f.write(self.to_yaml())

        with open(output_path / "args.json", "w") as f:
            json.dump(self.as_dict(), f, indent=4)

    @staticmethod
    def load_ckpt(ckpt_path: str, device: str = "cpu") -> Dict[str, Any]:
        """
        Load a checkpoint from various formats.

        Supports:
        - .safetensors files
        - .bin/.pt PyTorch files

        Args:
            ckpt_path: Path to checkpoint file
            device: Device to load checkpoint to

        Returns:
            State dictionary
        """
        if ckpt_path.endswith(".safetensors"):
            state_dict = load_safetensors(ckpt_path, device=device)
        else:
            state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
        return state_dict
