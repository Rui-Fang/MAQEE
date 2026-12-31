import time
from abc import abstractmethod
import torch
from loguru import logger

from models.common import HighwayModelInterface
from quantization.common import set_quant_state


class QuantizationManager:
    @staticmethod
    def _save_architecture(model, save_path):
        with open(save_path, "w") as f:
            f.write(str(model))

    def __init__(self, model: HighwayModelInterface, calib_dataset, quant_args, device="cuda"):
        if not isinstance(model, HighwayModelInterface):
            raise TypeError(f"Model must implement HighwayModelInterface, got {type(model).__name__}")

        self.quant_args = quant_args
        self.calib_dataset = calib_dataset
        self.device = torch.device(device)
        self._model_interface: HighwayModelInterface = model
        self.calib_data, self.calib_target = self._prepare_calib_data(calib_dataset)

    def _prepare_calib_data(self, calib_dataset):
        collate_fn = self._model_interface.get_collate_fn()

        batch_size = getattr(self.quant_args, "calib_batch_size", None)
        if batch_size is None:
            batch_size = getattr(self.quant_args, "calib_size", None)
            logger.warning("quant.calib_batch_size is not set; falling back to quant.calib_size")
        if batch_size is None:
            raise ValueError("quant.calib_batch_size must be set (or provide calib_size as a fallback)")

        is_iterable = isinstance(calib_dataset, torch.utils.data.IterableDataset)
        calib_loader = torch.utils.data.DataLoader(
            calib_dataset,
            batch_size=batch_size,
            shuffle=False if is_iterable else True,
            collate_fn=collate_fn,
        )
        next_batch = next(iter(calib_loader))
        return next_batch["pixel_values"].to("cpu"), next_batch["labels"].to("cpu")

    def apply_injection(self, model):
        return self._apply_injection(model)

    def replace_modules(self, model, quant_args):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def _set_replaced_modules(self, model, quant_args):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def load_quantized_model(self, fp_model, quantized_state_dict, quantized_args):
        timm_model = self._apply_injection(fp_model)
        quantized_model = self.replace_modules(timm_model, quantized_args)
        quantized_model = self._set_replaced_modules(quantized_model)

        exclude_keys = ["full_model", "teacher_model"]
        state_dict = {
            k: v for k, v in quantized_state_dict.items() if not any(exclude_key in k for exclude_key in exclude_keys)
        }
        load_result = quantized_model.load_state_dict(state_dict, strict=False)
        logger.debug(f"Load result: {load_result}")
        set_quant_state(quantized_model, input_quant=True, weight_quant=True)
        return quantized_model

    @torch.no_grad()
    def compute_accuracy(self, model, calib_data=None, calib_target=None):
        device = model.device
        model.eval()

        if calib_data is None or calib_target is None:
            calib_data, calib_target = self.calib_data.to(device), self.calib_target.to(device)
        else:
            calib_data, calib_target = calib_data.to(device), calib_target.to(device)

        if isinstance(model, HighwayModelInterface):
            output = model.forward_for_calibration(calib_data, calib_target)
            return model.compute_task_accuracy(output, calib_target)

        if hasattr(model, "exit_threshold"):
            output = model(calib_data, labels=calib_target, return_exit_outputs=False)
        else:
            output = model(calib_data)

        logits = output.logits if hasattr(output, "logits") else output
        if isinstance(logits, tuple):
            logits = logits[0]

        pred = torch.argmax(logits, dim=1)
        correct = torch.sum(pred == calib_target).cpu().item()
        return correct / calib_target.shape[0]

    def set_quant_args(self, quant_args):
        self.quant_args = quant_args

    def apply_quantization(self, model, quant_args=None, *, arch_output_dir: str | None = None):
        start_time = time.time()
        quant_args = quant_args or self.quant_args

        if isinstance(model, HighwayModelInterface):
            with model.early_exit_disabled():
                model = self._apply_injection(model)
                model = self._apply_quantization(model, quant_args, arch_output_dir=arch_output_dir)
        elif hasattr(model, "exit_threshold"):
            original_threshold = model.exit_threshold
            model.exit_threshold = 10.0
            try:
                model = self._apply_injection(model)
                model = self._apply_quantization(model, quant_args, arch_output_dir=arch_output_dir)
            finally:
                model.exit_threshold = original_threshold
        else:
            model = self._apply_injection(model)
            model = self._apply_quantization(model, quant_args, arch_output_dir=arch_output_dir)

        logger.info(f"Quantization process finished in {time.time() - start_time:.2f} seconds.")
        return model

    @abstractmethod
    def _apply_injection(self, model):
        raise NotImplementedError("This method should be overridden by subclasses.")

    @abstractmethod
    def _apply_quantization(self, model, quant_args=None, *, arch_output_dir: str | None = None):
        raise NotImplementedError("This method should be overridden by subclasses.")

    @abstractmethod
    def re_quantize_model(
        self,
        fp_model,
        quantized_model_dict,
        next_quant_args,
        previous_quant_args,
        *,
        arch_output_dir: str | None = None,
    ):
        pass
