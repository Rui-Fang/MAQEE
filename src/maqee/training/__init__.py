__all__ = ["ExperimentHelper", "HighwayTrainer"]


def __getattr__(name: str):
    if name == "ExperimentHelper":
        from .experiment import ExperimentHelper

        return ExperimentHelper
    if name == "HighwayTrainer":
        from .trainer import HighwayTrainer

        return HighwayTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
