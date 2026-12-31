__all__ = [
    "SearchStrategy",
    "create_bops_config_from_model",
    "simulate_curve_in_memory",
]


def __getattr__(name: str):
    if name == "create_bops_config_from_model":
        from .bops import create_bops_config_from_model

        return create_bops_config_from_model
    if name == "simulate_curve_in_memory":
        from .mpq import simulate_curve_in_memory

        return simulate_curve_in_memory
    if name == "SearchStrategy":
        from .strategy import SearchStrategy

        return SearchStrategy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
