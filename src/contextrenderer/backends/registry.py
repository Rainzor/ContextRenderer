"""Resolve built-in renderers without importing model dependencies up front."""

DEFAULT_BACKEND = "minimax_h3"


def get_backend(name: str = DEFAULT_BACKEND):
    if name == "minimax_h3":
        from .minimax_h3 import backend

        return backend
    raise ValueError(f"Unsupported backend: {name}")
