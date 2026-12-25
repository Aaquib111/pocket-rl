import functools
import os
from contextlib import nullcontext

import torch

PROFILE_ENABLED = os.getenv("TORCH_PROFILE", "0") == "1"


def trace_if_enabled(name: str | None = None):
    def decorator(fn):
        if not PROFILE_ENABLED:
            return fn  # Returns the raw function untouched at import time

        label = name or fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with torch.profiler.record_function(label):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


def trace_if_enabled_ctx(name: str):
    if PROFILE_ENABLED:
        return torch.profiler.record_function(name)
    return nullcontext()
