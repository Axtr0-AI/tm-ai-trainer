"""Reading the trainer's saved files without letting a file run code.

A ``.pt`` file is a pickle. Read the ordinary way, a pickle can name any function of any
installed package and have it called, so a driver or run folder handed over by someone else
could run whatever its maker wanted the moment the trainer opened it. PyTorch's safe loader
(``weights_only=True``) refuses everything but tensors, numbers, text, lists and dicts.

The trainer's own files also hold numpy arrays and numpy's random-number states, which the
safe loader does not know by itself. The names below are the pieces numpy needs to put such
values back together. They only build data; none of them can be made to run a command.
Anything else in a file is refused, with an error that names it.
"""

from __future__ import annotations

from typing import Any


def _allowed() -> list[Any]:
    import numpy as np

    core = getattr(np, "_core", None) or np.core  # numpy 2 / numpy 1
    allowed: list[Any] = [
        np.ndarray, np.dtype, core.multiarray._reconstruct, core.multiarray.scalar,
        bytes, bytearray,  # plain runs of bytes (a saved replay's packed rows)
    ]  # fmt: skip
    # The dtype classes of the numbers the trainer stores (numpy names them per kind).
    for kind in (
        "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
        "float16", "float32", "float64",
    ):  # fmt: skip
        allowed.append(type(np.dtype(kind)))
    # A saved random-number generator: its kind and its numbers.
    random = np.random
    for owner, name in (
        (getattr(random, "_pickle", None), "__generator_ctor"),
        (getattr(random, "_pickle", None), "__bit_generator_ctor"),
        (getattr(random, "_pickle", None), "__randomstate_ctor"),
        (random, "Generator"),
        (random, "PCG64"),
        (random, "MT19937"),
        (random, "RandomState"),
        (getattr(random, "_pcg64", None), "PCG64"),
        (getattr(random, "_mt19937", None), "MT19937"),
    ):
        item = getattr(owner, name, None) if owner is not None else None
        if item is not None and item not in allowed:
            allowed.append(item)
    return allowed


def load_state(source: Any, map_location: Any = "cpu") -> Any:
    """What a saved file holds, read so that the file cannot run code.

    ``source`` is a path or an open binary file. Raises what ``torch.load`` raises; a file
    that holds something other than data is refused with ``pickle.UnpicklingError``.
    """

    import torch

    with torch.serialization.safe_globals(_allowed()):
        return torch.load(source, map_location=map_location, weights_only=True)
