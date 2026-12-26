"""Small, versioned ctypes interface. Arrays are owned by the caller."""

import ctypes as ct
import sys
from pathlib import Path

EXT = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
_V = ct.c_void_p
_I = ct.c_int
_U = ct.c_uint32

try:
    lib = ct.CDLL(str(Path(__file__).with_name("_native." + EXT)))
except OSError as exc:
    raise ImportError(
        "Cannot load AisleFlux. Install with 'python -m pip install .' from the repository."
    ) from exc

for _name, _restype, _params in [
    ("version", _U, []),
    ("graph_bytes", _U, [_U]),
    ("state_bytes", _U, []),
    ("graph_init", _I, [_V, _U, ct.c_char_p, _U, _U]),
    ("reset", _I, [_V, _V, _U, _U, _I, _V, _V, _I]),
    ("run", _I, [_V, _V, _U, _V]),
    ("stats", None, [_V, _V]),
    ("watch", _I, [_V, _I]),
    ("inspect", None, [_V, _V]),
]:
    _function = getattr(lib, "af_" + _name)
    _function.restype = _restype
    _function.argtypes = _params

if lib.af_version() != 1:
    raise ImportError("Incompatible AisleFlux native library, rebuild the package")

_ERRORS = (
    "",
    "Invalid dimensions (2–10,000 traversable tiles and at most 16,384 total tiles)",
    "Use '#', '.', and either zero or at least two 'o' stations",
    "All traversable tiles must be connected",
    "Robot count or index is out of bounds",
    "Assignments require distinct free starts and station goals different from their starts",
    "Unknown policy",
    "Simulation exceeds 65,535 ticks",
    "Weights must be signed Q8 values between -2048 and 2048",
    "Bad argument",
)


def check(code: int) -> None:
    if code:
        raise ValueError(_ERRORS[code])


def buffer(nbytes: int):
    return (ct.c_uint64 * ((nbytes + 7) // 8))()
