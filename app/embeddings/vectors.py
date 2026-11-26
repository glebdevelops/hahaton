import math
import struct
from collections.abc import Sequence


def normalized(vector: Sequence[float], dimension: int) -> tuple[float, ...]:
    if len(vector) != dimension or not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding has an invalid dimension or non-finite values")
    scale = max(map(abs, vector))
    if scale == 0:
        raise ValueError("Embedding is a zero vector")
    scaled = tuple(value / scale for value in vector)
    norm = math.hypot(*scaled)
    return tuple(value / norm for value in scaled)


def pack(vector: Sequence[float], dimension: int) -> bytes:
    return struct.pack(f"<{dimension}f", *normalized(vector, dimension))


def unpack(data: bytes, dimension: int) -> tuple[float, ...]:
    return struct.unpack(f"<{dimension}f", data)


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    left_unit = normalized(left, len(left))
    right_unit = normalized(right, len(left))
    return unit_dot(left_unit, right_unit)


def unit_dot(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(left, right, strict=True))))
