"""Exact 8-NFE sampling schedule contract for MAGI-2-Preview v2 distillation."""
from __future__ import annotations

KNOTS_8_SIGMAS: tuple[float, ...] = (
    0.9998570084571838,
    0.9807354211807251,
    0.9543717503547668,
    0.922400951385498,
    0.87478107213974,
    0.8107281923294067,
    0.6997198462486267,
    0.5109485983848572,
    0.0,
)


def get_8nfe_sigmas(shift: float = 7.0) -> list[float]:
    """Return a defensive copy of the exact 9-node knots_8_sigmas schedule (shift=7.0 only)."""
    if abs(float(shift) - 7.0) > 1e-6:
        raise ValueError(f"v2 8-NFE distillation checkpoints only support shift=7.0, got shift={shift}")
    return list(KNOTS_8_SIGMAS)


def shifted_sigmas(num_steps: int, shift: float = 7.0) -> list[float]:
    """Continuous flow-matching time-shift formula used to snap 100-step scheduler knots."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    out: list[float] = []
    for i in range(num_steps):
        t = 1.0 - (i / float(num_steps))
        out.append((shift * t) / (1.0 + (shift - 1.0) * t))
    out.append(0.0)
    return out
