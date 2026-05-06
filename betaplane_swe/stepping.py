"""Third-order Adams-Bashforth time integrator.

The first step uses forward Euler; the second uses 2nd-order AB; subsequent
steps use 3rd-order AB.  Mirrors the structure of the spherical-harmonic
`AdamsBashforth.AdamBash` integrator next door but acts on a packed
(4, Ny, Nx) array of (u, v, h, q) tendencies.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


class AB3Stepper:
    """Adams-Bashforth-3 time stepper for a packed state array.

    The user supplies a callable `rhs(state_packed, t) -> tendencies_packed`
    that returns an array of the same shape as the packed state.  The
    stepper keeps two history arrays internally (the right-hand side at
    times n-1 and n-2).
    """

    def __init__(self, rhs: Callable[[np.ndarray, float], np.ndarray]) -> None:
        self.rhs = rhs
        self.ncycle = 0
        self.fnow: Optional[np.ndarray] = None
        self.fold: Optional[np.ndarray] = None

    def step(self, state: np.ndarray, t: float, dt: float) -> tuple[np.ndarray, float]:
        fnew = self.rhs(state, t)
        if self.ncycle == 0:
            new_state = state + dt * fnew
        elif self.ncycle == 1:
            new_state = state + dt * (1.5 * fnew - 0.5 * self.fnow)
        else:
            new_state = state + dt * (
                (23.0 / 12.0) * fnew
                - (16.0 / 12.0) * self.fnow
                + (5.0 / 12.0) * self.fold
            )
        self.fold = None if self.fnow is None else self.fnow.copy()
        self.fnow = fnew.copy()
        self.ncycle += 1
        return new_state, t + dt


__all__ = ["AB3Stepper"]
