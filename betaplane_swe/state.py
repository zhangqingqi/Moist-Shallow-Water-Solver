"""State container for the moist shallow-water solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    """Prognostic fields plus the current time `t`.

    All 2-D arrays are shaped (Ny, Nx) with row index j corresponding to y
    and column index i to x.
    """

    u: np.ndarray
    v: np.ndarray
    h: np.ndarray
    q: np.ndarray
    t: float = 0.0

    @classmethod
    def zeros(cls, Ny: int, Nx: int) -> "State":
        zeros = np.zeros((Ny, Nx))
        return cls(
            u=zeros.copy(),
            v=zeros.copy(),
            h=zeros.copy(),
            q=zeros.copy(),
            t=0.0,
        )

    def copy(self) -> "State":
        return State(
            u=self.u.copy(),
            v=self.v.copy(),
            h=self.h.copy(),
            q=self.q.copy(),
            t=self.t,
        )

    def pack(self) -> np.ndarray:
        """Pack the four fields into a single (4, Ny, Nx) array."""
        return np.stack([self.u, self.v, self.h, self.q], axis=0)

    @classmethod
    def from_packed(cls, packed: np.ndarray, t: float) -> "State":
        return cls(u=packed[0], v=packed[1], h=packed[2], q=packed[3], t=t)


__all__ = ["State"]
