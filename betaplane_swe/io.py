"""xarray-based NetCDF logger for the betaplane_swe solver.

Each call to `append` adds one snapshot of (u, v, h, q, C, Q_ext, Q_L) along
with the diagnosed centroid coordinates to an in-memory list; calling
`save` flushes the list to disk as a single NetCDF file.

For long runs with many snapshots, callers may instead create a logger,
append, and periodically call `save` to checkpoint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import xarray as xr


@dataclass
class NCLogger:
    """Append-only NetCDF logger keyed by experiment name."""

    path: str
    x: np.ndarray
    y: np.ndarray
    attrs: Dict[str, float] = field(default_factory=dict)
    times: List[float] = field(default_factory=list)
    fields: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    scalars: Dict[str, List[float]] = field(default_factory=dict)

    def append(
        self,
        t: float,
        twoD: Dict[str, np.ndarray],
        scalars: Optional[Dict[str, float]] = None,
    ) -> None:
        """Add a snapshot.

        `twoD` maps field name -> 2-D array of shape (Ny, Nx).
        `scalars` maps name -> float (e.g. centroid coordinates, KE).
        """
        self.times.append(float(t))
        for name, arr in twoD.items():
            self.fields.setdefault(name, []).append(np.asarray(arr).copy())
        if scalars:
            for name, val in scalars.items():
                self.scalars.setdefault(name, []).append(float(val))

    def save(self) -> None:
        if not self.times:
            return
        time = np.asarray(self.times, dtype=float)
        data_vars: Dict[str, xr.DataArray] = {}
        for name, frames in self.fields.items():
            stacked = np.stack(frames, axis=0)
            data_vars[name] = xr.DataArray(
                stacked,
                dims=("time", "y", "x"),
                coords={"time": time, "y": self.y, "x": self.x},
            )
        for name, vals in self.scalars.items():
            data_vars[name] = xr.DataArray(
                np.asarray(vals, dtype=float),
                dims=("time",),
                coords={"time": time},
            )
        ds = xr.Dataset(data_vars=data_vars, attrs=self.attrs)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        ds.to_netcdf(self.path)


__all__ = ["NCLogger"]
