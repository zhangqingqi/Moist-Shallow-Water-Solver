"""Diagnostic plots: maps, equatorial slices, Hovmollers, centre tracking."""

from __future__ import annotations

import os
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg", force=False)        # respect $MPLBACKEND if set
import matplotlib.pyplot as plt           # noqa: E402

import numpy as np


def _symmetric_limits(field: np.ndarray) -> tuple[float, float]:
    bound = float(np.nanmax(np.abs(field)))
    if not np.isfinite(bound) or bound == 0.0:
        bound = 1.0
    return -bound, bound


def _nearest_index(arr: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(arr - value)))


def map_panel(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    field: np.ndarray,
    *,
    title: str,
    cmap: str = "RdBu_r",
    symmetric: bool = True,
    contour: Optional[np.ndarray] = None,
    contour_levels: Optional[Iterable[float]] = None,
) -> None:
    if symmetric:
        vmin, vmax = _symmetric_limits(field)
    else:
        vmin = float(np.nanmin(field))
        vmax = float(np.nanmax(field))
        if vmin == vmax:
            vmax = vmin + 1.0
    im = ax.pcolormesh(x, y, field, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    if contour is not None:
        levels = contour_levels if contour_levels is not None else 8
        ax.contour(x, y, contour, levels=levels, colors="k", linewidths=0.6)
    ax.set_title(title)
    ax.set_xlabel("x / L_d")
    ax.set_ylabel("y / L_d")


def save_state_figure(
    path: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    h: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    q: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
    Q: Optional[np.ndarray] = None,
    title: str = "",
) -> None:
    """Save a 2x2 (or 2x3) snapshot figure depending on which fields exist."""
    panels = [("h", h, "RdBu_r")]
    if q is not None:
        panels.append(("q", q, "BrBG"))
    if C is not None:
        panels.append(("C", C, "Reds"))
    if Q is not None:
        panels.append(("Q (Q_ext + Q_L)", Q, "PuOr_r"))

    n = len(panels)
    cols = 2 if n >= 2 else 1
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.0 * rows), squeeze=False)
    for ax, (name, field, cmap) in zip(axes.ravel(), panels):
        symmetric = name not in ("C",)
        map_panel(ax, x, y, field, title=name, cmap=cmap, symmetric=symmetric)
    # Add wind quivers on the h panel.
    h_ax = axes.ravel()[0]
    sy = max(1, y.size // 18)
    sx = max(1, x.size // 30)
    h_ax.quiver(
        x[::sx],
        y[::sy],
        u[::sy, ::sx],
        v[::sy, ::sx],
        color="k",
        scale=20.0,
        width=0.0025,
    )
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_equatorial_slice(
    path: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    h: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    q: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
    title: str = "",
) -> None:
    """Plot equatorial (y=0) slices of h, u, divergence, q, C."""
    j = _nearest_index(y, 0.0)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(x, h[j, :], label="h")
    axes[0].plot(x, u[j, :], label="u")
    if q is not None:
        axes[0].plot(x, q[j, :] - q[j, :].mean(), label="q'")
    axes[0].axhline(0.0, color="0.6", lw=0.5)
    axes[0].set_ylabel("nondim")
    axes[0].legend(loc="best", frameon=False)
    axes[0].set_title(title or "Equatorial slice (y=0)")

    div_u = np.gradient(u[j, :], x[1] - x[0])
    div_uq = (
        np.gradient(u[j, :] * (q[j, :] if q is not None else 0.0 * u[j, :]), x[1] - x[0])
    )
    axes[1].plot(x, -div_u, label="-div(u)")
    if q is not None:
        axes[1].plot(x, -div_uq, label="-div(u q)")
    if C is not None:
        axes[1].plot(x, C[j, :] / max(1e-30, C.max()), label="C / max(C)")
    axes[1].axhline(0.0, color="0.6", lw=0.5)
    axes[1].set_xlabel("x / L_d")
    axes[1].legend(loc="best", frameon=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_hovmoller(
    path: str,
    x: np.ndarray,
    times: np.ndarray,
    field_eq: np.ndarray,
    *,
    title: str = "",
    cmap: str = "RdBu_r",
) -> None:
    """Hovmoller (x, t) plot of an equatorial slice (y = 0)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    vmin, vmax = _symmetric_limits(field_eq)
    im = ax.pcolormesh(x, times, field_eq, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    plt.colorbar(im, ax=ax, label="value")
    ax.set_xlabel("x / L_d")
    ax.set_ylabel("t / T_0")
    ax.set_title(title or "Hovmoller (y = 0)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_center_track(
    path: str,
    times: np.ndarray,
    centers_h: Optional[np.ndarray] = None,
    centers_C: Optional[np.ndarray] = None,
    centers_Q: Optional[np.ndarray] = None,
    centers_div: Optional[np.ndarray] = None,
    centers_divuq: Optional[np.ndarray] = None,
    title: str = "",
) -> None:
    """Plot tracked centroids vs. time.

    `centers_div`, `centers_divuq` are the x-argmax of `-div(u)` and
    `-div(uq)` in the equator-band; they show the mass- and moisture-flux
    convergence peaks that drive the V21 §6.2 propagation.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    if centers_h is not None:
        ax.plot(times, centers_h, label="centre of -h", lw=1.5)
    if centers_C is not None:
        ax.plot(times, centers_C, label="centre of C", lw=1.5)
    if centers_Q is not None:
        ax.plot(times, centers_Q, label="centre of Q_L", lw=1.5, ls="--")
    if centers_div is not None:
        ax.plot(
            times,
            centers_div,
            label=r"argmax$_x$ $-\nabla\cdot\mathbf{u}$",
            color="red",
            lw=1.2,
            ls="-.",
        )
    if centers_divuq is not None:
        ax.plot(
            times,
            centers_divuq,
            label=r"argmax$_x$ $-\nabla\cdot(\mathbf{u}q)$",
            color="magenta",
            lw=1.2,
            ls=":",
        )
    ax.set_xlabel("t / T_0")
    ax.set_ylabel("x / L_d")
    ax.legend(loc="best", frameon=False, fontsize=9)
    ax.set_title(title or "Pattern centroid tracking")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


__all__ = [
    "map_panel",
    "save_state_figure",
    "save_equatorial_slice",
    "save_hovmoller",
    "save_center_track",
]
