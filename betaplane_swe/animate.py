"""State-evolution GIF builder used at the end of `run()`.

Produces a 2x2 panel movie (h, q, C, Q_ext+Q_L) per output time step, with
the x-argmax of `-div(u)` (red x) and `-div(uq)` (magenta o) overlaid in
the equator-band so the moving disturbance is visually tracked.

The frame-rendering logic is the same as `scripts/make_state_gif_with_div_max.py`
(its CLI is preserved as a thin wrapper around `save_state_gif`).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _global_limits(da: np.ndarray, *, symmetric: bool) -> Tuple[float, float]:
    finite = np.isfinite(da)
    if not finite.any():
        return (-1.0, 1.0)
    if symmetric:
        bound = float(np.nanpercentile(np.abs(da[finite]), 99.5))
        if bound == 0.0:
            bound = 1.0
        return -bound, bound
    vmin = float(np.nanpercentile(da[finite], 0.5))
    vmax = float(np.nanpercentile(da[finite], 99.5))
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def _quiver_strides(x: np.ndarray, y: np.ndarray) -> Tuple[int, int]:
    sy = max(1, y.size // 18)
    sx = max(1, x.size // 30)
    return sx, sy


def _ddx_periodic(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * dx)


def _ddy_one_sided(f: np.ndarray, dy: float) -> np.ndarray:
    out = np.empty_like(f)
    out[1:-1] = (f[2:] - f[:-2]) / (2.0 * dy)
    out[0] = 0.0
    out[-1] = 0.0
    return out


def _argmax_xy(
    field: np.ndarray, x: np.ndarray, y: np.ndarray, y_lim: float
) -> Tuple[float, float]:
    my = np.abs(y) <= y_lim
    sub = field[my, :]
    j, i = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return float(x[i]), float(y[my][j])


def _draw_div_markers(ax, mx_u, my_u, mx_uq, my_uq) -> None:
    if np.isfinite(mx_u):
        ax.axvline(mx_u, color="red", lw=0.8, ls="--", alpha=0.55)
        ax.plot(mx_u, my_u, marker="x", color="red", ms=11, mew=2.2, zorder=10)
    if np.isfinite(mx_uq):
        ax.axvline(mx_uq, color="magenta", lw=0.8, ls=":", alpha=0.7)
        ax.plot(
            mx_uq, my_uq, marker="o", color="magenta", ms=8, mew=1.4,
            mec="black", mfc="magenta", zorder=10,
        )


def _render_frame(
    *,
    x, y, h, u, v, q, C, Q,
    title: str, out_path: str,
    h_lim, q_lim, C_lim, Q_lim,
    quiver: bool,
    mx_u: float, my_u: float,
    mx_uq: float, my_uq: float,
) -> None:
    has_moisture = q is not None and C is not None
    if has_moisture:
        fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), squeeze=False)
        panels = [
            ("h", h, "RdBu_r", h_lim, axes[0, 0]),
            ("q", q, "BrBG", q_lim, axes[0, 1]),
            ("C", C, "Reds", C_lim, axes[1, 0]),
            ("Q (Q_ext + Q_L)", Q, "PuOr_r", Q_lim, axes[1, 1]),
        ]
        first_ax = axes[0, 0]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), squeeze=False)
        panels = [
            ("h", h, "RdBu_r", h_lim, axes[0, 0]),
            ("Q (Q_ext + Q_L)", Q, "PuOr_r", Q_lim, axes[0, 1]),
        ]
        first_ax = axes[0, 0]

    for name, field, cmap, lim, ax in panels:
        im = ax.pcolormesh(
            x, y, field, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="auto"
        )
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        ax.set_title(name)
        ax.set_xlabel("x / L_d")
        ax.set_ylabel("y / L_d")
        _draw_div_markers(ax, mx_u, my_u, mx_uq, my_uq)

    if quiver:
        sx, sy = _quiver_strides(x, y)
        first_ax.quiver(
            x[::sx], y[::sy],
            u[::sy, ::sx], v[::sy, ::sx],
            color="k", scale=20.0, width=0.0025,
        )

    handles = [
        plt.Line2D([], [], marker="x", color="red", lw=0,
                   ms=11, mew=2.2,
                   label=r"max $-\nabla\!\cdot u$"),
    ]
    if has_moisture:
        handles.append(
            plt.Line2D([], [], marker="o", color="magenta", lw=0,
                       ms=8, mec="black", mfc="magenta",
                       label=r"max $-\nabla\!\cdot(uq)$")
        )
    first_ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_state_gif(
    nc_path: str,
    out_dir: str,
    *,
    stride: int = 1,
    fps: float = 8.0,
    quiver: bool = True,
    keep_frames: bool = False,
    gif_name: str = "state_movie_divmax.gif",
    y_lim_search: float = 3.0,
    verbose: bool = True,
) -> Optional[str]:
    """Render a state-evolution GIF from a run's NetCDF output.

    Parameters
    ----------
    nc_path : str
        Path to the NetCDF written by `run()`.
    out_dir : str
        Directory to write the GIF (and intermediate frames). Created if needed.
    stride : int
        Use every `stride`-th time step.
    fps : float
        Frames per second of the output GIF.
    quiver : bool
        Overlay (u, v) quivers on the `h` panel.
    keep_frames : bool
        Keep the intermediate per-frame PNGs.
    gif_name : str
        Filename (within `out_dir`) for the assembled GIF.
    y_lim_search : float
        Search `|y| <= y_lim_search` for the divergence-max marker.
    verbose : bool
        Print progress to stdout.

    Returns
    -------
    str or None
        Absolute path to the written GIF, or None if no frames could be rendered.
    """
    import xarray as xr  # heavy import; only needed when called

    nc_path = os.path.abspath(nc_path)
    if not os.path.isfile(nc_path):
        raise FileNotFoundError(nc_path)
    os.makedirs(out_dir, exist_ok=True)

    ds = xr.open_dataset(nc_path)
    t = np.asarray(ds["time"].values)
    x = np.asarray(ds["x"].values)
    y = np.asarray(ds["y"].values)
    h = np.asarray(ds["h"].values)
    u = np.asarray(ds["u"].values)
    v = np.asarray(ds["v"].values)
    q = np.asarray(ds["q"].values) if "q" in ds else None
    C = np.asarray(ds["C"].values) if "C" in ds else None
    Q_ext = np.asarray(ds["Q_ext"].values) if "Q_ext" in ds else np.zeros_like(h)
    Q_L = np.asarray(ds["Q_L"].values) if "Q_L" in ds else np.zeros_like(h)
    Q = Q_ext + Q_L
    ds.close()

    has_moisture = q is not None and C is not None

    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    indices = np.arange(0, t.size, max(1, int(stride)))
    if verbose:
        print(
            f"[gif] frames: {indices.size} of {t.size}  (stride={stride})  "
            f"-> {out_dir}",
            flush=True,
        )

    h_lim = _global_limits(h, symmetric=True)
    q_lim = _global_limits(q, symmetric=False) if has_moisture else (-1.0, 1.0)
    C_lim = (
        (0.0, max(1e-12, float(np.nanpercentile(C, 99.5))))
        if has_moisture
        else (0.0, 1.0)
    )
    Q_lim = _global_limits(Q, symmetric=True)

    frame_paths: List[str] = []
    for k, i in enumerate(indices):
        ndu_i = -(_ddx_periodic(u[i], dx) + _ddy_one_sided(v[i], dy))
        mx_u, my_u = _argmax_xy(ndu_i, x, y, y_lim_search)
        if has_moisture:
            nduq_i = -(
                _ddx_periodic(u[i] * q[i], dx) + _ddy_one_sided(v[i] * q[i], dy)
            )
            mx_uq, my_uq = _argmax_xy(nduq_i, x, y, y_lim_search)
        else:
            mx_uq, my_uq = float("nan"), float("nan")

        out_png = os.path.join(out_dir, f"frame_divmax_{k:06d}.png")
        _render_frame(
            x=x, y=y,
            h=h[i], u=u[i], v=v[i],
            q=q[i] if has_moisture else None,
            C=C[i] if has_moisture else None,
            Q=Q[i],
            title=f"t = {float(t[i]):.2f} T_0",
            out_path=out_png,
            h_lim=h_lim, q_lim=q_lim, C_lim=C_lim, Q_lim=Q_lim,
            quiver=quiver,
            mx_u=mx_u, my_u=my_u,
            mx_uq=mx_uq, my_uq=my_uq,
        )
        frame_paths.append(out_png)
        if verbose and (k + 1) % 25 == 0:
            print(f"[gif]   rendered {k + 1}/{indices.size}", flush=True)

    if not frame_paths:
        return None

    gif_path = os.path.join(out_dir, gif_name)
    duration_s = 1.0 / max(1.0, fps)

    written = False
    try:
        import imageio.v3 as iio  # type: ignore

        frames = [iio.imread(p) for p in frame_paths]
        iio.imwrite(gif_path, frames, duration=duration_s, loop=0)
        written = True
        if verbose:
            print(
                f"[gif] wrote {gif_path}  ({len(frames)} frames, {fps:g} fps, imageio)"
            )
    except Exception as exc:
        if verbose:
            print(f"[gif] imageio path failed ({exc}); trying Pillow", flush=True)

    if not written:
        try:
            from PIL import Image  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "neither imageio nor Pillow available; install one to build GIFs"
            ) from exc
        frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in frame_paths]
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(round(duration_s * 1000)),
            loop=0,
            optimize=False,
        )
        if verbose:
            print(f"[gif] wrote {gif_path}  ({len(frames)} frames, {fps:g} fps, Pillow)")

    if not keep_frames:
        for p in frame_paths:
            try:
                os.remove(p)
            except OSError:
                pass

    return gif_path


__all__ = ["save_state_gif"]
