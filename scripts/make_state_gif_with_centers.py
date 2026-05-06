#!/usr/bin/env python3
"""Same as ``make_state_gif.py`` but overlays the centroid markers
``center_h_x`` (centre of -h depression) and ``center_C_x`` (centre of
condensation) on every panel of every frame.

Usage
-----
    python scripts/make_state_gif_with_centers.py \
        --nc output/exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05.nc

Markers
-------
* red ``x``   : centre of -h    (column ``center_h_x`` in the NetCDF)
* magenta ``o``: centre of C    (column ``center_C_x`` in the NetCDF)

All markers are drawn at y = 0 and stretched as a vertical dashed line so
their zonal positions are easy to compare across panels.
"""
from __future__ import annotations

import argparse
import os

_MPLCONFIGDIR = os.path.join("/tmp", f"matplotlib-{os.getuid()}")
os.makedirs(_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIGDIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def _global_limits(da: np.ndarray, *, symmetric: bool) -> tuple[float, float]:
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


def _quiver_strides(x: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    sy = max(1, y.size // 18)
    sx = max(1, x.size // 30)
    return sx, sy


def _draw_centers(ax, x_lim, y_lim, c_h, c_C):
    """Draw centre-of-h (red x) and centre-of-C (magenta o) on `ax`.

    A faint dashed vertical line at each centre helps the eye line them up
    across panels.
    """
    if np.isfinite(c_h):
        ax.axvline(c_h, color="red", lw=0.8, ls="--", alpha=0.55)
        ax.plot(c_h, 0.0, marker="x", color="red", ms=10, mew=2.0,
                label=r"centre $-h$" if ax.get_legend() is None else None,
                zorder=10)
    if np.isfinite(c_C):
        ax.axvline(c_C, color="magenta", lw=0.8, ls=":", alpha=0.7)
        ax.plot(c_C, 0.0, marker="o", color="magenta", ms=8, mew=1.4,
                mec="black", mfc="magenta",
                label=r"centre $C$" if ax.get_legend() is None else None,
                zorder=10)


def render_frame(
    *,
    x: np.ndarray,
    y: np.ndarray,
    h: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    q: np.ndarray,
    C: np.ndarray,
    Q: np.ndarray,
    title: str,
    out_path: str,
    h_lim: tuple[float, float],
    q_lim: tuple[float, float],
    C_lim: tuple[float, float],
    Q_lim: tuple[float, float],
    quiver: bool,
    c_h: float,
    c_C: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), squeeze=False)

    panels = [
        ("h", h, "RdBu_r", h_lim, axes[0, 0]),
        ("q", q, "BrBG", q_lim, axes[0, 1]),
        ("C", C, "Reds", C_lim, axes[1, 0]),
        ("Q (Q_ext + Q_L)", Q, "PuOr_r", Q_lim, axes[1, 1]),
    ]
    for name, field, cmap, lim, ax in panels:
        im = ax.pcolormesh(
            x, y, field, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="auto"
        )
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        ax.set_title(name)
        ax.set_xlabel("x / L_d")
        ax.set_ylabel("y / L_d")
        _draw_centers(ax, ax.get_xlim(), ax.get_ylim(), c_h, c_C)

    if quiver:
        sx, sy = _quiver_strides(x, y)
        axes[0, 0].quiver(
            x[::sx],
            y[::sy],
            u[::sy, ::sx],
            v[::sy, ::sx],
            color="k",
            scale=20.0,
            width=0.0025,
        )

    # One legend on the h panel summarising the markers.
    handles = [
        plt.Line2D([], [], marker="x", color="red", lw=0,
                   ms=10, mew=2.0, label=r"centre $-h$"),
        plt.Line2D([], [], marker="o", color="magenta", lw=0,
                   ms=8, mec="black", mfc="magenta", label=r"centre $C$"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper right", fontsize=8,
                      framealpha=0.85)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nc", required=True)
    p.add_argument("--outdir", default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--no-quiver", action="store_true")
    p.add_argument("--keep-frames", action="store_true")
    p.add_argument("--gif-name", default="state_movie_centers.gif")
    args = p.parse_args()

    nc_path = os.path.abspath(args.nc)
    if not os.path.isfile(nc_path):
        raise SystemExit(f"missing NetCDF: {nc_path}")
    stem = os.path.splitext(os.path.basename(nc_path))[0]
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    outdir = (
        args.outdir
        if args.outdir
        else os.path.join(repo_root, "figures", stem, "gif")
    )
    os.makedirs(outdir, exist_ok=True)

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
    cx_h = np.asarray(ds["center_h_x"].values) if "center_h_x" in ds else \
        np.full(t.size, np.nan)
    cx_C = np.asarray(ds["center_C_x"].values) if "center_C_x" in ds else \
        np.full(t.size, np.nan)
    ds.close()

    if q is None or C is None:
        raise SystemExit("This NetCDF doesn't contain q and C; not a moisture run.")

    indices = np.arange(0, t.size, max(1, int(args.stride)))
    print(
        f"frames: {indices.size} of {t.size}  (stride={args.stride})  -> {outdir}",
        flush=True,
    )

    h_lim = _global_limits(h, symmetric=True)
    q_lim = _global_limits(q, symmetric=False)
    C_lim = (0.0, max(1e-12, float(np.nanpercentile(C, 99.5))))
    Q_lim = _global_limits(Q, symmetric=True)

    frame_paths: list[str] = []
    for k, i in enumerate(indices):
        out_png = os.path.join(outdir, f"frame_centers_{k:06d}.png")
        render_frame(
            x=x,
            y=y,
            h=h[i],
            u=u[i],
            v=v[i],
            q=q[i],
            C=C[i],
            Q=Q[i],
            title=f"{stem}  t = {float(t[i]):.2f} T_0",
            out_path=out_png,
            h_lim=h_lim,
            q_lim=q_lim,
            C_lim=C_lim,
            Q_lim=Q_lim,
            quiver=not args.no_quiver,
            c_h=float(cx_h[i]),
            c_C=float(cx_C[i]),
        )
        frame_paths.append(out_png)
        if (k + 1) % 25 == 0:
            print(f"  rendered {k + 1}/{indices.size}", flush=True)

    gif_path = os.path.join(outdir, args.gif_name)
    duration_ms = max(1, int(round(1000.0 / max(1.0, args.fps))))

    written = False
    try:
        import imageio.v3 as iio  # type: ignore

        frames = [iio.imread(p) for p in frame_paths]
        iio.imwrite(gif_path, frames, duration=duration_ms / 1000.0, loop=0)
        written = True
        print(f"wrote {gif_path}  ({len(frames)} frames, {args.fps:g} fps, imageio)")
    except Exception as exc:
        print(f"imageio path failed ({exc}); trying Pillow", flush=True)

    if not written:
        try:
            from PIL import Image  # type: ignore
        except Exception as exc:
            raise SystemExit(
                "neither imageio nor Pillow available; install one to build GIFs"
            ) from exc
        frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in frame_paths]
        if not frames:
            raise SystemExit("no frames were rendered")
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )
        print(f"wrote {gif_path}  ({len(frames)} frames, {args.fps:g} fps, Pillow)")

    if not args.keep_frames:
        for p in frame_paths:
            try:
                os.remove(p)
            except OSError:
                pass


if __name__ == "__main__":
    main()
