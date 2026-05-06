"""Tests for the smooth condensation centroid diagnostic."""

from __future__ import annotations

import numpy as np
import pytest

from betaplane_swe.forcing import condensation_centroid


def _gaussian(x, y, x0, y0, sx, sy):
    Y, X = np.meshgrid(y, x, indexing="ij")
    return np.exp(-(((X - x0) / sx) ** 2 + ((Y - y0) / sy) ** 2))


def test_centroid_recovers_simple_gaussian():
    x = np.linspace(0.0, 40.0, 200, endpoint=False)
    y = np.linspace(-5.0, 5.0, 51)
    field = _gaussian(x, y, x0=12.3, y0=0.4, sx=1.0, sy=1.0)
    xc, yc = condensation_centroid(field, x, y, threshold_frac=0.2)
    assert pytest.approx(xc, abs=0.1) == 12.3
    assert pytest.approx(yc, abs=0.1) == 0.4


def test_centroid_handles_periodic_seam():
    Lx = 40.0
    x = np.linspace(0.0, Lx, 200, endpoint=False)
    y = np.linspace(-5.0, 5.0, 51)
    # Place a Gaussian centred at x = 0.5, which is right next to the seam
    field = _gaussian(x, y, x0=0.5, y0=0.0, sx=1.5, sy=1.0)
    # add a copy near the seam from the other side
    field += _gaussian(x, y, x0=Lx - 0.4, y0=0.0, sx=1.5, sy=1.0)
    # Without prev info the centroid would land somewhere near Lx/2 if the
    # blob straddles the seam.  We test that giving prev=(0.0, 0.0) recovers
    # a position near the seam, not far across the domain.
    xc, yc = condensation_centroid(
        field, x, y, threshold_frac=0.2, prev=(0.0, 0.0), Lx=Lx
    )
    # answer should be near 0 (or Lx) modulo Lx
    assert min(xc, Lx - xc) < 1.0


def test_centroid_returns_none_when_field_zero():
    x = np.linspace(0.0, 5.0, 64)
    y = np.linspace(-2.0, 2.0, 33)
    field = np.zeros((y.size, x.size))
    assert condensation_centroid(field, x, y) is None
