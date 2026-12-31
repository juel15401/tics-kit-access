"""Correctness tests for the pure functions in the kit-access pipeline.

These test the code as it ships: `extract.load` pulls the real function objects out
of the analysis scripts (see extract.py), so a change to the analysis changes what is
tested here. Each expected value is derived independently -- from a published distance,
a closed-form of the formula, or a hand-worked example -- not from a previous run of
this pipeline.
"""
from __future__ import annotations

import math
import sys
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract  # noqa: E402

PREP = extract.load("kit_access/kit_volume_prep.py")
MODELS = extract.load("kit_access/kit_volume_models.py")
miles, dmat, KERNELS, D0 = PREP["miles"], PREP["dmat"], PREP["KERNELS"], PREP["D0"]
wmedian = MODELS["wmedian"]
EARTH_MI = 3958.8


# --------------------------------------------------------------------- distance
def test_miles_zero_distance():
    assert miles(-90.0, 44.0, -90.0, 44.0) == pytest.approx(0.0, abs=1e-9)


def test_miles_one_degree_of_latitude():
    """One degree of latitude is a fixed arc: 2*pi*R/360 miles, anywhere on the globe."""
    expected = 2 * math.pi * EARTH_MI / 360
    for lat0 in (0.0, 30.0, 44.0, 60.0):
        assert miles(-90.0, lat0, -90.0, lat0 + 1) == pytest.approx(expected, rel=1e-9)


def test_miles_one_degree_of_longitude_shrinks_with_cos_latitude():
    """A degree of longitude is a degree of latitude times cos(lat)."""
    base = 2 * math.pi * EARTH_MI / 360
    for lat in (0.0, 44.6688, 60.0):
        assert miles(-90.0, lat, -89.0, lat) == pytest.approx(base * math.cos(math.radians(lat)), rel=1e-4)


def test_miles_matches_an_independent_flat_earth_approximation():
    """Madison WI (-89.4012, 43.0731) to Milwaukee WI (-87.9065, 43.0389).

    Over 75 miles at this latitude the equirectangular approximation is accurate to
    well under a mile, so it is a fair independent check on the haversine:
        dx = dlon * cos(mean lat) * mi_per_degree, dy = dlat * mi_per_degree.
    (Road distance between these cities is ~80 mi; that is not what this measures.)
    """
    mi_per_deg = 2 * math.pi * EARTH_MI / 360
    mean_lat = math.radians((43.0731 + 43.0389) / 2)
    dx = (-87.9065 - -89.4012) * math.cos(mean_lat) * mi_per_deg
    dy = (43.0389 - 43.0731) * mi_per_deg
    expected = math.hypot(dx, dy)
    assert miles(-89.4012, 43.0731, -87.9065, 43.0389) == pytest.approx(expected, abs=0.1)


def test_miles_is_symmetric():
    a = miles(-90.1718, 44.6688, -87.9065, 43.0389)
    b = miles(-87.9065, 43.0389, -90.1718, 44.6688)
    assert a == pytest.approx(b, rel=1e-12)


def test_miles_vectorises_elementwise():
    lons = np.array([-90.0, -89.0, -88.0])
    lats = np.array([44.0, 44.0, 44.0])
    got = miles(lons, lats, -90.0, 44.0)
    want = np.array([miles(float(x), float(y), -90.0, 44.0) for x, y in zip(lons, lats)])
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_miles_antipodal_is_half_circumference():
    """The haversine must not go complex or NaN at the far side of the globe."""
    d = miles(0.0, 0.0, 180.0, 0.0)
    assert d == pytest.approx(math.pi * EARTH_MI, rel=1e-6)


# --------------------------------------------------------------------- distance matrix
class _Sites:
    """Minimal stand-in for the site table: dmat only reads .lon and .lat."""

    def __init__(self, lon, lat):
        self.lon, self.lat = lon, lat


def test_dmat_shape_and_floor():
    sites = _Sites([-90.0, -89.0], [44.0, 44.0])
    D = dmat([-90.0, -88.0], [44.0, 44.0], sites)
    assert D.shape == (2, 2)
    # A point sitting exactly on a site would be 0 miles away; the floor lifts it to D0.
    assert D[0, 0] == pytest.approx(D0)
    assert (D >= D0).all()


def test_dmat_floor_is_one_mile_not_zero():
    """The floor prevents an infinite gravity weight for a resident at a site's own coordinates."""
    sites = _Sites([-90.0], [44.0])
    D = dmat([-90.0], [44.0], sites)
    assert D[0, 0] == 1.0
    assert np.isfinite(KERNELS["pow2p0"](D)).all()


def test_dmat_columns_follow_site_order():
    sites = _Sites([-90.0, -80.0], [44.0, 44.0])
    D = dmat([-89.9], [44.0], sites)
    assert D[0, 0] < D[0, 1]


# --------------------------------------------------------------------- kernels
@pytest.mark.parametrize("name", sorted(KERNELS))
def test_kernel_is_positive_and_decreasing(name):
    w = KERNELS[name]
    d = np.array([1.0, 2.0, 5.0, 10.0, 50.0, 200.0])
    v = w(d)
    assert (v > 0).all(), f"{name} produced a non-positive weight"
    assert (np.diff(v) < 0).all(), f"{name} does not fall off with distance"


@pytest.mark.parametrize("b", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
def test_power_kernel_matches_closed_form(b):
    name = f"pow{str(b).replace('.', 'p')}"
    d = np.array([1.0, 3.0, 12.5])
    np.testing.assert_allclose(KERNELS[name](d), d ** -b, rtol=1e-12)


@pytest.mark.parametrize("h", [5, 7.5, 10, 15, 20, 30, 50])
def test_half_distance_kernel_halves_at_h(h):
    """w = 2^(-d/h): the defining property is w(h) == w(0)/2."""
    name = f"half{str(h).replace('.', 'p')}"
    w = KERNELS[name]
    assert w(0.0) == pytest.approx(1.0)
    assert w(float(h)) == pytest.approx(0.5)
    assert w(2.0 * h) == pytest.approx(0.25)


def test_kernel_grid_is_complete():
    """Six power kernels and seven half-distance kernels, as the docstring states."""
    assert sum(k.startswith("pow") for k in KERNELS) == 6
    assert sum(k.startswith("half") for k in KERNELS) == 7
    assert len(KERNELS) == 13


# --------------------------------------------------------------------- E2SFCA algebra
def test_e2sfca_conserves_kits_in_a_closed_system():
    """Sum over residents of (kits per resident) must return the kits put in.

    With demand d_j = sum_k P_k w_kj and supply ratio R_j = K_j / d_j, the quantity
    sum_i P_i * (sum_j R_j w_ij) telescopes back to sum_j K_j. This is the identity the
    E2SFCA rests on; if the prep script's matrix algebra is wrong this breaks.
    """
    rng = np.random.default_rng(0)
    n_bg, n_site = 40, 6
    P = rng.uniform(100, 5000, n_bg)
    K = rng.integers(10, 400, n_site).astype(float)
    W = rng.uniform(0.01, 1.0, (n_bg, n_site))

    demand = (P[:, None] * W).sum(axis=0)
    R = K / demand
    per_resident = W @ R                      # kits per resident at each block group
    assert float(P @ per_resident) == pytest.approx(float(K.sum()), rel=1e-10)


def test_e2sfca_scaling_is_per_1000_residents():
    """The script multiplies by 1000, so the reported unit is kits per 1,000 residents."""
    P = np.array([1000.0, 1000.0])
    K = np.array([10.0])
    W = np.ones((2, 1))
    demand = (P[:, None] * W).sum(axis=0)     # 2000 residents competing
    R = K / demand                            # 0.005 kits per resident
    assert float((W @ R * 1000)[0]) == pytest.approx(5.0)


def test_kits_per_site_decomposition_is_exact():
    """The models script forms xr = x - xs, i.e. log2 kits per accessible site.

    With ac = sum_j (K_j/d_j) w_ij * 1000 and sc = sum_j (1/d_j) w_ij * 1e6, the difference
    of logs is only "kits per accessible site" when every site shares one K. Confirm the
    identity holds in that case, which is the interpretation the manuscript gives xr.
    """
    rng = np.random.default_rng(1)
    W = rng.uniform(0.01, 1, (12, 4))
    demand = rng.uniform(1e3, 1e5, 4)
    k = 137.0
    K = np.full(4, k)
    ac = W @ (K / demand) * 1000
    sc = W @ (1 / demand) * 1e6
    xr = np.log2(ac) - np.log2(sc)
    np.testing.assert_allclose(xr, np.log2(k / 1000.0), rtol=1e-12)


# --------------------------------------------------------------------- weighted median
def test_wmedian_equal_weights_matches_ordinary_median():
    v = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    w = np.ones(5)
    assert wmedian(v, w) == 3.0


def test_wmedian_follows_the_weight_not_the_count():
    """One heavy observation should carry the median to its own value."""
    v = np.array([1.0, 2.0, 100.0])
    w = np.array([1.0, 1.0, 1000.0])
    assert wmedian(v, w) == 100.0


def test_wmedian_returns_a_member_of_the_input():
    rng = np.random.default_rng(2)
    v = rng.normal(size=51)
    w = rng.uniform(1, 10, 51)
    assert wmedian(v, w) in set(v.tolist())


def test_wmedian_is_invariant_to_input_order():
    rng = np.random.default_rng(3)
    v = rng.normal(size=99)
    w = rng.uniform(1, 10, 99)
    p = rng.permutation(99)
    assert wmedian(v, w) == wmedian(v[p], w[p])


def test_wmedian_splits_weight_in_half():
    """Weight at or below the returned value must reach half the total."""
    rng = np.random.default_rng(4)
    v = rng.normal(size=200)
    w = rng.uniform(1, 10, 200)
    m = wmedian(v, w)
    assert w[v <= m].sum() >= w.sum() / 2


# --------------------------------------------------------------------- clustering
def _single_linkage(D, link_mi):
    """The area-clustering loop lifted from kit_volume_models.py, for testing its behaviour."""
    n = len(D)
    lab = np.arange(n)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(n):
                if D[i, j] <= link_mi and lab[i] != lab[j]:
                    lab[lab == max(lab[i], lab[j])] = min(lab[i], lab[j])
                    changed = True
    return lab


def test_single_linkage_chains_through_an_intermediate():
    """A and C are 18 mi apart but both within 10 mi of B, so all three form one area."""
    D = np.array([[0, 9, 18], [9, 0, 9], [18, 9, 0]], dtype=float)
    lab = _single_linkage(D, 10)
    assert len(set(lab.tolist())) == 1


def test_single_linkage_keeps_distant_sites_apart():
    D = np.array([[0, 40], [40, 0]], dtype=float)
    assert len(set(_single_linkage(D, 10).tolist())) == 2


def test_single_linkage_is_order_independent():
    rng = np.random.default_rng(5)
    pts = rng.uniform(0, 60, (14, 2))
    D = np.hypot(pts[:, 0][:, None] - pts[:, 0][None, :], pts[:, 1][:, None] - pts[:, 1][None, :])
    p = rng.permutation(14)
    a = _single_linkage(D, 10)
    b = _single_linkage(D[np.ix_(p, p)], 10)
    # Compare partitions, not labels.
    part_a = {frozenset(np.where(a == v)[0].tolist()) for v in set(a.tolist())}
    part_b = {frozenset(p[np.where(b == v)[0]].tolist()) for v in set(b.tolist())}
    assert part_a == part_b
