"""`min_cells` promises a floor it never checked, and `bounds` can defeat it.

`tetrahedralize(min_cells=4)` exists because one element through a thickness
cannot carry the strain gradient that *is* bending — its own docstring says a
starved beam reads about 30x too compliant. But the floor is applied to the
cell count across the **bounds**, and nothing verified it reached the
**part**. Pass a `bounds` much larger than the geometry and the floor is
satisfied while the part occupies one cell.

The failure is silent and it is not small: measured on a 60 x 10 x 8 box,
cubic bounds at resolution 8 return a **three-tetrahedron** fragment carrying
**6%** of the volume, as a valid mesh. A solve on it produces deflections that
look entirely reasonable — which is how a load sweep in session 152 came to
compare a solve on an 8 x 8 section against closed-form theory for a 10 x 8
one, and read a ratio half of what the same beam gives on the default path.
"""

import warnings

import numpy as np
import pytest

from softcad.fields import primitives as prim
from softcad.sim.tetmesh import (
    CELL_ELONGATION_WARN,
    MIN_PART_CELLS,
    tetrahedralize,
    tight_bounds,
)

DRAWN = (60.0, 10.0, 8.0)
NOMINAL_VOLUME = DRAWN[0] * DRAWN[1] * DRAWN[2]


def _beam():
    return prim.box(DRAWN)


def _measure(mesh):
    vertices = np.asarray(mesh.vertices)
    tets = np.asarray(mesh.tets)
    corner = vertices[tets]
    signed = np.einsum("ij,ij->i", corner[:, 1] - corner[:, 0],
                       np.cross(corner[:, 2] - corner[:, 0],
                                corner[:, 3] - corner[:, 0])) / 6.0
    used = vertices[np.unique(tets)]
    return {
        "tets": len(tets),
        "volume": float(signed.sum()),
        "extent": used.max(axis=0) - used.min(axis=0),
    }


def _mesh(bounds, resolution):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh = tetrahedralize(_beam(), resolution=resolution, bounds=bounds)
    fired = [w for w in caught if "meshed part spans" in str(w.message)]
    return mesh, bool(fired)


class TestTheDefaultPathIsSound:
    """Established before anything else: if `bounds=None` were also wrong,
    the guard below would be papering over a broken mesher rather than over a
    misused argument."""

    @pytest.mark.parametrize("resolution", [8, 14, 20])
    def test_it_reproduces_the_drawn_box(self, resolution):
        mesh, warned = _mesh(None, resolution)
        measured = _measure(mesh)
        assert not warned
        assert measured["volume"] / NOMINAL_VOLUME == pytest.approx(1.027, abs=0.02)
        assert np.allclose(measured["extent"], DRAWN, rtol=0.02), measured["extent"]

    def test_it_is_stable_across_resolution(self):
        """Same volume at 8, 14 and 20 — a stair-stepped mesher that happened
        to be right once would not be."""
        volumes = [_measure(_mesh(None, r)[0])["volume"] for r in (8, 14, 20)]
        assert max(volumes) - min(volumes) < 1.0, volumes

    def test_tight_bounds_is_what_the_default_uses(self):
        low, high = tight_bounds(_beam())
        span = np.asarray(high) - np.asarray(low)
        assert np.all(span < np.asarray(DRAWN) * 1.3), span


class TestLooseBoundsDefeatTheFloor:
    def test_a_fragment_is_warned_about(self):
        """Three tetrahedra and 6% of the part, previously returned in
        silence."""
        mesh, warned = _mesh(((-34, -34, -34), (34, 34, 34)), 8)
        measured = _measure(mesh)
        assert measured["tets"] < 10, measured
        assert measured["volume"] / NOMINAL_VOLUME < 0.2, measured
        assert warned, "a three-tet fragment was returned without complaint"

    def test_the_default_path_is_never_warned_about(self):
        for resolution in (6, 8, 14, 20, 28):
            _, warned = _mesh(None, resolution)
            assert not warned, f"the default path warned at resolution {resolution}"

    def test_a_merely_coarse_mesh_is_not_warned_about(self):
        """The guard separates *not the part* from *the part, coarsely*.

        Loose bounds at resolution 14 give 0.78 of the volume — degraded, and
        inside the stair-stepping the tier envelope already documents. A guard
        that fired here would be reporting the known error as a defect.
        """
        mesh, warned = _mesh(((-34, -8, -8), (34, 8, 8)), 14)
        measured = _measure(mesh)
        assert 0.7 < measured["volume"] / NOMINAL_VOLUME < 0.9, measured
        assert not warned

    def test_the_measured_discrepancy_that_started_this(self):
        """Session 152's load sweep used cubic bounds and got an 8 x 8
        section for a 10 x 8 beam. Pinned as a measurement, because the
        deflection ratio it produced was half the default path's and looked
        perfectly plausible.
        """
        loose = _measure(_mesh(((-34, -8, -8), (34, 8, 8)), 14)[0])
        default = _measure(_mesh(None, 14)[0])
        assert loose["extent"][1] == pytest.approx(8.0, abs=0.1)
        assert default["extent"][1] == pytest.approx(10.0, abs=0.2)
        # Bending stiffness goes as the width, so a 20% narrow section is a
        # 20% error in the closed form it gets compared against.
        assert default["extent"][1] / loose["extent"][1] > 1.2


class TestTheGuardItself:
    def test_the_threshold_is_what_it_says(self):
        assert MIN_PART_CELLS == 2

    def test_a_part_thinner_than_one_cell_still_raises_the_old_error(self):
        """The pre-existing check fires only when *nothing* is inside, which
        is far too late — but it must still fire."""
        with pytest.raises(ValueError, match="no tets inside the field"):
            tetrahedralize(_beam(), resolution=8,
                           bounds=((-64, -64, -64), (64, 64, 64)))

    def test_the_message_names_the_axis_and_the_way_out(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tetrahedralize(_beam(), resolution=8,
                           bounds=((-34, -34, -34), (34, 34, 34)))
        message = next(str(w.message) for w in caught
                       if "meshed part spans" in str(w.message))
        assert "bounds=None" in message
        assert "tight_bounds" in message


class TestCellsStretchedPastTheEnvelope:
    """The envelope 0.36-0.56 was characterised on near-cubic cells.

    `tetrahedralize` keeps cells near-cubic by giving each axis a
    proportional count — and then `min_cells` floors the thin ones, which is
    necessary and which creates the anisotropy the docstring warns about. For
    a slender part, or a coarse `resolution`, the long axis stays coarse while
    the thin ones are held at the floor.

    Measured on Ecoflex cantilevers, each with a plateau verified over load:

        L=30  res 9   elongation 1.63   ratio 0.500
        L=60  res 14  elongation 2.15   ratio 0.517
        L=60  res 9   elongation 3.34   ratio 0.409
        L=60  res 5   elongation 6.01   ratio 0.237
        L=120 res 9   elongation 6.67   ratio 0.210

    It is elongation and not shape: the *same* 60mm beam reads 0.517, 0.409
    and 0.237 as its cells stretch. The last two rows sit 40% below the band
    this project quotes, on the default path, with correct volume.
    """

    def _elongation(self, size, resolution):
        low, high = (np.asarray(b, dtype=float) for b in tight_bounds(prim.box(size)))
        extent = high - low
        counts = np.maximum(np.round(extent / extent.max() * resolution).astype(int), 4)
        cell = extent / counts
        return float(cell.max() / cell.min())

    def _warned(self, size, resolution):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tetrahedralize(prim.box(size), resolution=resolution)
        return any("longer than they are thin" in str(w.message) for w in caught)

    @pytest.mark.parametrize("size,resolution,expected", [
        ((30.0, 10.0, 8.0), 9, 1.63),
        ((60.0, 10.0, 8.0), 14, 2.15),
        ((60.0, 10.0, 8.0), 9, 3.34),
        ((60.0, 10.0, 8.0), 5, 6.01),
        ((120.0, 10.0, 8.0), 9, 6.67),
    ])
    def test_the_recorded_elongations_still_hold(self, size, resolution, expected):
        """The table is evidence only while it describes the mesher."""
        assert self._elongation(size, resolution) == pytest.approx(expected, abs=0.05)

    def test_in_band_cases_are_silent(self):
        for size, resolution in (((30.0, 10.0, 8.0), 9),
                                 ((60.0, 10.0, 8.0), 14),
                                 ((60.0, 10.0, 8.0), 9)):
            assert not self._warned(size, resolution), (size, resolution)

    def test_out_of_band_cases_warn(self):
        for size, resolution in (((60.0, 10.0, 8.0), 5),
                                 ((120.0, 10.0, 8.0), 9)):
            assert self._warned(size, resolution), (size, resolution)

    def test_a_cube_is_never_elongated(self):
        assert self._elongation((20.0, 20.0, 20.0), 8) == pytest.approx(1.0, abs=0.01)
        assert not self._warned((20.0, 20.0, 20.0), 8)

    def test_the_threshold_separates_the_measured_rows(self):
        """Pinned against the table rather than asserted: if the floor moves
        without the measurements moving, this fails and says so."""
        in_band = [1.63, 2.15, 3.34]
        out_of_band = [6.01, 6.67]
        assert max(in_band) < CELL_ELONGATION_WARN < min(out_of_band)

    def test_the_message_says_what_to_do(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tetrahedralize(prim.box((120.0, 10.0, 8.0)), resolution=9)
        message = next(str(w.message) for w in caught
                       if "longer than they are thin" in str(w.message))
        assert "0.36-0.56" in message
        assert "resolution" in message
