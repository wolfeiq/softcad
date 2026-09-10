"""Stage 3: strain where a soft part meets a rigid one.

`library.gripper` already says where a soft robot tears: "a sharp re-entrant
corner between a rigid palm and a compliant finger is exactly where the part
tears first". A whole-part peak strain answers a different question -- it finds
the sharpest *geometry*, which is often nowhere near the stiffest *gradient*.

These tests are mostly about the three ways this number is known to be wrong
being reported rather than buried.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import PRESETS
from softcad.sim.boundary import AppliedLoad, FixedSupport, Selector
from softcad.sim.interface import (DEFAULT_CONTRAST, SEVERE_CONTRAST,
                                   interface_strain)
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.xpbd import XPBDSolver

SOFT = PRESETS["ecoflex_00_30"]
RIGID = PRESETS["pla"]

#: Every test below a real solve, so the file sits in the `solve` tier.
#: `pyproject.toml` sizes the tiers from measured durations: this file runs a
#: cantilever four times and measured at 108 s, which is five times the 20 s
#: threshold. Left unmarked it would move the fast tier from nine minutes to
#: eleven, and the fast tier exists to be run per commit.
#:
#: `TestTheGuards` and the threshold check are marked too rather than split
#: out: the guards take the module-scoped fixture, so deselecting the rest
#: would leave them paying for the solve alone.
pytestmark = pytest.mark.solve


def _solved(part, resolution=8):
    mesh = tetrahedralize(part, resolution=resolution)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 4.0,
                                             "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0,
                                            "side": "above"}), force=(0.02, 0.0, 0.0)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = XPBDSolver(mesh, bcs)
        solver.field = part
        result = solver.solve_to_rest(max_steps=80)
    return mesh, result


def _graded(start=10.0, end=25.0):
    beam = sc.box((14.0, 10.0, 60.0), center=(0.0, 0.0, 30.0))
    return beam.with_material(
        mfield.gradient(RIGID, SOFT, axis="z", start=start, end=end))


def _uniform():
    beam = sc.box((14.0, 10.0, 60.0), center=(0.0, 0.0, 30.0))
    return beam.with_material(mfield.uniform(SOFT))


@pytest.fixture(scope="module")
def graded():
    part = _graded()
    mesh, result = _solved(part)
    return part, mesh, result


class TestItFindsTheInterfaceAndRanksIt:
    def test_a_rigid_to_soft_grade_has_its_worst_strain_at_the_interface(self, graded):
        """The premise of the whole stage, checked rather than assumed.

        If the part's worst strain were somewhere else, an interface readout
        would be a curiosity. Measured on a PLA-into-Ecoflex beam it is the
        interface, at a share of 1.00.
        """
        part, mesh, result = graded
        report = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                  part.material)
        assert report.found
        assert report.share_of_part_peak == pytest.approx(1.0, abs=0.02)
        assert report.location is not None

    def test_the_contrast_is_the_material_ratio_not_a_guess(self, graded):
        """PLA against Ecoflex 00-30 is about four orders of magnitude, and the
        reported contrast has to be that rather than a normalised score."""
        part, mesh, result = graded
        report = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                  part.material)
        ratio = RIGID.E / SOFT.E
        assert report.worst_contrast > 100
        assert report.worst_contrast <= ratio * 1.01

    def test_a_uniform_part_has_no_interface(self, graded):
        """With one material there is nothing to report, and returning every
        element would be a confident answer to a question the part does not
        pose."""
        part = _uniform()
        mesh, result = _solved(part)
        report = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                  part.material)
        assert not report.found
        assert np.isnan(report.peak)
        assert np.isnan(report.share_of_part_peak)


class TestTheKnownWrongnessIsReported:
    def test_a_four_order_contrast_is_flagged_severe(self, graded):
        """At 100x the stiff side is effectively rigid, so essentially all the
        displacement a spanning element sees belongs to its soft half while the
        element reports one averaged strain. The smear is then not a
        correction, it is most of the answer."""
        part, mesh, result = graded
        report = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                  part.material)
        assert report.worst_contrast >= SEVERE_CONTRAST
        assert report.severe is True

    def test_one_mesh_never_certifies_the_magnitude(self, graded):
        """PROBLEMS.md C3: peak strain does not converge on Tier 1 and reverses
        under refinement. At an interface it is worse, because the element is
        also smearing a discontinuity. So a second resolution is required
        before the number may be quoted -- absent, this is False rather than
        unknown."""
        part, mesh, result = graded
        report = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                  part.material)
        assert report.magnitude_trustworthy is False

        # and supplying a second resolution that disagrees does not rescue it
        disagrees = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                     part.material,
                                     alternate_peak=report.peak * 1.4)
        assert disagrees.magnitude_trustworthy is False

        agrees = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                  part.material,
                                  alternate_peak=report.peak * 1.02)
        assert agrees.magnitude_trustworthy is True

    def test_a_narrower_blend_concentrates_the_same_contrast(self):
        """The interface has a width this project chose, not one the design
        has. `MaterialField` blends by weight, so squeezing the same modulus
        change into a narrower band puts it into fewer elements.

        This is asserted because it is the caveat most likely to be forgotten:
        the band is a modelling parameter appearing as a result, and a reader
        comparing two parts blended differently is comparing the blends.
        """
        wide = _graded(start=5.0, end=40.0)
        narrow = _graded(start=17.0, end=19.0)

        wide_mesh, wide_result = _solved(wide)
        narrow_mesh, narrow_result = _solved(narrow)

        wide_report = interface_strain(wide_mesh.vertices, wide_mesh.tets,
                                       wide_result.positions, wide.material)
        narrow_report = interface_strain(narrow_mesh.vertices, narrow_mesh.tets,
                                         narrow_result.positions, narrow.material)

        assert wide_report.found and narrow_report.found
        assert len(wide_report.elements) > len(narrow_report.elements), (
            "a wider blend must span more elements; if it does not, the "
            "contrast test is not seeing the band at all")


class TestTheGuards:
    def test_no_material_field_is_refused(self, graded):
        part, mesh, result = graded
        with pytest.raises(ValueError, match="needs a material field"):
            interface_strain(mesh.vertices, mesh.tets, result.positions, None)

    def test_a_threshold_of_one_is_refused(self, graded):
        """A ratio is at least 1 by construction, so a threshold of 1.0 marks
        every element in a uniform part as spanning an interface."""
        part, mesh, result = graded
        with pytest.raises(ValueError, match="must exceed 1.0"):
            interface_strain(mesh.vertices, mesh.tets, result.positions,
                             part.material, contrast_threshold=1.0)

    def test_the_default_threshold_sits_between_grading_and_materials(self):
        """Well past the spread inside one material's own grading, well below
        the ~10^4 of PLA against Ecoflex."""
        assert 1.0 < DEFAULT_CONTRAST < 10.0
        assert SEVERE_CONTRAST > DEFAULT_CONTRAST
