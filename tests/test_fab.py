"""M4 fabrication export: mold generation, undercut detection, and
multi-material / grayscale volume output."""

import jax.numpy as jnp
import numpy as np
import pytest

import softcad as sc
from softcad.fab import (
    DoseCalibration,
    detect_undercuts,
    grayscale_doses,
    material_labels,
    parting_plane,
    registration_pins,
    seat_reachability,
    sample_volume,
    two_part_mold,
    write_slice_stack,
)
from softcad.materials import field as mfield
from softcad.materials.model import preset
from softcad.mesh import repair
from softcad.mesh.marching_cubes import marching_cubes


def _at(field, point):
    return float(field(jnp.asarray(point, dtype=float)))


# --- mold halves --------------------------------------------------------


def test_mold_halves_are_solid_where_they_should_be():
    """The sign convention is the whole feature: inverting the parting-side
    test yields halves that are each the complement of themselves — a hollow
    block around a solid cavity."""
    part = sc.sphere(10.0)
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0)

    # mold material in each half's own wall
    assert _at(halves.core, (0, 0, -14)) < 0
    assert _at(halves.cavity, (0, 0, 14)) < 0

    # the part's volume is a void in both halves
    assert _at(halves.core, (0, 0, -5)) > 0
    assert _at(halves.cavity, (0, 0, 5)) > 0

    # neither half extends past the parting surface into the other
    assert _at(halves.core, (0, 0, 5)) > 0
    assert _at(halves.cavity, (0, 0, -5)) > 0

    # nor outside the block
    assert _at(halves.core, (0, 0, -40)) > 0


def _declared(field, kind="endcap", node_id=""):
    """A `RigidInclusion` as `Document.inclusions()` hands them over.

    Built here rather than taken from a seed because NO document in this repo
    declares an inclusion — the authoring path exists (Toolbar places the node,
    ParamPanel edits it) and nothing has used it. A fixture inferred from
    material contrast instead would be the guessing `sim/inclusion.py` exists
    to refuse.
    """
    from softcad.sim.inclusion import RigidInclusion

    return RigidInclusion(field=field, preset="pla", kind=kind, node_id=node_id)


def test_a_declared_insert_gets_a_seat_rather_than_being_cast_over():
    """Stage 3's third bullet. Without this the cavity is cut around the whole
    part and a rigid insert is molded as though silicone will be poured where
    it sits — the mold has no seat and the pour has no idea one is coming."""
    part = sc.sphere(10.0)
    insert = sc.box((8.0, 8.0, 8.0), center=(0.0, 0.0, -8.0))
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(insert)])

    assert len(halves.seats) == 1
    # the insert's volume is MOLD MATERIAL now, not void: the seat holds it
    assert _at(halves.core, (0, 0, -8)) < 0, (
        "the insert's volume should be solid mold, so the insert has something "
        "to sit in")
    # and the soft part around it is still void, where silicone goes
    assert _at(halves.core, (0, 0, -2)) > 0


def test_the_seat_is_cut_at_nominal_size_from_the_shrunk_cavity():
    """The ordering trap, and it looks normal when it is backwards.

    `shrink` grows the cavity so the CAST material can contract into size. A
    rigid insert does not cure-shrink, so it is subtracted at nominal size from
    the already-grown cavity. Growing the difference instead would shrink the
    seat while growing the void — wrong on both counts, and the mold still
    exports cleanly.
    """
    part = sc.sphere(10.0)
    insert = sc.box((8.0, 8.0, 8.0), center=(0.0, 0.0, -8.0))
    grown = two_part_mold(part, parting_plane("z", 0.0), wall=6.0, shrink=0.5,
                          inclusions=[_declared(insert)], seat_clearance=0.0)
    plain = two_part_mold(part, parting_plane("z", 0.0), wall=6.0, shrink=0.0,
                          inclusions=[_declared(insert)], seat_clearance=0.0)

    # the CAVITY grew with shrink...
    assert _at(grown.part, (0, 0, 10.2)) < _at(plain.part, (0, 0, 10.2))
    # ...while the seat did not: the insert's own face sits where it was drawn
    for probe in ((0, 0, -4.2), (3.9, 0, -8)):
        assert _at(grown.part, probe) > 0 and _at(plain.part, probe) > 0, (
            f"the seat at {probe} should be outside the cast volume in both")


def test_an_enclosed_seat_is_reported_not_refused():
    """A fully interior insert leaves an island: the seat has no path to the
    block, so each half meshes as two disconnected bodies. That is not an
    invalid mold — it is an insert that must be dropped in DURING the pour,
    which is how an embedded PCB normally gets into a cast part.

    So it reports rather than refuses, following `export_mold`'s stated
    principle that the danger is the silent valid-looking STL and the remedy is
    the report travelling with the files.
    """
    part = sc.sphere(10.0)
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(sc.sphere(4.0), kind="pcb")])
    report = seat_reachability(halves)

    assert not report.all_reachable
    summary = report.summary()
    assert "pcb" in summary, (
        f"the report must name WHICH insert floats, not 'insert 0': {summary}")
    # the consequence and the exits, not a bare warning
    assert "place the insert" in summary or "pour" in summary
    assert "parting surface" in summary


def test_a_seat_that_breaks_the_surface_is_reachable():
    """The other pole. Without it, a reachability check that always said
    "enclosed" would pass the test above and be useless."""
    part = sc.sphere(10.0)
    insert = sc.box((8.0, 8.0, 8.0), center=(0.0, 0.0, -8.0))
    report = seat_reachability(
        two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                      inclusions=[_declared(insert)]))
    assert report.all_reachable
    assert "before the pour" in report.summary()


def test_mold_halves_mesh_watertight():
    part = sc.sphere(10.0)
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0)
    for half in (halves.core, halves.cavity):
        mesh = repair.clean(marching_cubes(half, resolution=(64, 64, 64)))
        assert mesh.is_watertight


def test_shrink_compensation_enlarges_the_cavity():
    """Silicone contracts on curing, so a nominal cavity yields an undersized
    part. The compensated cavity has to be strictly larger."""
    part = sc.sphere(10.0)
    plain = two_part_mold(part, parting_plane("z", 0.0), wall=6.0, shrink=0.0)
    grown = two_part_mold(part, parting_plane("z", 0.0), wall=6.0, shrink=0.5)

    # a point just outside the nominal part is void in the compensated mold
    # but still mold material in the plain one
    probe = (0, 0, -10.25)
    assert _at(plain.core, probe) < 0
    assert _at(grown.core, probe) > 0


def test_registration_pins_stand_proud_of_one_half_and_are_cut_from_the_other():
    part = sc.sphere(8.0)
    pins = registration_pins([(14.0, 0.0, 0.0)], radius=2.0, height=8.0)
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0, pins=pins, pin_clearance=0.2)

    # the pin body sits above the parting plane, so it is solid in the core
    # (added) and void in the cavity (subtracted with clearance)
    assert _at(halves.core, (14.0, 0.0, 2.0)) < 0
    assert _at(halves.cavity, (14.0, 0.0, 2.0)) > 0


def test_sprue_channel_is_cut_through_the_mold_wall():
    part = sc.sphere(8.0)
    # offset the channel off the parting plane so the probe sits
    # unambiguously inside one half rather than on the boundary between them
    sprue = sc.cylinder(1.5, 60.0, center=(0, 0, -3.0), axis="x")
    on_axis = (12.0, 0.0, -3.0)

    without = two_part_mold(part, parting_plane("z", 0.0), wall=6.0)
    with_sprue = two_part_mold(part, parting_plane("z", 0.0), wall=6.0, sprues=sprue)

    assert _at(without.core, on_axis) < 0     # solid wall before the channel
    assert _at(with_sprue.core, on_axis) > 0  # opened up by the channel

    # and the surrounding wall is untouched
    assert _at(with_sprue.core, (12.0, 4.0, -3.0)) < 0


# --- undercut detection -------------------------------------------------


def test_sphere_split_at_its_equator_has_no_undercuts():
    report = detect_undercuts(sc.sphere(10.0), parting_plane("z", 0.0), resolution=40)
    assert report.is_moldable
    assert report.fraction < 0.01
    assert "no significant undercuts" in report.summary()


def test_dumbbell_waist_is_reported_as_an_undercut():
    """The classic unmoldable shape: the inner faces of both lobes point back
    toward their own mold half."""
    dumbbell = sc.union(
        sc.union(sc.sphere(10, center=(0, 0, -12)), sc.sphere(10, center=(0, 0, 12))),
        sc.cylinder(3, 24),
    )
    report = detect_undercuts(dumbbell, parting_plane("z", 0.0), resolution=40)
    assert not report.is_moldable
    assert report.fraction > 0.1
    assert len(report.points) > 0
    assert report.worst_depth > 0
    assert "undercuts on" in report.summary()


def test_undercut_verdict_depends_on_the_parting_surface():
    """Moldability is a property of the part *and* the chosen split, which is
    why this is a warning the user acts on rather than an auto-fix. The same
    dumbbell is unmoldable split across its waist and fine split lengthwise."""
    dumbbell = sc.union(
        sc.union(sc.sphere(10, center=(0, 0, -12)), sc.sphere(10, center=(0, 0, 12))),
        sc.cylinder(3, 24),
    )
    across_waist = detect_undercuts(dumbbell, parting_plane("z", 0.0), resolution=40)
    lengthwise = detect_undercuts(dumbbell, parting_plane("x", 0.0), resolution=40)

    assert not across_waist.is_moldable
    assert lengthwise.is_moldable
    assert lengthwise.fraction < across_waist.fraction


# --- volume export ------------------------------------------------------


def _graded_bar():
    return sc.box((20, 10, 40), center=(0, 0, 20)).with_material(
        mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0.0, end=40.0)
    )


def test_sample_volume_respects_printer_voxel_pitch():
    """A real print needs the grid to match the machine, not a round number
    of cells, so spacing has to be settable directly."""
    grid = sample_volume(_graded_bar(), spacing_mm=2.0)
    assert np.allclose(grid.spacing, 2.0)
    assert grid.inside.any()
    assert grid.points().shape == (grid.inside.size, 3)


def test_material_labels_index_the_palette_and_mark_empty_voxels():
    part = _graded_bar()
    grid = sample_volume(part, resolution=20)
    labels = material_labels(part, grid, outside_label=255)
    assert labels.shape == grid.shape
    assert set(np.unique(labels)) <= {0, 1, 255}
    assert (labels == 255).any()   # some voxels are outside the part
    assert (labels != 255).any()   # and some are inside


def test_grayscale_dose_follows_the_calibration_curve_monotonically():
    part = _graded_bar()
    grid = sample_volume(part, resolution=20)
    calibration = DoseCalibration(moduli=[6.9e4, 1e6, 3.5e9], levels=[40, 140, 255])
    doses = grayscale_doses(part, grid, calibration)

    inside = grid.inside
    # stiff (PLA) end takes more dose than the compliant end
    nz = grid.shape[2]
    low = doses[:, :, 1][inside[:, :, 1]].mean()
    high = doses[:, :, nz - 2][inside[:, :, nz - 2]].mean()
    assert low > high


def test_dose_calibration_interpolates_in_log_modulus():
    calibration = DoseCalibration(moduli=[1e4, 1e8], levels=[0, 200])
    # the geometric midpoint (1e6) should land at the arithmetic midpoint of
    # the levels; a linear-in-E fit would put it near zero instead
    assert int(calibration.to_grayscale(np.array([1e6]))[0]) == pytest.approx(100, abs=1)
    assert int(calibration.to_grayscale(np.array([1e2]))[0]) == 0      # clamped
    assert int(calibration.to_grayscale(np.array([1e12]))[0]) == 200   # clamped


def test_dose_calibration_rejects_an_unusable_curve():
    with pytest.raises(ValueError, match="two matching"):
        DoseCalibration(moduli=[1e6], levels=[100])
    with pytest.raises(ValueError, match="two matching"):
        DoseCalibration(moduli=[1e4, 1e6], levels=[10])


def test_volume_export_needs_a_material():
    plain = sc.box((10, 10, 10))
    grid = sample_volume(plain, resolution=12)
    with pytest.raises(ValueError, match="no material"):
        material_labels(plain, grid)


def test_slice_stack_writes_one_image_per_layer(tmp_path):
    part = _graded_bar()
    grid = sample_volume(part, resolution=16)
    calibration = DoseCalibration(moduli=[6.9e4, 3.5e9], levels=[40, 255])
    doses = grayscale_doses(part, grid, calibration)

    paths = write_slice_stack(doses, tmp_path, prefix="layer")
    assert len(paths) == grid.shape[2]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)

    import imageio.v3 as iio

    first = iio.imread(paths[0])
    # rows are y, columns are x — the usual projector-bitmap convention
    assert first.shape == (grid.shape[1], grid.shape[0])
