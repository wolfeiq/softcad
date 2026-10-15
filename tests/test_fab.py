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


def test_a_thin_skin_over_an_insert_is_not_a_way_out():
    """The insert is enclosed, by 0.4mm of silicone rather than by 4mm, and an
    enclosure is an enclosure.

    The first version of this check asked whether a point within `0.05 x span`
    of the insert's SURFACE was outside the part, which is not a tolerance but
    a skin thickness in disguise — for a sphere(4) insert the band was 0.69mm,
    so a 0.4mm skin fell inside it and the seat reported reachable. Wrong in
    the direction that matters: it tells someone at the bench to pre-seat an
    insert that is sealed inside the part.

    The skin is now measured rather than compared against a band, and comes
    back as the real number: minimum `insert - cast` over the insert's
    neighbourhood is 0.4017, against -0.4002 for the part's SDF on the insert
    surface. Positive is enclosed, at any insert size.
    """
    part = sc.sphere(10.0)
    skinned = sc.sphere(4.0, center=(0.0, 0.0, 5.6))
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(skinned, kind="pcb")])

    report = seat_reachability(halves, parting_plane("z", 0.0))
    assert not report.all_reachable, (
        "an insert under a 0.4mm skin is enclosed; only a hole in the skin "
        "would make it pre-seatable")


def test_an_insert_is_judged_per_half_not_across_the_parting_surface():
    """The seat is a lump of mold material in EACH half, separately.

    A 4x4x16 post through the bottom of sphere(10) crosses z=0, so it breaks
    the surface on the core's side and is buried on the cavity's. Measured by
    meshing both halves: core 1 body, cavity 2 — the cavity's seat is an
    island. Asked globally the post looks reachable, and the user is told to
    pre-seat an insert one half cannot hold.

    The second half of the assertion is what keeps this from being an
    always-false check: a stud that stays on one side leaves nothing in the
    other to float, and is genuinely pre-seatable (1 body in both halves).
    """
    part = sc.sphere(10.0)
    parting = parting_plane("z", 0.0)

    crossing = sc.box((4.0, 4.0, 16.0), center=(0.0, 0.0, -5.0))
    crossed = seat_reachability(
        two_part_mold(part, parting, wall=6.0,
                      inclusions=[_declared(crossing, kind="post")]), parting)
    assert not crossed.all_reachable, (
        "the cavity half meshes as two bodies; its share of this seat floats")

    one_sided = sc.box((4.0, 4.0, 6.0), center=(0.0, 0.0, -8.0))
    kept = seat_reachability(
        two_part_mold(part, parting, wall=6.0,
                      inclusions=[_declared(one_sided, kind="stud")]), parting)
    assert kept.all_reachable, (
        "a half that holds no part of the insert has no seat to lose")


def test_an_insert_whose_bounds_cannot_be_found_is_reported_not_raised():
    """`_part_bounds` has a geometry-dependent cliff, and a flat plate is on
    the wrong side of it.

    `_auto_bounds` grows a cubical probe grid, and a high-aspect-ratio slab
    slips between its samples: `box((40, 40, 1.0))` raises "could not
    auto-detect bounds" while `box((30, 30, 0.8))` does not. Unguarded that
    escaped `export_mold` as a 500 on a document that exported fine without the
    insert — and a flat plate is the embedded-PCB case the feature exists for.

    Reported enclosed, which is the conservative answer: place the insert
    during the pour. `bounds` is there for a caller who needs the real one.
    """
    from softcad.fab.mold import _part_bounds

    plate = sc.box((40.0, 40.0, 1.0))
    with pytest.raises(ValueError):
        _part_bounds(plate)  # the cliff this test exists for; if it is ever
        # fixed, this test should be deleted rather than loosened

    part = sc.box((60.0, 60.0, 20.0))
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(plate, kind="pcb")])
    report = seat_reachability(halves, parting_plane("z", 0.0))
    assert not report.all_reachable
    assert "pcb" in report.summary()


def test_seats_without_the_unseated_solid_refuse_to_answer():
    """`halves.part` already has the seats cut out of it, so measuring against
    it reports every seat reachable — the all-clear, silently, which is the
    failure `unseated` was added to prevent. Louder than a wrong answer."""
    from softcad.fab.mold import MoldHalves

    part = sc.sphere(10.0)
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(sc.sphere(4.0), kind="pcb")])
    stripped = MoldHalves(core=halves.core, cavity=halves.cavity,
                          part=halves.part, block=halves.block,
                          seats=halves.seats, unseated=None)

    with pytest.raises(ValueError, match="unseated"):
        seat_reachability(stripped, parting_plane("z", 0.0))


def test_a_min_union_part_does_not_report_a_buried_insert_as_reachable():
    """The rule may not subtract two of these fields, because they are not SDFs.

    `fields/ops.py` builds a union from a hard `min`, and inside a union of
    OVERLAPPING solids a min field understates depth. Two spheres offset along
    z make a peanut whose waist ring sits at r = sqrt(100 - 25) = 8.66, so a
    sphere(4) at the origin is buried under 2.19mm of cast everywhere —
    measured over 300k points on the insert's surface, max part-field -2.1898.

    The shipped rule differenced the two fields and answered REACHABLE, because
    at the origin the min-field reads -5.0 against the insert's -6.0 and the
    difference goes negative. It told the user to pre-seat an insert sealed in
    solid silicone: the unsafe direction, on the fix for a defect that was also
    the unsafe direction.
    """
    from softcad.fields.ops import union

    part = union(sc.sphere(10.0, center=(0.0, 0.0, -5.0)),
                 sc.sphere(10.0, center=(0.0, 0.0, 5.0)))
    buried = sc.sphere(6.0)
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(buried, kind="pcb")])

    report = seat_reachability(halves, parting_plane("z", 0.0))
    assert not report.all_reachable, (
        "the insert is enclosed by at least 2.19mm of cast everywhere; only a "
        "rule reading distances off a min-field calls this reachable")


def test_an_insert_the_part_unions_in_is_still_reachable_when_it_protrudes():
    """The opposite trap, and the reason a containment test cannot be used.

    `Document.compile()` unions a declared inclusion INTO the body, so on every
    document the product builds, insert material is inside the part by
    construction. A rule asking "is any insert material outside the cast solid"
    therefore answers ENCLOSED for a plainly protruding insert — it is empty by
    construction, not by geometry.

    This fixture is the one the fab tests did not have: the part CONTAINS the
    insert, as the route's does. Without it the two poles below can both pass
    against a rule that is constant-false on every real document.
    """
    from softcad.fields.ops import union

    proud = sc.box((8.0, 8.0, 8.0), center=(0.0, 0.0, -8.0))
    seated = two_part_mold(union(sc.sphere(10.0), proud), parting_plane("z", 0.0),
                           wall=6.0, inclusions=[_declared(proud, kind="endcap")])
    assert seat_reachability(seated, parting_plane("z", 0.0)).all_reachable, (
        "the box reaches well outside the sphere; it is the part unioning it "
        "in that hides this, not the geometry")

    buried = sc.sphere(4.0)
    sunk = two_part_mold(union(sc.sphere(10.0), buried), parting_plane("z", 0.0),
                         wall=6.0, inclusions=[_declared(buried, kind="pcb")])
    assert not seat_reachability(sunk, parting_plane("z", 0.0)).all_reachable, (
        "a union-compiled part must not make everything read reachable either")


def test_one_lobe_breaking_the_surface_does_not_vouch_for_a_buried_one():
    """An insert is not always one lump, and a minimum cannot tell lumps apart.

    Two spheres joined as one declared inclusion: the lower reaches out through
    the bottom of the part, the upper is buried. Asked as a whole the insert
    reaches the surface, so any rule that reduces over the whole field answers
    reachable — and the buried lobe's seat is an island the user is never told
    about. Labelled into connected components, the buried lobe gets its own
    verdict and the answer is enclosed.
    """
    from softcad.fields.ops import union

    part = sc.sphere(10.0)
    lobes = union(sc.sphere(3.0, center=(0.0, 0.0, -8.0)),
                  sc.sphere(2.0, center=(0.0, 0.0, -2.0)))
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(lobes, kind="pins")])

    report = seat_reachability(halves, parting_plane("z", 0.0))
    assert not report.all_reachable, (
        "the upper lobe's seat floats; the lower lobe reaching the surface "
        "says nothing about it")


def test_an_insert_the_grid_never_samples_reports_enclosed_not_all_clear():
    """`all()` over an empty list is True, and that was the bug.

    `bounds` is one sampling region for the whole call, so passing it for one
    insert applies it to every insert in the loop. Here it brackets the endcap
    and misses the buried PCB entirely, so the PCB collects no verdicts at all.
    The previous version started from `reachable = True` and only ever cleared
    it, so a seat nothing had judged came back ALL-CLEAR — the inverse of what
    the docstring promised, on the branch the route actually uses, since
    `export_mold` always passes `parting`.
    """
    part = sc.sphere(10.0)
    endcap = sc.box((8.0, 8.0, 8.0), center=(0.0, 0.0, -8.0))
    pcb = sc.sphere(3.0, center=(0.0, 0.0, 4.0))
    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(endcap, kind="endcap"),
                                       _declared(pcb, kind="pcb")])

    report = seat_reachability(halves, parting_plane("z", 0.0),
                               bounds=((-4.0, -4.0, -12.0), (4.0, 4.0, -4.0)))
    verdicts = dict((label.split()[0], reachable) for label, reachable in report.seats)
    assert verdicts["endcap"] is True, "the endcap is inside the bounds and does protrude"
    assert verdicts["pcb"] is False, (
        "nothing sampled the pcb, so nothing may vouch for it")


def test_a_lump_joined_through_the_other_half_does_not_vouch_for_its_own_island():
    """Split by the parting surface BEFORE labelling, because the plane is a cut.

    A staple: a bridge lying above the parting plane, joining two legs that
    reach below it — one protruding out of the part, one buried. In 3D that is
    a single connected insert, so labelling before the split hands the core
    half both legs as one component, and the protruding leg vouches for the
    buried one. Measured by this module's own criterion, 140^3 sampling of the
    core solid: 2 bodies. The buried leg's seat is an island and the shipped
    answer was `reachable`, which tells the user to pre-seat it.

    The two-lobe test above cannot catch this. Its lobes are disjoint in 3D, so
    labelling before or after the split gives the same components; this needs a
    lump whose only connection passes through the half that is not being
    judged.
    """
    from softcad.fields.ops import union

    part = sc.box((30.0, 30.0, 20.0))
    bridge = sc.box((16.0, 40.0, 4.0), center=(0.0, 0.0, 6.0))
    protruding = sc.box((4.0, 4.0, 20.0), center=(-6.0, 0.0, -2.0))
    buried = sc.box((4.0, 4.0, 12.0), center=(6.0, 0.0, 2.0))
    staple = union(union(bridge, protruding), buried)

    halves = two_part_mold(part, parting_plane("z", 0.0), wall=6.0,
                           inclusions=[_declared(staple, kind="staple")])
    report = seat_reachability(halves, parting_plane("z", 0.0))

    assert not report.all_reachable, (
        "the buried leg's seat is an island in the core half; the other leg "
        "reaching the surface says nothing about it")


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
    assert "below the legacy 1% threshold" in report.summary()
    assert "physical release and complete coverage remain unknown" in report.summary()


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
    assert "at or above the legacy 1% threshold" in report.summary()
    assert "not a surface-area fraction or measured obstruction depth" in report.summary()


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
