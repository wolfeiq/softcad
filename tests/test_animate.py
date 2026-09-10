"""Animated deformation: the quasi-static load ramp and the dynamic mode."""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import preset
from softcad.sim import AppliedLoad, FixedSupport, Gravity, Selector
from softcad.sim.animate import dynamic, ramp
from softcad.sim.tetmesh import tetrahedralize


def _tentacle():
    """Slender and soft — the regime these parts actually work in, and the one
    where motion is visible at all."""
    return sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(preset("ecoflex_00_30"))
    )


def _bcs(force=(1.0, 0.0, 0.0)):
    return [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 72.0, "side": "above"}), force=force),
    ]


def _tip_shift(animation):
    """Mean tip movement per frame, measured on the *display* surface.

    Frames are given on the presentation mesh rather than the solver mesh —
    the two have different vertex counts, so indexing frames with a mask built
    from `animation.mesh` would be silently misaligned.
    """
    rest = animation.display_vertices
    tip = rest[:, 2] > 72
    origin = rest[tip].mean(axis=0)
    return [float(np.linalg.norm(f[tip].mean(axis=0) - origin)) for f in animation.frames]


# The solver runs in float32, so an unloaded frame round-trips to within
# ~1e-4 mm of rest rather than exactly onto it. That is precision noise on an
# 80mm part; a frame that had actually moved would be orders of magnitude
# above it.
AT_REST = 1e-3


# --- quasi-static ramp --------------------------------------------------


@pytest.mark.solve  # measured 89s
def test_ramp_walks_the_deformation_up_monotonically():
    """Each frame is a true equilibrium at a load fraction, so the sequence is
    the real deformation path rather than a solver's convergence history."""
    animation = ramp(_tentacle(), _bcs(), resolution=6, frames=5, max_steps=25, display_resolution=28)

    assert animation.n_frames == 6
    assert animation.mode == "ramp"
    shifts = _tip_shift(animation)
    assert shifts[0] < AT_REST                         # unloaded
    assert shifts == sorted(shifts)                    # monotone under increasing load
    assert shifts[-1] > 5.0                            # and it actually moved


def test_ramp_scales_loads_but_never_the_supports():
    """Scaling a support would un-anchor the part partway through, so the
    'deformation' would include it drifting away as a rigid body."""
    from softcad.sim.animate import _scaled

    bcs = _bcs(force=(2.0, 0.0, -1.0)) + [Gravity(magnitude=9.81, direction=(0, 0, -1))]
    halved = _scaled(bcs, 0.5)

    support = next(b for b in halved if isinstance(b, FixedSupport))
    load = next(b for b in halved if isinstance(b, AppliedLoad))
    gravity = next(b for b in halved if isinstance(b, Gravity))

    assert support.selector.params == bcs[0].selector.params  # untouched
    assert load.force == (1.0, 0.0, -0.5)
    assert gravity.magnitude == pytest.approx(9.81 / 2)


def test_ramp_needs_an_anchor():
    load_only = [AppliedLoad(Selector("all", {}), force=(1, 0, 0))]
    with pytest.raises(ValueError, match="FixedSupport"):
        ramp(_tentacle(), load_only, resolution=5, frames=2, display_resolution=28)


# --- dynamic ------------------------------------------------------------


@pytest.mark.solve  # measured 48s
def test_dynamic_overshoots_and_settles():
    """The distinguishing property, and the reason the mode exists: a soft
    part does not creep monotonically to its equilibrium, it swings past and
    comes back. The quasi-static path damps exactly that away."""
    animation = dynamic(_tentacle(), _bcs(), resolution=6, frames=40, steps_per_frame=2, display_resolution=28)

    assert animation.mode == "dynamic"
    shifts = _tip_shift(animation)
    assert shifts[0] < AT_REST
    assert max(shifts) > shifts[-1] * 1.01   # overshoots its settling point
    assert shifts != sorted(shifts)          # so it is not monotone


def test_dynamic_frames_carry_a_time_label():
    animation = dynamic(_tentacle(), _bcs(), resolution=5, frames=4, steps_per_frame=1, display_resolution=28)
    assert animation.labels[0].startswith("t = 0")
    assert all("ms" in label for label in animation.labels)
    assert len(animation.labels) == animation.n_frames


# --- shared -------------------------------------------------------------


def test_animation_carries_a_surface_and_matching_displacements():
    """Frames, displacements and faces all index the display surface, not the
    solver mesh. Mixing the two is silent — the arrays are simply different
    lengths — so it is worth pinning."""
    animation = dynamic(_tentacle(), _bcs(), resolution=5, frames=3, steps_per_frame=1, display_resolution=28)
    n_verts = len(animation.display_vertices)

    assert animation.faces.shape[1] == 3
    assert animation.faces.max() < n_verts
    for frame, magnitudes in zip(animation.frames, animation.displacement):
        assert frame.shape == (n_verts, 3)
        assert magnitudes.shape == (n_verts,)
        assert np.isfinite(frame).all()


def test_display_surface_is_smoother_than_the_solver_mesh():
    """The animation is drawn on a presentation mesh, because the solver mesh
    is stair-stepped and on a part with thin features perforates walls it
    cannot resolve — a chambered gripper rendered from it reads as a broken
    model rather than a deforming one."""
    animation = dynamic(_tentacle(), _bcs(), resolution=5, frames=2, steps_per_frame=1, display_resolution=28)
    assert len(animation.display_vertices) > len(animation.mesh.vertices)
    # and the peak is still reported from the solved nodes, not the
    # interpolated surface
    assert animation.peak_displacement > 0


@pytest.mark.solve  # measured 44s
def test_peak_is_taken_across_the_whole_animation():
    """Colour has to be normalized against the animation's peak, not each
    frame's own maximum — per-frame normalization repaints the scale every
    step, which makes a growing deflection look static."""
    animation = ramp(_tentacle(), _bcs(), resolution=5, frames=3, max_steps=20, display_resolution=28)
    per_frame_maxima = [float(d.max()) for d in animation.displacement]

    # The peak comes from the *solved* nodes, while per-frame displacements are
    # interpolated onto the display surface — an average of node values, so
    # never larger. Reporting the interpolated maximum instead would understate
    # the real deflection, which is the number a user reads off the transport.
    assert animation.peak_displacement >= max(per_frame_maxima)
    assert max(per_frame_maxima) > 0.5 * animation.peak_displacement
    assert min(per_frame_maxima) < animation.peak_displacement


def test_animation_reuses_a_supplied_mesh():
    """Tetrahedralizing once and animating repeatedly is the common case, so
    the mesh has to be injectable rather than rebuilt each call."""
    mesh = tetrahedralize(_tentacle(), resolution=5)
    animation = dynamic(_tentacle(), _bcs(), frames=2, steps_per_frame=1, mesh=mesh, display_resolution=28)
    assert animation.mesh is mesh


# --- what `dynamic` may not be read for -------------------------------------


def test_dynamic_carries_the_caveat_about_its_own_clock():
    """PROBLEMS.md A4: `dynamic` is "a time control that does not measure time".

    The millisecond figure on each frame is honest arithmetic — steps times
    `dt` — so it is the integrator's time and not invented. What it is not is
    a claim about how long THIS material takes to settle, because nothing here
    models rate: no viscoelastic term, no Prony series, no Mullins effect. The
    settling comes from `damping`, a constant chosen to make motion look right.

    The caveat rides on the animation rather than living only in the module
    docstring, because the docstring is not rendered anywhere the user is
    reading a per-frame time in milliseconds.
    """
    animation = dynamic(_tentacle(), _bcs(), resolution=5, frames=3, steps_per_frame=1,
                        display_resolution=28)
    assert animation.notes, "dynamic sent no caveat with a clock the user will read"
    note = " ".join(animation.notes)
    assert "material" in note and "damping" in note


def test_the_caveat_quotes_the_damping_actually_used():
    """A caveat naming a constant the run did not use is worse than none.

    `damping` is a parameter, so the sentence is formatted from the value the
    solver was handed rather than from the default written into the string.
    Hard-coding it would read correct on every default call and be wrong on
    exactly the calls where someone had gone looking.
    """
    animation = dynamic(_tentacle(), _bcs(), resolution=5, frames=2, steps_per_frame=1,
                        damping=0.017, display_resolution=28)
    assert "0.017" in " ".join(animation.notes)


def test_ramp_carries_no_such_caveat():
    """Every `ramp` frame is a true static solution, so there is nothing to
    warn about. A note attached to both modes would say that the trustworthy
    mode is as untrustworthy as the other one, and the difference between them
    is the only reason both exist."""
    animation = ramp(_tentacle(), _bcs(), resolution=5, frames=2, display_resolution=28)
    assert animation.notes == []
