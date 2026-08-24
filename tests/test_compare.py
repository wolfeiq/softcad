"""Material comparison — the question a game engine cannot answer.

Blender's soft body is a mass-spring network with dimensionless stiffness
sliders; Unreal's Chaos Flesh is tuned for real-time character deformation.
Neither takes Young's modulus as an input, so neither can rank two silicones
against each other. These tests pin the property that makes ranking
meaningful here: deflection scales as 1/E.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials.model import Material, preset
from softcad.sim import AppliedLoad, FixedSupport, Gravity, Selector
from softcad.sim.compare import compare_materials


def _beam():
    """No material — `compare_materials` applies each in turn, so exactly one
    thing varies between runs."""
    return sc.box((12, 20, 80), center=(0, 0, 40))


def _bcs(force=(0.5, 0, 0)):
    return [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 72.0, "side": "above"}), force=force),
    ]


@pytest.mark.solve  # measured 174s
def test_deflection_scales_inversely_with_youngs_modulus_at_small_strain():
    """Four times the modulus, a quarter of the deflection.

    This ran at 0.5N first and the ratio came out badly compressed, which
    looked like large-deflection saturation -- a beam cannot bend further
    than it is long, so the soft end must flatten out. That explanation was
    wrong. Dropping to 0.02N put the beam at 3% of its length, unambiguously
    linear, and the compression persisted.

    The real cause was that the tier was solving at the presets' true
    nu=0.499, where the volume term runs lambda/mu ~ 500 and the solve locks
    up: 0.19x the closed-form deflection, and an error that grows with the
    stiffness gap being measured. See `xpbd.DEFAULT_POISSON`.

    Saturation is real at 0.5N, but it was not what was happening here. A
    plausible physical story that fits the data is the most effective way to
    end an investigation one step early.
    """
    soft = Material(name="soft", E=1.0e5, nu=0.45, rho=1080.0)
    stiff = Material(name="stiff", E=4.0e5, nu=0.45, rho=1080.0)

    comparison = compare_materials(_beam(), _bcs(force=(0.02, 0, 0)), [soft, stiff],
                                   resolution=6, max_steps=60)
    by_name = {r.material.name: r for r in comparison.results}

    # small-deflection regime: well under a tenth of the 80mm length
    assert by_name["soft"].max_displacement < 8.0
    ratio = by_name["soft"].max_displacement / by_name["stiff"].max_displacement
    assert ratio == pytest.approx(4.0, rel=0.35)


@pytest.mark.solve  # measured 221s
def test_ordering_survives_the_large_deflection_regime():
    """Ratios compress under large deflection, but the *ranking* does not —
    which is the part a designer actually acts on."""
    comparison = compare_materials(
        _beam(), _bcs(force=(0.5, 0, 0)),
        ["ecoflex_00_30", "dragon_skin_10", "dragon_skin_30"],
        resolution=6, max_steps=60,
    )
    ordered = sorted(comparison.results, key=lambda r: r.youngs_modulus)
    deflections = [r.max_displacement for r in ordered]
    assert deflections == sorted(deflections, reverse=True)


@pytest.mark.solve  # measured 222s
def test_comparison_orders_the_preset_library_by_stiffness():
    comparison = compare_materials(
        _beam(), _bcs(), ["ecoflex_00_30", "dragon_skin_30", "smooth_sil_950"],
        resolution=6, max_steps=60,
    )
    assert comparison.softest().material.name == preset("ecoflex_00_30").name
    assert comparison.stiffest().material.name == preset("smooth_sil_950").name
    assert comparison.softest().max_displacement > comparison.stiffest().max_displacement


@pytest.mark.solve  # measured 94s
def test_every_material_is_solved_on_the_same_mesh():
    """A mesh rebuilt per material could differ slightly between runs, and
    then part of the measured difference would be the mesh rather than the
    material — which is exactly what the comparison exists to isolate."""
    from softcad.sim import compare as compare_module

    built = []
    original = compare_module.tetrahedralize

    def counting(*args, **kwargs):
        mesh = original(*args, **kwargs)
        built.append(mesh)
        return mesh

    compare_module.tetrahedralize = counting
    try:
        compare_materials(_beam(), _bcs(), ["ecoflex_00_30", "dragon_skin_30"], resolution=5, max_steps=20)
    finally:
        compare_module.tetrahedralize = original

    assert len(built) == 1


@pytest.mark.solve  # measured 147s
def test_gravity_comparison_runs_without_an_applied_load():
    """Self-weight is a load type in its own right — 'how far does it droop
    holding nothing' is a real design question for a soft arm."""
    comparison = compare_materials(
        _beam(),
        [
            FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
            Gravity(magnitude=9.81, direction=(1, 0, 0)),
        ],
        ["ecoflex_00_30", "dragon_skin_30"],
        resolution=6,
        max_steps=60,
    )
    assert len(comparison.results) == 2
    assert comparison.softest().max_displacement > comparison.stiffest().max_displacement


@pytest.mark.solve  # measured 94s
def test_table_reports_modulus_and_relative_deflection():
    comparison = compare_materials(
        _beam(), _bcs(), ["ecoflex_00_30", "dragon_skin_30"], resolution=5, max_steps=20
    )
    table = comparison.table()
    assert "Ecoflex 00-30" in table and "Dragon Skin 30" in table
    assert "kPa" in table          # modulus in engineering units, not a slider
    assert "x stiffer" in table    # ratios anchored on the softest material


def test_empty_material_list_is_rejected():
    with pytest.raises(ValueError, match="at least one material"):
        compare_materials(_beam(), _bcs(), [])


def test_preview_quality_is_refused_for_ranking():
    """A fast setting that silently returns a wrong *ranking* is worse than a
    slow one: measured, an 8.61x modulus gap reads as 5.37x at preview
    against 7.72x at accurate. Ranking is the entire output of this function,
    so the cheap option is not offered."""
    with pytest.raises(ValueError, match="accurate"):
        compare_materials(_beam(), _bcs(), ["ecoflex_00_30", "dragon_skin_30"],
                          resolution=5, max_steps=20, quality="preview")


def test_single_material_still_allows_preview():
    """With nothing to rank against, the consistency requirement does not
    apply and a quick answer is legitimate."""
    comparison = compare_materials(_beam(), _bcs(), ["ecoflex_00_30"],
                                   resolution=5, max_steps=20, quality="preview")
    assert len(comparison.results) == 1


@pytest.mark.solve  # measured 200s
def test_animated_comparison_shares_mesh_surface_and_scale():
    """The three things that must be shared, and why each one matters:
    the tet mesh (so discretisation is identical), the display surface (so
    the drawn geometry is identical), and the deflection scale (so a colour
    means the same millimetres in every part on screen)."""
    from softcad.sim.compare import compare_animated

    comparison = compare_animated(
        _beam(), _bcs(force=(0.02, 0, 0)), ["ecoflex_00_30", "dragon_skin_30"],
        resolution=5, frames=2, max_steps=15, display_resolution=20,
    )
    soft, stiff = comparison.animations

    # identical drawn geometry: same face count, same rest surface
    assert soft.faces.shape == stiff.faces.shape
    assert np.array_equal(soft.display_vertices, stiff.display_vertices)
    assert soft.labels == stiff.labels

    # one scale across both, taken from whichever moved furthest
    assert comparison.peak_displacement == pytest.approx(
        max(soft.peak_displacement, stiff.peak_displacement)
    )
    assert soft.peak_displacement > stiff.peak_displacement


def test_animated_comparison_refuses_preview_for_ranking():
    from softcad.sim.compare import compare_animated

    with pytest.raises(ValueError, match="accurate"):
        compare_animated(_beam(), _bcs(), ["ecoflex_00_30", "dragon_skin_30"],
                         resolution=5, frames=2, max_steps=10, quality="preview")


@pytest.mark.solve  # measured 133s
def test_animated_comparison_reports_progress_across_all_materials():
    """Progress spans the whole job, not each material's own ramp — three
    bars that each fill to 100% read as three finished jobs."""
    from softcad.sim.compare import compare_animated

    seen = []
    compare_animated(
        _beam(), _bcs(force=(0.02, 0, 0)), ["ecoflex_00_30", "dragon_skin_30"],
        resolution=5, frames=2, max_steps=10, display_resolution=20,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert seen[-1] == (4, 4)                     # 2 materials x 2 frames
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)   # monotonic
