"""`quality_ratio` is the tier's only real mesh-size control, and until now
nothing could reach it.

`DEFAULT_QUALITY_RATIO`'s comment calls it "the **only** knob that actually
controls element count once quality refinement is on", and the overshoot
warning in `conforming_tetmesh` tells a caller who got a 50x larger mesh than
they asked for to "raise `quality_ratio` to relax the refinement".

Neither was actionable. `solve_accurate` — the tier's public entry point, and
the only path the application uses — took `surface_resolution`,
`target_elements`, `quality` and `order`, and forwarded everything else to
`solve_static`. Passing `quality_ratio` raised
`TypeError: solve_static() got an unexpected keyword argument 'quality_ratio'`.
So every Tier 2 solve in the product ran at 1.8 and could not be moved off it,
and the warning advised a control that did not exist at that layer.

These pin the wiring, and the cross-check that keeps the advice honest.
"""

import inspect
import warnings

import pytest

import softcad as sc
from softcad.materials import Material
from softcad.materials import field as mfield
from softcad.sim import tier2
from softcad.sim.boundary import AppliedLoad, FixedSupport, Selector
from softcad.sim.tier2 import DEFAULT_QUALITY_RATIO, solve_accurate


def _block(size=12.0):
    return sc.box((size, size, size)).with_material(
        mfield.uniform(Material(name="t", E=3.0e5, nu=0.45, rho=1080.0))
    )


def _bcs(half=5.0):
    return [
        FixedSupport(Selector("half_space", {"axis": "z", "value": -half, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": half, "side": "above"}),
                    force=(0.0, 0.0, 2.0)),
    ]


class TestTheKnobIsReachable:
    def test_solve_accurate_accepts_it_at_all(self):
        """The defect: it used to fall through `**kwargs` into `solve_static`,
        which has no such parameter."""
        assert "quality_ratio" in inspect.signature(solve_accurate).parameters

    def test_its_default_is_the_module_constant(self):
        """Not a second, independently-drifting 1.8."""
        default = inspect.signature(solve_accurate).parameters["quality_ratio"].default
        assert default is DEFAULT_QUALITY_RATIO

    def test_it_reaches_the_mesher(self, monkeypatch):
        """Signature alone would pass with the argument accepted and dropped."""
        seen = {}
        real = tier2.conforming_tetmesh

        def spy(field, **kwargs):
            seen.update(kwargs)
            return real(field, **kwargs)

        monkeypatch.setattr(tier2, "conforming_tetmesh", spy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solve_accurate(_block(), _bcs(), surface_resolution=16,
                           target_elements=150, quality_ratio=4.5,
                           max_iterations=1)
        assert seen["quality_ratio"] == 4.5

    def test_it_defaults_to_the_constant_when_not_given(self, monkeypatch):
        seen = {}
        real = tier2.conforming_tetmesh

        def spy(field, **kwargs):
            seen.update(kwargs)
            return real(field, **kwargs)

        monkeypatch.setattr(tier2, "conforming_tetmesh", spy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solve_accurate(_block(), _bcs(), surface_resolution=16,
                           target_elements=150, max_iterations=1)
        assert seen["quality_ratio"] == DEFAULT_QUALITY_RATIO


class TestTheAdviceIsActionable:
    """The overshoot warning names a knob. A caller must be able to turn it
    from where they are, or the sentence is worse than saying nothing."""

    def test_the_warning_names_quality_ratio(self):
        source = inspect.getsource(tier2.conforming_tetmesh)
        assert "raise `quality_ratio` to relax the refinement" in source

    def test_every_knob_the_warning_names_exists_on_the_entry_point(self):
        """`surface_resolution` and `quality_ratio` are both advised; both must
        be parameters of the public entry point, not just of the mesher."""
        parameters = inspect.signature(solve_accurate).parameters
        for knob in ("surface_resolution", "quality_ratio"):
            assert knob in parameters, f"the overshoot warning advises {knob}"


@pytest.mark.slow
class TestItActuallyChangesTheMesh:
    def test_a_relaxed_ratio_gives_a_smaller_mesh_through_solve_accurate(self):
        """End to end: the wiring is only worth having if the number moves."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            strict, _ = solve_accurate(_block(), _bcs(), surface_resolution=20,
                                       target_elements=200, quality_ratio=1.4,
                                       max_iterations=1)
            relaxed, _ = solve_accurate(_block(), _bcs(), surface_resolution=20,
                                        target_elements=200, quality_ratio=5.0,
                                        max_iterations=1)
        assert len(relaxed.tets) < len(strict.tets)
