"""`indices` is the one selector kind the UI can display and must not create.

`boundary.py` opens by saying a selector is "a *predicate over space*, not a
list of vertex or face indices... index-based selections would dangle the
moment a slider moves". `indices` is the deliberate exception — an escape
hatch for a selection geometry cannot express — and it is only meaningful
against the mesh it was built from.

The panel offered it in the kind list anyway. Choosing it seeded
`{"indices": []}` with no `n_nodes`, and the solve then died on
`KeyError: 'n_nodes'` — not even the guard written to catch exactly that. This
pins both halves: the panel no longer creates one, and the kernel now says why
rather than raising a bare KeyError.
"""

import numpy as np
import pytest

from softcad.sim.boundary import SELECTOR_KINDS, Selector


def _points(n, seed=0):
    return np.random.RandomState(seed).rand(n, 3).astype(np.float32)


class TestThePredicateClaimHolds:
    """The founding claim of the module, measured rather than assumed — it is
    what makes `indices` the exception rather than the rule."""

    @pytest.mark.parametrize("kind,params", [
        ("half_space", {"axis": "z", "value": 0.5, "side": "below"}),
        ("box", {"lo": [0.0, 0.0, 0.0], "hi": [0.5, 0.5, 0.5]}),
        ("sphere", {"center": [0.5, 0.5, 0.5], "radius": 0.3, "outside": False}),
        ("all", {}),
    ])
    def test_a_predicate_re_evaluates_against_a_new_mesh(self, kind, params):
        """No error, and it selects a comparable *fraction* — the region is
        the same, only the sampling changed."""
        selector = Selector(kind, params)
        coarse = selector.mask(_points(200, seed=0)).mean()
        fine = selector.mask(_points(500, seed=1)).mean()
        assert abs(coarse - fine) < 0.1, (kind, coarse, fine)

    def test_indices_cannot(self):
        """The same operation on the same region raises, because the numbers
        name vertices of a mesh that no longer exists."""
        selector = Selector("indices", {"indices": [0, 5, 9], "n_nodes": 200})
        assert selector.mask(_points(200)).sum() == 3
        with pytest.raises(ValueError, match="do not transfer between meshes"):
            selector.mask(_points(500))


class TestTheMalformedSelectorThePanelUsedToSeed:
    def test_it_raises_a_reason_rather_than_a_key_error(self):
        with pytest.raises(ValueError, match="must carry `n_nodes`"):
            Selector("indices", {"indices": []}).mask(_points(50))

    def test_the_message_names_the_alternatives(self):
        """A user who reaches this needs to know what to use instead."""
        with pytest.raises(ValueError) as caught:
            Selector("indices", {"indices": [1, 2]}).mask(_points(50))
        message = str(caught.value)
        for alternative in ("half_space", "box", "sphere", "provenance"):
            assert alternative in message

    def test_a_well_formed_one_still_works(self):
        """The escape hatch is narrowed, not closed — Python callers with a
        mesh in hand are the reason it exists."""
        selector = Selector("indices", {"indices": [0, 3, 7], "n_nodes": 50})
        mask = selector.mask(_points(50))
        assert mask.sum() == 3
        assert list(np.flatnonzero(mask)) == [0, 3, 7]

    def test_an_empty_but_well_formed_selection_is_allowed(self):
        """Selecting nothing is a legitimate thing to say; selecting nothing
        *because the selector is malformed* is not, and they are different
        failures."""
        mask = Selector("indices", {"indices": [], "n_nodes": 50}).mask(_points(50))
        assert mask.sum() == 0


class TestThePanel:
    def _selector_source(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "ParamPanel.tsx").read_text(encoding="utf-8")

    def _offered_kinds(self):
        """Just the selector-kind array.

        Scoped, because `{ key: ... }` is also how every numeric slider spec
        in this file is written — an unscoped regex collects `finger_length`
        and `wall` and compares them against the kernel's selector kinds.
        """
        import re

        source = self._selector_source()
        start = source.index("const kinds = [")
        block = source[start:source.index("]", start)]
        return set(re.findall(r"\{ key: '(\w+)'", block))

    def test_it_no_longer_offers_indices_as_a_kind(self):
        kinds = self._offered_kinds()
        assert kinds, "the parse found no kinds — the test is broken, not the code"
        assert "indices" not in kinds

    def test_it_no_longer_seeds_an_indices_selector(self):
        """The seed was the actual defect: an empty list with no `n_nodes`."""
        assert "indices: { indices: [] }" not in self._selector_source()

    def test_it_still_renders_one_that_arrives_from_the_api(self):
        """A document may hold an `indices` selector built in Python. A panel
        that showed nothing for it would hide a boundary condition that is
        really there."""
        assert "kind === 'indices'" in self._selector_source()

    def test_every_other_kind_is_still_offered(self):
        assert self._offered_kinds() == set(SELECTOR_KINDS) - {"indices"}
