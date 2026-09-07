"""Every region rule the kernel evaluates must be editable by hand.

`ParamPanel` used to fall back to a line telling the reader to use the API for
any selector that was not a half-space — the UI admitting it had no editor.
That is how `provenance` stayed unreachable from the app after the tags were
built in at M0, and Mary's audit called out the fallback by line number.

These keep the two sides in step the same way the node-type and obstacle-kind
checks do: a kind the kernel accepts and the panel cannot edit is reachable
only from Python.
"""

import re
from pathlib import Path

import pytest

from softcad.sim.boundary import SELECTOR_KINDS, Selector
from softcad.tree.nodes import BOUNDARY_CONDITION_TYPES

PANEL = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "ParamPanel.tsx"


def _selector_fields() -> str:
    if not PANEL.exists():
        pytest.skip("frontend not present")
    text = PANEL.read_text(encoding="utf-8")
    return text.split("function SelectorFields")[1].split("\nfunction ")[0]


def test_the_declared_kinds_are_the_kinds_mask_implements():
    """`SELECTOR_KINDS` is the source of truth, so it must not drift from
    the function it describes."""
    import inspect

    handled = set(re.findall(r'self\.kind == "(\w+)"', inspect.getsource(Selector.mask)))
    assert handled == set(SELECTOR_KINDS)


def test_every_selector_kind_has_an_editor():
    body = _selector_fields()
    offered = set(re.findall(r"\{ key: '(\w+)'", body))
    assert offered, "the parse found no kinds — the test is broken, not the code"

    missing = sorted(set(SELECTOR_KINDS) - offered)
    assert not missing, f"kernel evaluates selector kinds the panel cannot edit: {missing}"
    extra = sorted(offered - set(SELECTOR_KINDS))
    assert not extra, f"panel offers selector kinds the kernel rejects: {extra}"


def test_the_edit_via_the_api_fallback_is_gone():
    """It was the panel telling a user to go around it."""
    if not PANEL.exists():
        pytest.skip("frontend not present")
    assert "edit via the API" not in PANEL.read_text(encoding="utf-8")


def test_the_panels_leaf_rule_matches_the_kernels():
    """The feature picker must offer what `geometry_nodes` would accept.

    The kernel's rule is "no inputs that are nodes in this document"; the
    panel's is "no inputs, and not a boundary condition". Those agree because
    a boundary condition always has an input — it is chained onto the shape it
    applies to — so excluding BC types is the same set, and the panel needs
    the explicit list because it cannot call `isinstance`.
    """
    body = _selector_fields()
    excluded = body.split("bcTypes = new Set([")[1].split("])")[0]
    listed = set(re.findall(r"'(\w+)'", excluded))
    assert listed == set(BOUNDARY_CONDITION_TYPES), (
        f"panel excludes {sorted(listed)}, kernel's BC types are "
        f"{sorted(BOUNDARY_CONDITION_TYPES)}"
    )
    assert "inputs.length === 0" in body, "the panel does not require a leaf"


def test_the_indices_editor_carries_the_warning_the_kernel_already_raises():
    """`indices` names vertices of one mesh, and the mesh is rebuilt on every
    parameter change. The kernel warns; the editor has to say so too, because
    by the time the warning fires the user has already chosen."""
    body = _selector_fields()
    indices_block = body.split("kind === 'indices'")[1].split("if (kind ===")[0]
    assert "rebuilt" in indices_block
    assert "warn" in indices_block


def test_the_provenance_editor_explains_what_it_buys():
    body = _selector_fields()
    block = body.split("kind === 'provenance'")[1].split("if (kind ===")[0]
    assert "re-resolved" in block or "follows it" in block
    # and it refuses gracefully when there is no leaf to select
    assert "No leaf feature" in block
