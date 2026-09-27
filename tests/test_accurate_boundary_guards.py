"""Unsupported contact must be refused before meshing or assembling energy."""

import pytest

from softcad.sim import tier2
from softcad.sim.boundary import Contact, SelfContact
from softcad.sim.p2 import solve_static_p2


@pytest.mark.parametrize("bc", [Contact(obstacle=None), SelfContact()],
                         ids=["rigid_contact", "self_contact"])
@pytest.mark.parametrize("entry", [
    lambda bcs: tier2.solve_static(None, bcs),
    lambda bcs: solve_static_p2(None, bcs),
    lambda bcs: tier2.load_contributions(None, bcs),
    lambda bcs: tier2.load_gradient(None, bcs, None),
    lambda bcs: tier2.fraction_gradient(None, bcs, None),
    lambda bcs: tier2.modulus_gradient(None, bcs, None, None),
], ids=["p1", "p2", "load_contributions", "load_gradient", "fraction_gradient",
        "modulus_gradient"])
def test_direct_accurate_entry_points_reject_contact_before_reading_mesh(entry, bc):
    with pytest.raises(ValueError, match=type(bc).__name__) as exc:
        entry([bc])
    assert "preview" in str(exc.value)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("bc", [Contact(obstacle=None), SelfContact()])
def test_solve_accurate_refuses_contact_before_expensive_meshing(monkeypatch, order, bc):
    def unexpected_mesh(*args, **kwargs):
        pytest.fail("unsupported boundary conditions reached meshing")

    monkeypatch.setattr(tier2, "conforming_tetmesh", unexpected_mesh)
    with pytest.raises(ValueError, match=type(bc).__name__):
        tier2.solve_accurate(None, [bc], order=order)


def test_all_unsupported_conditions_are_named_together():
    with pytest.raises(ValueError, match="Contact, SelfContact"):
        tier2.validate_boundary_conditions([Contact(None), SelfContact(), Contact(None)])
