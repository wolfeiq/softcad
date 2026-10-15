"""Read-only authored-material advisories, before any mesh or solve is run.

Palette membership does not prove where a constituent occurs, its blend weight,
the sampled soft-region maximum, or physical model applicability. This is an
early indication of a possible Tier 1 limitation, never a qualification pass.
"""

from __future__ import annotations

import math

from .sim.xpbd import TIER1_STIFFNESS_CEILING


def simulation_preflight(document, revision_id: str) -> dict:
    """Inspect the active root's metadata without sampling geometry/materials."""
    result = {
        "schema_version": 1, "revision_id": revision_id,
        "status": "unknown", "tier1_ceiling_pa": TIER1_STIFFNESS_CEILING,
        "high_stiffness_materials": [], "declared_insert_count": None,
        "basis": "Authored active-root material palette; no spatial sampling, meshing or solve. "
                 "Constituent candidates are not a sampled soft-region maximum or physical qualification.",
        "reason": None,
    }
    if document.is_empty:
        result["reason"] = "Add geometry and an authored material to inspect material applicability."
        return result
    try:
        field = document.compile()
        result["declared_insert_count"] = len(document.inclusions())
        if field.material is None or not field.material.palette:
            result["reason"] = "No authored material palette is available; review material and solver inputs."
            return result
        candidates = set()
        for material in field.material.palette:
            modulus = float(material.E)
            if isinstance(material.E, bool) or not math.isfinite(modulus) or modulus <= 0:
                result["reason"] = "The authored palette contains invalid modulus metadata; applicability is unknown."
                return result
            if not isinstance(material.name, str) or not material.name.strip():
                result["reason"] = "The authored palette contains unnamed material metadata; applicability is unknown."
                return result
            if modulus > TIER1_STIFFNESS_CEILING:
                candidates.add((material.name, modulus))
        result["high_stiffness_materials"] = [
            {"name": name, "youngs_modulus_pa": modulus}
            for name, modulus in sorted(candidates)
        ]
        result["status"] = "available"
    except Exception:  # Advisory failure must not prevent loading/recovering a design.
        result["reason"] = "The active design's material or insert metadata could not be inspected; applicability is unknown."
    return result
