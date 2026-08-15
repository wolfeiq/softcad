"""Tags a compiled `Field` with the id of the `FeatureNode` that produced
it. Kept separate from `Field` itself so the tagging policy (currently: the
leaf field returned by a node's `compile()`) can change without touching
every op in `fields/`. Needed later for face-picking and boundary-condition
region selection — built in from M0 because retrofitting it later is much
harder than building it in from the start."""

from ..fields.core import Field


def tag(field: Field, node_id: str) -> Field:
    return field.with_provenance(node_id)
