"""Soft-robotics feature library — parametric templates composed from the
kernel's primitives and ops.

They are plain functions returning `Field`s rather than bespoke node types,
because each is a composition of existing operations. That way they inherit
material propagation, domain warps, meshing, solving and mold export with no
per-feature plumbing, and a user can drop to the underlying ops whenever a
template does not fit their design.
"""

from .actuators import (
    bellows,
    compliant_hinge,
    finger_actuator,
    gripper,
    pneumatic_cavity,
    pneumatic_channel,
)

__all__ = [
    "pneumatic_channel",
    "pneumatic_cavity",
    "bellows",
    "compliant_hinge",
    "finger_actuator",
    "gripper",
]
