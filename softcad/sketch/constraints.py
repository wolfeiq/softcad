"""2D geometric constraint solver — stub.

M1 lifts sketching off literal coordinates (`Sketch.rectangle`/`circle`/
`polygon` in `profile.py`) onto a real constraint solver (e.g.
`python-solvespace`) — 2D constraint solving is a solved, bounded problem,
not something to reinvent on an implicit substrate. Nothing here yet.
"""


class ConstraintSolver:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("constraint solving lands in M1")
