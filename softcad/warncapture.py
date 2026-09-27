"""Per-thread warning capture that does not steal other threads' warnings.

**`warnings.catch_warnings` IS PROCESS-GLOBAL, AND THAT IS THE WHOLE PROBLEM.**
It swaps `warnings.showwarning` for the whole interpreter, so a window opened on
one thread collects warnings raised on every other thread for as long as it is
open. Measured on this project's interpreter (CPython 3.13.4): with two windows
open at once, one collector received BOTH threads' warnings and the other
received NONE.

That was not hypothetical here. `_capturing_solver_notes` held such a window
open for the length of a solve — the material-comparison test that exercises
it is marked at 250 seconds wall clock, most of which is that window — while `Document._compile` opened its own on the event loop for every
`set_param` the user sent, reached through `_node_notes` -> `node_notes()`
-> `compile()`. ONE PERSON ADJUSTING A PARAMETER DURING THEIR
OWN SOLVE was enough to route that solve's mesh warning, carrying its measured
grading numbers, into a node's notes — or to lose it. And nothing forced the two
sessions to be one person: the one-job-at-a-time guard is a per-connection
local, and nothing serialises one session's solve against another's.
(`_LOCK` below guards this module's own install and is not that.)

**WHAT THIS DOES INSTEAD.** One `showwarning` handler for the process, routing
each warning to a stack of collectors registered for the thread that raised it,
and forwarding every warning onward to whatever handler was in place before. No
thread can see another's warnings, because routing is by `get_ident()` and a
registry entry is pushed and popped on the same thread inside one call.

**A STACK PER THREAD, NOT A SLOT**, because the captures nest: a sweep runs
`doc.compile()` inside the worker thread that is already inside a solve capture.
EVERY collector on the stack receives the warning, innermost and outermost
alike. That is not what this module shipped with — it routed to the innermost
only, and a node's compile warning then never reached the solve's notes, which
on the sweep path meant it reached nobody at all. Both lists are real and
answer different questions: the node's notes say what is wrong with that node,
the analysis's notes say what happened during this run.

**THE INSTALL IS RE-ASSERTED ON EVERY ENTRY, AND THAT IS NOT BELT-AND-BRACES.**
Any `catch_warnings` window anywhere in the process — including one this module
does not own — resets `showwarning` and routes through its own log, bypassing
this dispatcher entirely for its duration. **pytest opens exactly such a window
around every test item.** Installing once at import therefore produces a
dispatcher that works in production and returns empty notes under the entire
test suite. Measured both ways; re-asserting at entry is what makes the two
agree.

**FORWARDING IS NOT OPTIONAL.** `Document._compile` states the rule this module
inherits — *"capturing must not be the same as swallowing"* — though it no
longer implements it itself: the dispatcher forwards every routed warning to
the previously-installed handler, so the log keeps everything and the two
places that promise a reader "the full set is in the server log" are telling
the truth. Forwarding is what reaches the LOG; the stack walk above is what
reaches the enclosing NOTES. They are different destinations, and conflating
them is what produced the regression this module was amended for.
"""

from __future__ import annotations

import threading
import warnings
from contextlib import contextmanager
from typing import Dict, List

__all__ = ["capturing", "install"]

#: Collector stacks, keyed by the ident of the thread that registered them.
#: Read and written only from the owning thread apart from `_dispatch`, which
#: reads the entry for the thread it is already running on.
_REGISTRY: Dict[int, List[List[warnings.WarningMessage]]] = {}

#: The handler in place when this module first installed itself. Everything
#: routed is forwarded here, so capturing never means swallowing.
_PREVIOUS = None

#: Guards `_PREVIOUS` only. The registry needs no lock: every mutation happens
#: on the thread that owns the entry.
_LOCK = threading.Lock()


def _dispatch(message, category, filename, lineno, file=None, line=None):
    """Give one warning to EVERY collector open on the thread that raised it.

    NOT ONLY THE INNERMOST, AND THAT COST A USER-VISIBLE NOTE. This routed to
    `stack[-1]` when the module shipped, on the reasoning that nesting should
    contain -- "the same containment `catch_warnings` nesting would have
    given". A sweep compiles the document inside the solve capture, so a node
    warning went to the compile's collector and the SOLVE's collector never saw
    it. On the sweep path that is total: `harness` clones the document per
    sample, so the compile's notes are thrown away with the clone and the
    warning reached nobody. Measured, `actuators.gripper()`'s "fingers will not
    close, by a factor of 7.4" went from the browser to stderr alone.

    THE CONTAINMENT ARGUMENT WAS ALSO FALSE ON ITS OWN TERMS. A foreign
    `catch_warnings(record=True)` wrapped around a capture DOES see the
    warning, because forwarding reaches it through `_PREVIOUS`; only another
    `capturing()` did not. So containment was never a property of the design,
    it was an artefact of which kind of window happened to be outside --
    and `tests/test_tree.py` has asserted outward propagation, green, all along.

    EVERY collector, not "the innermost and the next one down": with three
    levels the next-down variant leaves the OUTERMOST list empty, and the
    outermost is `_capturing_solver_notes`, the one wired to the browser.

    No list receives a warning twice -- each collector appears once in the
    stack -- and `_PREVIOUS` is still called exactly once, so the log is not
    doubled either.
    """
    stack = _REGISTRY.get(threading.get_ident())
    if stack:
        record = warnings.WarningMessage(
            message, category, filename, lineno, file, line)
        for collector in stack:
            collector.append(record)
    # FORWARDED WHETHER OR NOT ANYONE CLAIMED IT. An unclaimed warning is an
    # ordinary one and must behave ordinarily; a claimed one still belongs in
    # the log, because the note the user sees is a summary and the log is
    # where the full text was promised to be.
    if _PREVIOUS is not None:
        try:
            _PREVIOUS(message, category, filename, lineno, file, line)
        except Exception:
            # A downstream handler that raises must not take the solve with
            # it. The note is already collected; the log entry is the loss.
            pass


def install() -> None:
    """Make `_dispatch` the process handler, idempotently.

    RE-ASSERTED RATHER THAN INSTALLED ONCE, because any `catch_warnings`
    window in the process displaces it — pytest opens one around every test.
    `_PREVIOUS` is captured only the first time, so re-entering never chains
    the dispatcher onto itself.
    """
    global _PREVIOUS
    with _LOCK:
        if _PREVIOUS is None:
            current = warnings.showwarning
            _PREVIOUS = None if current is _dispatch else current
    warnings.showwarning = _dispatch


@contextmanager
def capturing():
    """Collect warnings raised BY THIS THREAD, yielding the list.

    The list is filled as warnings arrive rather than at exit, so a caller
    that wants a partial record after an exception can still read it.
    """
    collected: List[warnings.WarningMessage] = []
    ident = threading.get_ident()
    stack = _REGISTRY.setdefault(ident, [])
    stack.append(collected)
    # THE FILTER STATE STILL HAS TO BE "always", AND THAT PART IS UNAVOIDABLY
    # GLOBAL. Python remembers which warnings a location has already raised
    # and stays silent the second time, so without this the same analysis run
    # twice reports its mesh warnings once -- a note lost between solves.
    #
    # Scoping it with `catch_warnings()` is safe for the defect this module
    # exists to fix: a global filter makes MORE warnings fire, and every one
    # of them is still routed to the thread that raised it. What is NOT safe
    # is `record=True`, which is what redirects other threads' warnings into
    # one collector -- that is the part this replaces.
    #
    # `install()` IS CALLED HERE, NOT AT IMPORT, and what matters is that it
    # runs on every ENTRY to this function. Hoisting it just above the `with`
    # leaves ROUTING DURING THE CAPTURE unchanged -- a mutation run confirmed
    # that, and it is why no test objects -- because assigning
    # `warnings.showwarning` is what resets the internal route a foreign
    # `record=True` window installs, and that happens either way before any
    # warning can be raised.
    #
    # IT IS NOT FULLY EQUIVALENT, AND AN EARLIER COMMENT HERE CLAIMED IT WAS.
    # `catch_warnings().__exit__` restores whatever `showwarning` held at
    # entry, so calling `install()` INSIDE leaves the process as it found it,
    # while hoisting leaves the dispatcher installed process-wide forever.
    # Inside is the tidier of the two, and "equivalent for routing" is the
    # honest claim rather than "provably equivalent".
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            install()
            yield collected
    finally:
        stack.pop()
        if not stack:
            _REGISTRY.pop(ident, None)
