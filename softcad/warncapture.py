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
sessions to be one person: the one-job-at-a-time guard was a per-connection
local, and nothing then serialised one session's solve against another's.
Jobs now have a project-wide guard and share one numerical worker; document
compilation on the event loop can still overlap the worker's warning capture.
(`_LOCK` below guards this module's warning lifecycle, not numerical jobs.)

**WHAT THIS DOES INSTEAD.** One `showwarning` handler for the process, routing
each warning to a stack of collectors registered for the thread that raised it,
and forwarding every warning onward to the handler in place when the shared
capture window began. No
thread can see another's warnings, because routing is by `get_ident()` and a
registry entry is pushed and popped on the same thread inside one call.

The process-wide warning state has one shared lifetime: the first capture
saves it and the last capture restores it. Independent `catch_warnings`
windows are unsafe even without `record=True`: if A enters, B enters, then A
exits first, A restores the original handler while B is still collecting.
The active-capture count prevents both handler and filter restoration until
every collector has finished.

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

Reinstalling the dispatcher does not change that shared upstream handler.
A nested foreign context may temporarily install another handler, but it
must not redirect the enclosing solve's server log after that context ends.
Foreign contexts around the entire shared window are supported; arbitrary
foreign contexts whose exits cross the shared window's last exit are not.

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
#: Mutated under `_LOCK`; dispatch reads only the current thread's stack.
_REGISTRY: Dict[int, List[List[warnings.WarningMessage]]] = {}

#: Upstream handler for the shared window, pinned until its last capture
#: exits. A new window picks up its own current recording/logging handler.
_PREVIOUS = None

#: One shared warning-state window, regardless of thread or nesting order.
_ACTIVE = 0
_WINDOW = None
_LOCK = threading.RLock()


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
    A new shared window picks up the current upstream handler. During an
    active window, reinstall the dispatcher without changing that upstream:
    a nested foreign handler must not hijack the enclosing solve's log.
    Never chain the dispatcher onto itself.
    """
    global _PREVIOUS
    with _LOCK:
        current = warnings.showwarning
        if _ACTIVE == 0 and current is not _dispatch:
            _PREVIOUS = current
        warnings.showwarning = _dispatch


@contextmanager
def capturing():
    """Collect warnings raised BY THIS THREAD, yielding the list.

    The list is filled as warnings arrive rather than at exit, so a caller
    that wants a partial record after an exception can still read it.
    """
    global _ACTIVE, _WINDOW
    collected: List[warnings.WarningMessage] = []
    ident = threading.get_ident()
    with _LOCK:
        if _ACTIVE == 0:
            # This is one process-wide window, NOT a window per thread.
            # Its exit may run on a different thread from its entry.
            _WINDOW = warnings.catch_warnings()
            _WINDOW.__enter__()
        # Repeated warnings must reach every solve, even at the same source
        # location. Reassert both routing and filtering after foreign contexts.
        warnings.simplefilter("always")
        install()
        stack = _REGISTRY.setdefault(ident, [])
        stack.append(collected)
        _ACTIVE += 1
    try:
        yield collected
    finally:
        with _LOCK:
            stack.pop()
            if not stack:
                _REGISTRY.pop(ident, None)
            _ACTIVE -= 1
            if _ACTIVE == 0:
                _WINDOW.__exit__(None, None, None)
                _WINDOW = None
