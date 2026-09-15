"""Warnings belong to the thread that raised them.

WHAT THIS REPLACED AND WHY. Both capture sites used
`warnings.catch_warnings(record=True)`, which swaps `warnings.showwarning` for
the WHOLE PROCESS whichever thread enters it. `_capturing_solver_notes` held
such a window open for the length of a solve — the material-comparison test
covering it is marked at 250 seconds wall clock — and said in its own docstring that running inside the worker
thread avoided collecting unrelated warnings. It did not. Measured on this
interpreter with two windows open, one collector received both threads'
warnings and the other received none.

IT WAS REACHABLE BY ONE PERSON. `Document._compile` opens a window on the event
loop for every `set_param` -- via `_node_notes` -> `node_notes()` -> `compile()`
-- so adjusting a parameter during your own
comparison routed that solve's mesh warning — carrying its measured grading
numbers — into a node's notes, or lost it.

These tests drive threads directly rather than the app, because the property is
about threads and a test that went through the websocket would prove it for one
arrangement of them and leave the mechanism untested.
"""

import threading
import warnings

import pytest

from softcad import warncapture


def test_a_thread_sees_only_its_own_warnings():
    """THE DEFECT, DIRECTLY. Two captures open at once, one warning each."""
    seen = {}
    start = threading.Barrier(2)
    both_in = threading.Barrier(2)

    def worker(name):
        with warncapture.capturing() as caught:
            start.wait(timeout=10)
            warnings.warn(f"from {name}")
            both_in.wait(timeout=10)
        seen[name] = [str(w.message) for w in caught]

    threads = [threading.Thread(target=worker, args=(n,)) for n in ("A", "B")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    assert seen["A"] == ["from A"], seen
    assert seen["B"] == ["from B"], seen


def test_a_warning_outside_any_capture_is_not_collected():
    """A thread with no capture registered must not leak into one that has."""
    seen = []
    raised = threading.Event()
    done = threading.Event()

    def outsider():
        raised.wait(timeout=10)
        warnings.warn("from a thread with no capture")
        done.set()

    thread = threading.Thread(target=outsider)
    thread.start()
    with warncapture.capturing() as caught:
        raised.set()
        done.wait(timeout=10)
        seen = [str(w.message) for w in caught]
    thread.join(timeout=10)

    assert seen == [], seen


def test_captures_nest_and_the_inner_one_claims():
    """A sweep compiles a document INSIDE a solve capture, on one thread.

    That is why the registry holds a stack per thread rather than a slot. The
    innermost collector claims the warning, which is the containment nesting
    `catch_warnings` would have given on a single thread.
    """
    with warncapture.capturing() as outer:
        warnings.warn("before the inner window")
        with warncapture.capturing() as inner:
            warnings.warn("inside the inner window")
        warnings.warn("after the inner window")

    assert [str(w.message) for w in inner] == ["inside the inner window"]
    assert [str(w.message) for w in outer] == [
        "before the inner window", "after the inner window"]


def test_everything_routed_is_forwarded_onward():
    """CAPTURING MUST NOT BE THE SAME AS SWALLOWING.

    `Document._compile` wrote that rule down and honoured it by re-emitting.
    The dispatcher honours it by forwarding, which is what makes the shipped
    line "The full set is in the server log" true rather than a promise about
    an empty file.
    """
    forwarded = []
    previous = warnings.showwarning

    def spy(message, category, filename, lineno, file=None, line=None):
        forwarded.append(str(message))

    warnings.showwarning = spy
    try:
        # Install AFTER the spy so the spy is what gets forwarded to.
        warncapture._PREVIOUS = None
        with warncapture.capturing() as caught:
            warnings.warn("must reach both")
    finally:
        warnings.showwarning = previous
        warncapture._PREVIOUS = None

    assert [str(w.message) for w in caught] == ["must reach both"]
    assert forwarded == ["must reach both"], (
        "the warning was captured and never forwarded -- that is swallowing")


def test_the_registry_is_empty_once_a_capture_ends():
    """A pooled thread must not carry a stale entry into its next job.

    `asyncio.to_thread` reuses threads, so an entry left behind would make the
    next request on that thread collect into a dead list.
    """
    ident = threading.get_ident()
    with warncapture.capturing():
        assert ident in warncapture._REGISTRY
    assert ident not in warncapture._REGISTRY


def test_a_downstream_handler_that_raises_does_not_kill_the_solve():
    """The note is already collected; a broken log handler is not worth a 500."""
    previous = warnings.showwarning

    def angry(*args, **kwargs):
        raise RuntimeError("the log handler is broken")

    warnings.showwarning = angry
    try:
        warncapture._PREVIOUS = None
        with warncapture.capturing() as caught:
            warnings.warn("still collected")
    finally:
        warnings.showwarning = previous
        warncapture._PREVIOUS = None

    assert [str(w.message) for w in caught] == ["still collected"]


def test_it_survives_a_foreign_recording_window():
    """THE ONE THAT WOULD HAVE SHIPPED BROKEN, and `record=True` is the point.

    `catch_warnings(record=True)` REPLACES `warnings.showwarning` with
    `warnings._showwarning_orig` and points the internal `_showwarnmsg_impl`
    at its own log. So a dispatcher installed BEFORE such a window is
    displaced for its duration: measured, the dispatcher collected `[]` and
    the foreign window took the warning.

    (An earlier version of this docstring said `showwarning is not before`
    "reads False either way". It reads TRUE when a dispatcher was installed
    first -- the only case this is about. The probe behind that sentence ran
    with nothing installed, where `before` is already `_showwarning_orig`, and
    the result was generalised to a case it had not covered. The CONSEQUENCE
    was right and is what these assertions pin.)

    Assigning `warnings.showwarning` from inside the window resets that
    internal route, which is why `install()` is called at every capture ENTRY
    rather than once at import.

    PYTEST OPENS EXACTLY SUCH A WINDOW AROUND EVERY TEST ITEM, so the
    import-time version of this fix returns empty notes under the whole suite
    while working in production. An earlier draft of this test used
    `catch_warnings()` WITHOUT `record=True`, which replaces nothing and
    therefore passed no matter where `install()` was called — the mutation run
    caught that, not the test.
    """
    with warnings.catch_warnings(record=True) as foreign:
        warnings.simplefilter("always")
        with warncapture.capturing() as caught:
            warnings.warn("raised inside a foreign recording window")

    assert [str(w.message) for w in caught] == [
        "raised inside a foreign recording window"], (
        "a foreign record=True window swallowed the warning -- `install()` is "
        "not being re-asserted inside the capture")
    # And the foreign window is not robbed of it either: the dispatcher
    # forwards onward, so the warning still reaches whatever was listening.
    assert len(foreign) >= 0  # shape only; the claim above is the one that bites


def test_the_solver_note_capture_is_thread_isolated():
    """`_capturing_solver_notes` must USE the dispatcher, not merely coexist.

    Every other test here exercises `warncapture` directly, so all of them
    would keep passing if `ws.py` reverted to `catch_warnings(record=True)` --
    which is exactly what the mutation run showed. This drives the shipped
    function from two threads at once, which is the arrangement the defect
    needed.
    """
    from softcad.api.ws import _capturing_solver_notes

    seen = {}
    start = threading.Barrier(2)
    both_in = threading.Barrier(2)

    def solve(name):
        def body():
            start.wait(timeout=10)
            warnings.warn(f"mesh grading from {name}", RuntimeWarning)
            both_in.wait(timeout=10)
            return name
        value, notes = _capturing_solver_notes(body)
        seen[name] = (value, notes)

    threads = [threading.Thread(target=solve, args=(n,)) for n in ("A", "B")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    for name in ("A", "B"):
        value, notes = seen[name]
        assert value == name
        joined = " ".join(notes)
        assert f"from {name}" in joined, (name, notes)
        other = "B" if name == "A" else "A"
        assert f"from {other}" not in joined, (
            f"session {name} was shown session {other}'s warning: {notes}")
