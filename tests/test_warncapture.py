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


def test_a_nested_capture_propagates_outward():
    """A sweep compiles a document INSIDE a solve capture, on one thread.

    EVERY collector on the stack sees the warning, the outermost included.
    This test asserted the OPPOSITE when the module shipped -- "the innermost
    collector claims the warning; the outer ones do not see it" -- and that
    containment was the regression #303 was filed for: a node's compile
    warning never reached the solve's notes, and on the sweep path `harness`
    clones the document per sample, so the clone's notes are discarded and the
    warning reached nobody at all.

    The containment was not even consistent. A foreign
    `catch_warnings(record=True)` around a capture DOES see the warning,
    through the forwarding chain, so "the outer one does not see it" held only
    when the outer window happened to be another `capturing()`.
    """
    with warncapture.capturing() as outer:
        warnings.warn("before the inner window")
        with warncapture.capturing() as inner:
            warnings.warn("inside the inner window")
        warnings.warn("after the inner window")

    assert [str(w.message) for w in inner] == ["inside the inner window"]
    assert [str(w.message) for w in outer] == [
        "before the inner window",
        "inside the inner window",
        "after the inner window"]


def test_three_levels_each_get_it_exactly_once():
    """The depth that decides between the two candidate fixes.

    Handing off to "the next collector down" was the other proposal, and at
    three levels it leaves the OUTERMOST list empty — which is
    `_capturing_solver_notes`, the collector wired to the browser. So it would
    have shipped the same defect one level further out.

    Exactly once per list is the other half: a warning appearing twice in one
    user-visible note list would be a worse defect than the one being fixed.
    """
    forwarded = []
    previous = warnings.showwarning

    def spy(message, category, filename, lineno, file=None, line=None):
        forwarded.append(str(message))

    warnings.showwarning = spy
    try:
        warncapture._PREVIOUS = None
        with warncapture.capturing() as first:
            with warncapture.capturing() as second:
                with warncapture.capturing() as third:
                    warnings.warn("raised at the bottom")
    finally:
        warnings.showwarning = previous
        warncapture._PREVIOUS = None

    for name, collected in (("outermost", first), ("middle", second),
                            ("innermost", third)):
        assert [str(w.message) for w in collected] == ["raised at the bottom"], (
            f"the {name} collector did not get it exactly once: {collected}")
    # And the log is not multiplied by the depth.
    assert forwarded == ["raised at the bottom"], forwarded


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
    assert [str(w.message) for w in foreign] == [
        "raised inside a foreign recording window"]


def test_overlapping_captures_survive_out_of_order_exits():
    """A enters, B enters, A exits, then B warns again at the same location."""
    first_entered = threading.Event()
    second_warned = threading.Event()
    first_exited = threading.Event()
    seen = {}
    errors = []

    def first():
        try:
            with warncapture.capturing() as caught:
                first_entered.set()
                assert second_warned.wait(timeout=10)
                warnings.warn("from the first capture")
            seen["first"] = [str(w.message) for w in caught]
        except BaseException as exc:
            errors.append(exc)
        finally:
            first_exited.set()

    def second():
        try:
            assert first_entered.wait(timeout=10)
            with warncapture.capturing() as caught:
                # The same call site also detects early restoration of an
                # ignore/default filter, not just loss of the dispatcher.
                for iteration in range(2):
                    if iteration:
                        assert first_exited.wait(timeout=10)
                    warnings.warn("repeated warning from the second capture")
                    second_warned.set()
            seen["second"] = [str(w.message) for w in caught]
        except BaseException as exc:
            errors.append(exc)

    with warnings.catch_warnings(record=True) as forwarded:
        warnings.simplefilter("ignore")
        before_handler = warnings.showwarning
        before_filters = warnings.filters
        original_filters = before_filters[:]
        threads = [threading.Thread(target=first), threading.Thread(target=second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert all(not thread.is_alive() for thread in threads)
        assert not errors
        assert warnings.showwarning is before_handler
        assert warnings.filters is before_filters
        assert warnings.filters == original_filters

    assert seen["first"] == ["from the first capture"]
    assert seen["second"] == ["repeated warning from the second capture"] * 2
    assert [str(w.message) for w in forwarded] == [
        "repeated warning from the second capture", "from the first capture",
        "repeated warning from the second capture",
    ]
    assert warncapture._REGISTRY == {}


def test_exception_exit_restores_warning_state_and_allows_a_fresh_capture():
    with warnings.catch_warnings(record=True) as forwarded:
        warnings.simplefilter("ignore")
        before_handler, before_filters = warnings.showwarning, warnings.filters
        with pytest.raises(RuntimeError, match="failed job"):
            with warncapture.capturing() as failed:
                warnings.warn("before failure")
                raise RuntimeError("failed job")
        assert warnings.showwarning is before_handler
        assert warnings.filters is before_filters
        assert warncapture._REGISTRY == {}
        with warncapture.capturing() as fresh:
            warnings.warn("fresh job")
    assert [str(w.message) for w in failed] == ["before failure"]
    assert [str(w.message) for w in fresh] == ["fresh job"]
    assert [str(w.message) for w in forwarded] == ["before failure", "fresh job"]


def test_sequential_captures_forward_to_the_current_handler(monkeypatch):
    first_log, second_log = [], []
    for target, message in ((first_log, "first log"), (second_log, "second log")):
        def handler(message, category, filename, lineno, file=None, line=None, _target=target):
            _target.append(str(message))

        monkeypatch.setattr(warnings, "showwarning", handler)
        with warncapture.capturing():
            warnings.warn(message)
    assert first_log == ["first log"]
    assert second_log == ["second log"]


def test_shared_window_keeps_its_upstream_through_a_nested_foreign_handler():
    """Nested captures reinstall routing; the enclosing job retains its log."""
    first_log, foreign_log = [], []

    def first_handler(message, category, filename, lineno, file=None, line=None):
        first_log.append(str(message))

    def foreign_handler(message, category, filename, lineno, file=None, line=None):
        foreign_log.append(str(message))

    with warnings.catch_warnings():
        warnings.showwarning = first_handler
        with warncapture.capturing() as outer:
            warnings.warn("before the foreign window")
            with warnings.catch_warnings():
                warnings.showwarning = foreign_handler
                with warncapture.capturing() as inner:
                    warnings.warn("inside the foreign window")
            warnings.warn("after the foreign window")
        assert warnings.showwarning is first_handler

    expected = ["before the foreign window", "inside the foreign window",
                "after the foreign window"]
    assert first_log == expected
    assert foreign_log == []
    assert [str(w.message) for w in outer] == expected
    assert [str(w.message) for w in inner] == ["inside the foreign window"]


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


def test_a_node_compiling_inside_a_solve_reaches_the_solve_notes():
    """#303: real node compilation reaches both captures on a worker thread.

    `sim/harness.py` calls `doc.compile()` from inside the worker thread while
    `_capturing_solver_notes` holds a capture open, and it does so on a CLONE
    of the document — `Document.from_json(source)` — one per sweep sample. So
    the clone's own node notes are thrown away with the clone, and the solve's
    notes are the only place a compile warning can land.

    Measured before the fix: the warning reached stderr and nothing else.
    """
    from concurrent.futures import ThreadPoolExecutor

    from softcad.api.seeds import pneumatic_gripper
    from softcad.api.ws import _capturing_solver_notes
    from softcad.tree.document import Document

    source = pneumatic_gripper()
    gripper_id = next(nid for nid in source.node_ids
                      if source.get_node(nid).node_type == "Gripper")
    serialized = source.to_json()
    caller_thread = threading.get_ident()

    def compile_a_clone():
        # The shape `response_probe` uses: clone, then compile, inside the
        # solve's capture. Return the node notes so both destinations can be
        # checked before the clone is discarded.
        clone = Document.from_json(serialized)
        clone.compile()
        return threading.get_ident(), clone.node_notes()

    with ThreadPoolExecutor(max_workers=1) as pool:
        (worker_thread, node_notes), notes = pool.submit(
            _capturing_solver_notes, compile_a_clone).result(timeout=30)

    assert worker_thread != caller_thread
    gripper_notes = node_notes[gripper_id]
    assert len(gripper_notes) == 1
    assert "will not grip" in gripper_notes[0]
    assert notes.count(gripper_notes[0]) == 1, (
        "a warning raised while compiling inside a solve did not reach the "
        f"solve's notes exactly once: {notes}")
