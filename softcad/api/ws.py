"""The live edit loop: client sends a parameter change over WebSocket, the
server applies it to the `Document` (dirty-propagation recompile handles
the rest), meshes the recompiled field at a low "live" resolution, and
streams the mesh back. `commit: false` messages (mid-drag) skip the
undo snapshot and disk save; `commit: true` (drag release) persists.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from .. import warncapture
import warnings
from dataclasses import dataclass
from dataclasses import replace

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from ..materials.model import stiffness_range
from ..mesh.marching_cubes import marching_cubes
from ..sim.boundary import AppliedLoad, AppliedPressure, FixedSupport, Gravity
from ..sim.tetmesh import outer_surface_faces, tetrahedralize
from ..sim.mesh_scope import (capture_mesh_scope, current_mesh_diagnostics,
                              observe_mesh, scope_notes)
from ..sim.xpbd import DEFAULT_QUALITY, XPBDSolver
from ..tree.nodes import NODE_TYPES
from .store import FittedMaterial, ProjectLoadError, ProjectRecord, SolveSnapshot, store
from . import jobs
from .jobs import run_in_worker as _run_in_worker

_log = logging.getLogger(__name__)

LIVE_RESOLUTION = (48, 48, 48)
SOLVE_RESOLUTION = 8
TIER2_ELEMENTS = 500
#: Quadratic elements carry ten nodes each instead of four, so the same
#: element budget is roughly 2.5x the degrees of freedom. P2 is accurate at
#: far coarser meshes than P1 — 0.873 of closed form against 0.505 on the
#: *same* mesh — so the right move when raising the order is to coarsen,
#: not to keep the count and pay twice.
TIER2_P2_ELEMENTS = 220
TIER2_MAX_ITERATIONS = 40
# Animation meshes at a higher resolution than the static preview solve. A
# grid coarse enough for a solid block eats away a part with thin features —
# the 3-finger gripper comes out at 90% of its true volume at resolution 10 —
# and an animation showing a partly-dissolved model is worse than none.
ANIMATE_RESOLUTION = 14
# A material comparison is N animations, so its per-animation budget is
# smaller. Frames matter less here than in a single animation: the question
# is "how much further does one bend than another", which the end state
# answers, not the path.
COMPARE_RESOLUTION = 10
COMPARE_FRAMES = 8
#: Offered when the client does not name a set. Silicones only, and all below
#: `xpbd.TIER1_STIFFNESS_CEILING` — a rigid plastic in this list would be
#: under-stiffened by the solver and, being the extreme of the range, would
#: skew the whole comparison it anchors.
DEFAULT_COMPARE_MATERIALS = [
    "ecoflex_00_30",
    "dragon_skin_10",
    "dragon_skin_30",
]


async def handle_ws(websocket: WebSocket, project_id: str) -> None:
    await websocket.accept()
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        await websocket.send_json({"type": "error", "message": f"unknown project {project_id!r}"})
        await websocket.close()
        return
    except ProjectLoadError as exc:
        await websocket.send_json({"type": "error", "message": str(exc),
                                   "recovery_url": exc.recovery_url})
        await websocket.close()
        return

    # One long job at a time, dispatched off the receive loop. Everything
    # else is still handled inline: those are milliseconds and ordering
    # matters for them — a `set_param` that overtook the `add_node` before it
    # would edit a node the document does not have yet.
    job: dict = {"task": None, "kind": None}
    record.connections.add(websocket)
    # Existing clients retain their established progress/result ordering.
    # The current UI opts into cross-client coordination notifications.
    if websocket.query_params.get("jobs") == "1":
        record.job_connections.add(websocket)

    try:
        await _send_document(_ResponseSocket(websocket, record), record)
        await _send_mesh(_ResponseSocket(websocket, record), record)
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await _ResponseSocket(websocket, record).send_json({"type": "error", "message": "invalid JSON"})
                continue

            if not isinstance(msg, dict):
                await _ResponseSocket(websocket, record).send_json({"type": "error", "message": "a message must be a JSON object"})
                continue
            mtype = msg.get("type")
            if mtype == "cancel":
                await _cancel_job(_ResponseSocket(websocket, record, msg.get("request_id")),
                                  job, msg.get("job_id"))
                continue

            if mtype in LONG_RUNNING:
                await _start_job(websocket, record, msg, job)
                continue

            await _handle_message(_ResponseSocket(websocket, record, msg.get("request_id")), record, msg)
    except WebSocketDisconnect:
        pass
    finally:
        record.connections.discard(websocket)
        record.job_connections.discard(websocket)
        # A disconnected client cannot read the result, and the job holds a
        # reference to the record it was solving.
        execution = job.get("execution")
        if execution is not None:
            await jobs.cancel(record, execution)


#: Message kinds run off the receive loop, so the socket keeps reading.
#:
#: Each already offloads its CPU work with `asyncio.to_thread`, so the event
#: loop was never blocked — but `_handle_message` was awaited *inline*, so
#: `receive_text()` was not reached again until the job finished. A sweep is
#: 2N solves, minutes during which no message could arrive, which made cancel
#: structurally impossible rather than merely unimplemented.
LONG_RUNNING = frozenset({"solve", "animate", "compare_materials", "run_analysis"})
MUTATING = frozenset({"add_node", "set_root", "set_param", "set_brief", "set_fabrication_settings", "undo", "redo",
                      "restore_revision", "create_variant", "switch_variant"})


def _check_variant_activation(record, msg, *, job=False):
    token = msg.get("expected_variant_activation_id")
    if token is not None and token != record.variant_activation_id:
        raise ValueError("the active variant changed; refresh before editing or calculating")
    if record.requires_variant_activation:
        if job:
            if msg.get("expected_revision_id") is None:
                raise ValueError("variant calculations require expected_revision_id; refresh or update this client")
        elif token is None:
            raise ValueError("variant edits require expected_variant_activation_id; refresh or update this client")


class _ResponseSocket:
    """Tag responses with the document revision and originating command."""

    def __init__(self, websocket, record, request_id=None):
        self.websocket = websocket
        self.record = record
        self.request_id = request_id

    async def send_json(self, payload):
        payload = _scope_result_payload(payload)
        payload = {**payload, "revision": self.record.revision,
                   "revision_id": self.record.revision_id}
        if self.request_id is not None:
            payload.setdefault("request_id", self.request_id)
        await self.websocket.send_json(payload)

    async def send_text(self, text):
        await self.send_json(json.loads(text))


def _scope_result_payload(payload):
    """Keep live result qualification consistent with the meshes actually used."""
    if payload.get("type") not in {"solve", "analysis", "animation", "material_comparison"}:
        return payload
    diagnostics = current_mesh_diagnostics()
    if diagnostics is None or (not diagnostics["meshes"] and payload.get("type") == "analysis"):
        return payload
    notes = list(payload.get("notes", []))
    # Scope evidence is appended after ordinary warning grouping/truncation.
    notes.extend(note for note in scope_notes(diagnostics) if note not in notes)
    result = {**payload, "meshDiagnostics": diagnostics, "notes": notes}
    if diagnostics["any_components_removed"]:
        from ..report import UNVERIFIED_MARK
        result["certifiable"] = False
        if "quantities" in payload:
            result["quantities"] = [
                {**quantity, "trustworthy": False, "qualified": False,
                 "mark": UNVERIFIED_MARK,
                 "basis": quantity["basis"] + "; automatic component filtering limits this result to retained mesh geometry"}
                for quantity in payload["quantities"]
            ]
    return result


class _JobSocket(_ResponseSocket):
    """Only publish work from an unchanged, uncancelled document snapshot."""

    def __init__(self, websocket, record, working, execution, source):
        super().__init__(websocket, record, execution["request_id"])
        self.working = working
        self.execution = execution
        self.source = source

    def current(self):
        return jobs.current(self.record, self.execution)

    async def send_json(self, payload):
        if not self.current():
            return
        if payload.get("type") in {"solve", "analysis", "animation", "material_comparison"}:
            # Publish retained data before the client can request an export
            # or an analysis of this result. Workers only ever touch `working`.
            self.record.last_solve = self.working.last_solve
            self.record.last_report = self.working.last_report
            self.record.reports = dict(self.working.reports)
            self.record.fitted_materials = dict(self.working.fitted_materials)
        await super().send_json({**payload, "job_id": self.execution["id"]})


async def _broadcast_edit(websocket, record, msg):
    """Invalidate every viewer of a project, including jobs on other sockets."""
    execution = record.active_job
    if execution and not execution["cancelled"]:
        await jobs.cancel(record, execution)
        owner = execution.get("socket")
        try:
            if owner is not None:
                await _ResponseSocket(owner, record, execution["request_id"]).send_json({
                    "type": "cancelled", "kind": execution["kind"], "was_running": True,
                    "job_id": execution["id"],
                    **jobs.state(record),
                })
        except (WebSocketDisconnect, RuntimeError):
            record.connections.discard(owner)
    sender = websocket.websocket if isinstance(websocket, _ResponseSocket) else websocket
    targets = list(record.connections) or [sender]
    for target in targets:
        response = _ResponseSocket(target, record, msg.get("request_id"))
        try:
            # Preserve the old mesh-only edit reply for untagged API clients.
            # Current clients request full acknowledgements with request_id;
            # other viewers always need the updated tree as well as the mesh.
            if (msg.get("request_id") is not None or target is not sender
                    or msg.get("type") in {"add_node", "set_brief", "set_fabrication_settings", "restore_revision", "create_variant",
                                           "switch_variant", "undo", "redo"}):
                await _send_document(response, record)
            await _send_mesh(response, record)
        except (WebSocketDisconnect, RuntimeError):
            record.connections.discard(target)


async def _cancel_job(websocket: WebSocket, job: dict, job_id=None) -> None:
    record = websocket.record
    requested = getattr(websocket, "request_id", None)
    execution = record.active_job
    matches = execution is not None and (
        execution["id"] == job_id if job_id is not None else
        execution["request_id"] == requested if requested is not None else
        execution is job.get("execution"))
    if not matches:
        if requested is not None and job_id is None:
            jobs.remember_cancel(record, requested)
        await websocket.send_json({"type": "cancelled", "kind": None,
                                   "was_running": False, "job_id": job_id,
                                   **jobs.state(record)})
        return
    await jobs.cancel(record, execution)
    payload = {"type": "cancelled", "kind": execution["kind"], "was_running": True,
               "request_id": execution["request_id"], "job_id": execution["id"],
               **jobs.state(record)}
    await websocket.send_json(payload)
    owner = execution.get("socket")
    if owner is not None and owner is not websocket.websocket:
        try:
            await _ResponseSocket(owner, record).send_json({**payload, **jobs.state(record)})
        except (WebSocketDisconnect, RuntimeError):
            record.connections.discard(owner)


async def _start_job(websocket: WebSocket, record: ProjectRecord, msg: dict, job: dict) -> None:
    """Run one long message off the receive loop.

    One active request per project, even across connections. Work uses an
    immutable document copy and is published only while its revision remains
    current; cancellation also suppresses any late worker progress messages.
    """
    response = _ResponseSocket(websocket, record, msg.get("request_id"))
    try:
        _check_variant_activation(record, msg, job=True)
        jobs.check_revision(record, msg.get("expected_revision_id"))
        execution = jobs.admit(record, msg.get("type"), msg.get("request_id"), websocket)
    except ValueError as exc:
        await response.send_json({"type": "error", "message": str(exc)})
        return
    working = execution["working"]
    response = _JobSocket(websocket, record, working, execution, execution["source"])

    async def run() -> None:
        execution["started"] = True
        try:
            if execution["cancelled"]:
                return
            await jobs.broadcast(record)
            with capture_mesh_scope():
                await _handle_message(response, working, msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # nothing awaits this task, so it reports itself
            # Logged with the traceback, not only relayed. Everything this
            # path can raise arrives at the client as the same shape, so a
            # refusal the code makes on purpose ("nothing to compare",
            # "resolution must differ") is indistinguishable from a fault in
            # the code. A NameError in the sweep's report-building read as an
            # ordinary error message for exactly one test run before this was
            # added, and `str(exc)` alone does not say where.
            _log.exception("job %s failed", msg.get("type"))
            await response.send_json({"type": "error", "message": str(exc)})
        finally:
            await jobs.finish(record, execution)

    job["kind"] = msg.get("type")
    job["task"] = asyncio.create_task(run())
    execution["task"] = job["task"]
    job["execution"] = execution


async def _handle_message(websocket: WebSocket, record: ProjectRecord, msg: dict) -> None:
    mtype = msg.get("type")
    try:
        if mtype in MUTATING:
            _check_variant_activation(record, msg)
        if mtype == "create_variant":
            store.create_variant(record.id, msg["name"], msg["source"], msg.get("expected_revision_id"))
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "switch_variant":
            store.switch_variant(record.id, msg["variant_id"], msg.get("expected_revision_id"),
                                 msg.get("expected_target_revision_id"))
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "restore_revision":
            if msg.get("expected_revision_id") is None:
                raise ValueError("restore_revision requires expected_revision_id; refresh before restoring")
            store.restore_revision(record.id, msg["revision_id"], msg["expected_revision_id"])
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "set_fabrication_settings":
            if msg.get("expected_revision_id") is None:
                raise ValueError("set_fabrication_settings requires expected_revision_id; refresh before saving")
            store.set_fabrication_settings(record.id, msg["settings"], msg["expected_revision_id"])
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "set_brief":
            if msg.get("expected_revision_id") is None:
                raise ValueError("set_brief requires expected_revision_id; refresh the project before editing")
            jobs.check_revision(record, msg["expected_revision_id"])
            record.document.set_brief(msg["brief"])
            record.invalidate_solve()
            record.snapshot()
            store.save(record.id)
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "add_node":
            node_cls = NODE_TYPES[msg["node_type"]]
            inputs = [record.document.get_node(i) for i in msg.get("input_ids", [])]
            node = node_cls(name=msg.get("name"), params=msg.get("params", {}), inputs=inputs)
            record.document.add(node, set_root=msg.get("set_root", True))
            record.invalidate_solve()
            record.snapshot()
            store.save(record.id)
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "set_root":
            record.document.set_root(msg["node_id"])
            record.invalidate_solve()
            record.snapshot()
            store.save(record.id)
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "set_param":
            record.document.set_param(msg["node_id"], msg["key"], msg["value"])
            record.invalidate_solve()
            if msg.get("commit", True):
                record.snapshot()
                store.save(record.id)
            await _broadcast_edit(websocket, record, msg)

        elif mtype == "undo":
            if record.undo():
                record.invalidate_solve()
                store.save(record.id)
                await _broadcast_edit(websocket, record, msg)
            else:
                await _send_document(websocket, record)
                await _send_mesh(websocket, record)

        elif mtype == "redo":
            if record.redo():
                record.invalidate_solve()
                store.save(record.id)
                await _broadcast_edit(websocket, record, msg)
            else:
                await _send_document(websocket, record)
                await _send_mesh(websocket, record)

        elif mtype == "request_mesh":
            await _send_mesh(websocket, record)

        elif mtype == "solve":
            await _send_solve(websocket, record, msg)

        elif mtype == "animate":
            await _send_animation(websocket, record, msg)

        elif mtype == "compare_materials":
            await _send_material_comparison(websocket, record, msg)

        elif mtype == "run_analysis":
            await _analysis_with_defaults(websocket, record, msg)

        else:
            await websocket.send_json({"type": "error", "message": f"unknown message type {mtype!r}"})

    except Exception as exc:  # a bad message or an unmeshable field shouldn't kill the socket
        _log.exception("message %s failed", mtype)
        await websocket.send_json({"type": "error", "message": str(exc)})


def _node_notes(record: ProjectRecord) -> dict:
    """Per-node compile warnings, for the client to show on the node itself.

    A library node that warns about its own design limit — `gripper()` states
    plainly that its fingers will not close, 7.4x short — was writing that to
    the server log, where the person who placed it never saw it. A warning
    that reaches no user is not a warning.

    Never fatal: a document that cannot compile still has a feature tree worth
    displaying, and failing to attach notes must not cost the user their tree.
    """
    if record.document.is_empty:
        return {}
    try:
        return record.document.node_notes()
    except Exception:  # noqa: BLE001 — notes are advisory, the tree is not
        return {}


async def _send_document(websocket: WebSocket, record: ProjectRecord) -> None:
    from ..simulation_preflight import simulation_preflight

    payload = {
        "type": "document",
        "name": record.name,
        "active_variant_id": record.active_variant_id,
        "variant_activation_id": record.variant_activation_id,
        "material_catalog_revision_id": record.material_catalog["revision_id"],
        **json.loads(record.document.to_json()),
        "notes": _node_notes(record),
        "simulation_preflight": simulation_preflight(record.document, record.revision_id),
        **jobs.state(record),
    }
    await websocket.send_text(json.dumps(payload))


_EMPTY_MESH = {"type": "mesh", "vertices": [], "faces": [], "stiffness": []}


async def _send_mesh(websocket: WebSocket, record: ProjectRecord) -> None:
    if record.document.is_empty:
        await websocket.send_json(_EMPTY_MESH)
        return
    field = record.document.compile()
    try:
        mesh = marching_cubes(field, resolution=LIVE_RESOLUTION)
    except ValueError:
        # degenerate geometry (a zero-size feature mid-drag) has no surface
        await websocket.send_json(_EMPTY_MESH)
        return

    # Python's json emits bare `NaN`/`Infinity`, which is invalid JSON and
    # kills the client's parser mid-stream — so a non-finite mesh must never
    # reach the socket. Degenerate parameter combinations are reachable by
    # ordinary slider dragging, so this is a real boundary, not a
    # can't-happen check.
    if not np.isfinite(mesh.vertices).all():
        await websocket.send_json(
            {**_EMPTY_MESH, "warning": "field evaluated to non-finite values; check for degenerate parameters"}
        )
        return

    payload = {
        "type": "mesh",
        "vertices": mesh.vertices.reshape(-1).round(5).tolist(),
        "faces": mesh.faces.reshape(-1).tolist(),
        "stiffness": [],
    }
    if field.material is not None:
        stiffness = _stiffness_per_vertex(field, mesh)
        payload["stiffness"] = stiffness if stiffness is not None else []
    await websocket.send_json(payload)


async def _send_animation(websocket: WebSocket, record: ProjectRecord, msg: dict) -> None:
    """Compute a deformation animation and stream the frames back."""
    if record.document.is_empty:
        await websocket.send_json({"type": "error", "message": "nothing to animate"})
        return

    field = record.document.compile()
    bcs = record.document.boundary_conditions()
    if not any(isinstance(bc, FixedSupport) for bc in bcs):
        await websocket.send_json(
            {"type": "error", "message": "add a FixedSupport before animating — nothing is anchored"}
        )
        return
    if not any(isinstance(bc, (AppliedLoad, AppliedPressure, Gravity)) for bc in bcs):
        await websocket.send_json(
            {"type": "error", "message": "add a Load, Pressure or Gravity — with nothing driving it, it cannot move"}
        )
        return

    mode = msg.get("mode", "dynamic")
    frames = int(msg.get("frames", 24))
    resolution = int(msg.get("resolution", ANIMATE_RESOLUTION))
    await websocket.send_json({"type": "animation_started", "mode": mode, "frames": frames})

    # Report progress as frames land. A gripper takes a couple of minutes to
    # animate, and with only a greyed-out button to show for it the app looks
    # hung rather than busy — which is indistinguishable, from the outside,
    # from being broken.
    loop = asyncio.get_running_loop()

    def report(done: int, total: int) -> None:
        asyncio.run_coroutine_threadsafe(
            websocket.send_json({"type": "animation_progress", "done": done, "total": total}), loop
        )

    try:
        # The thirteenth site, and the one 6bfa531 wrongly said was already
        # the last: that commit wrapped the comparison and claimed it was
        # "the one solve site of thirteen" left bare. It was one of two. This
        # path prints a millimetre figure per frame, so the warning it was
        # dropping — "the solve will under-stiffen it and report too much
        # deflection (measured 5x too much at 26 MPa)" — is about the only
        # number it produces. SIX of the ten shipped presets are above that
        # 1 MPa ceiling: smooth_sil_950 1.4, tpu_95a 26, petg 2100, abs 2300,
        # pla 3500, aluminium_6061 68900 MPa. (Counted, after this comment's
        # first draft said three — in the block that exists to correct a
        # miscount. The check is on `max(E)` over the whole field, so one
        # rigid node trips it for the part: see #68.)
        animation, solver_notes = await _run_in_worker(
            _capturing_solver_notes,
            _run_animation, field, bcs, mode, frames, resolution, report
        )
    except (ValueError, KeyError) as exc:
        await websocket.send_json({"type": "error", "message": f"animation failed: {exc}"})
        return

    observe_mesh(getattr(animation, "mesh", None))
    peak = animation.peak_displacement
    await websocket.send_json(
        {
            "type": "animation",
            "mode": animation.mode,
            "faces": animation.faces.reshape(-1).tolist(),
            "restVertices": animation.display_vertices.reshape(-1).round(3).tolist(),
            "frames": [f.reshape(-1).round(3).tolist() for f in animation.frames],
            # normalized against the peak across the *whole* animation, not
            # per frame — per-frame normalization would repaint the colour
            # scale every step and make a growing deflection look static
            "displacement": [
                (d / peak).round(3).tolist() if peak > 1e-9 else d.round(3).tolist()
                for d in animation.displacement
            ],
            "labels": animation.labels,
            # What this animation cannot be read for. Dynamic timing and ramp
            # numerical-rest qualifications travel with their frames. The
            # solve path has sent its notes to the browser since 2.67 on the
            # rule that a warning reaching no user is not a warning, and a
            # per-frame millisecond figure is a far more quotable number than
            # anything the solve path prints.
            #
            # The animation's own caveats first, then the solver's: the mode
            # caveat says what the whole animation cannot be read for, and a
            # ceiling warning qualifies the numbers inside it. Reading them the
            # other way round puts a per-solve measurement above the statement
            # that the clock is not the material's.
            "notes": list(animation.notes) + solver_notes,
            "peakDisplacement": round(peak, 3),
            **_animation_convergence(animation),
        }
    )


def _animation_convergence(animation) -> dict:
    """Keep unchecked/dynamic frames distinct from a successful rest test."""
    return {
        "converged": animation.converged,
        "frameSolves": [
            {"converged": frame.converged, "steps": frame.steps, "maxSteps": frame.max_steps}
            for frame in animation.frame_solves
        ] if animation.frame_solves is not None else None,
    }


async def _send_material_comparison(
    websocket: WebSocket, record: ProjectRecord, msg: dict
) -> None:
    """Animate the current part in several materials and send them together.

    The three animations share one mesh, one display surface and one
    deflection scale, and the payload reflects that: `faces`, `restVertices`
    and `labels` are sent once rather than per material, and every
    `displacement` array is normalised against the peak across *all*
    materials. Normalising each material to its own peak would paint the
    stiffest part in the same colours as the softest, which would turn a
    quantitative comparison back into the thing it exists to replace.
    """
    if record.document.is_empty:
        await websocket.send_json({"type": "error", "message": "nothing to compare"})
        return

    field = record.document.compile()
    bcs = record.document.boundary_conditions()
    if not any(isinstance(bc, FixedSupport) for bc in bcs):
        await websocket.send_json(
            {"type": "error", "message": "add a FixedSupport before comparing — nothing is anchored"}
        )
        return
    if not any(isinstance(bc, (AppliedLoad, AppliedPressure, Gravity)) for bc in bcs):
        await websocket.send_json(
            {"type": "error", "message": "add a Load, Pressure or Gravity — with nothing driving it, nothing differs"}
        )
        return

    requested = list(msg.get("materials") or DEFAULT_COMPARE_MATERIALS)
    names, fitted_notes, untrusted = _resolve_materials(record, requested)
    frames = int(msg.get("frames", COMPARE_FRAMES))
    resolution = int(msg.get("resolution", COMPARE_RESOLUTION))
    await websocket.send_json(
        # `requested` rather than `names`: the latter now holds Material objects
        # for any fitted entry, which do not serialise and would not be the
        # names the client asked for anyway.
        #
        # No `notes` here. This message carried them for three commits and the
        # browser dropped every one: `ComparisonStartedMessage` never declared
        # the field and the store branch read only `materials` and `frames`.
        # The fix is not to declare it — nothing renders during the busy state
        # but a progress bar, and the solver notes do not exist yet, so a
        # `notes` key here would have to be stashed and merged when the result
        # lands. They ride on `material_comparison` instead, where the
        # transport already has somewhere to put them.
        {"type": "comparison_started", "materials": requested, "frames": frames}
    )

    loop = asyncio.get_running_loop()

    def report(done: int, total: int) -> None:
        asyncio.run_coroutine_threadsafe(
            websocket.send_json({"type": "animation_progress", "done": done, "total": total}), loop
        )

    try:
        # `_capturing_solver_notes`, like the other twelve solve sites. This was
        # the thirteenth and the only bare one, so the stiffness-ceiling warning
        # a stiff fitted material raises — "the solve will under-stiffen it and
        # report too much deflection" — reached the server log and stopped
        # there, on the one path whose entire output is deflection.
        comparison, solver_notes = await _run_in_worker(
            _capturing_solver_notes,
            _run_comparison, field, bcs, names, frames, resolution, report
        )
    except (ValueError, KeyError) as exc:
        await websocket.send_json({"type": "error", "message": f"comparison failed: {exc}"})
        return

    for animation in comparison.animations:
        observe_mesh(getattr(animation, "mesh", None))
    peak = comparison.peak_displacement
    first = comparison.animations[0]

    def normalised(magnitudes):
        return [
            (d / peak).round(3).tolist() if peak > 1e-9 else d.round(3).tolist()
            for d in magnitudes
        ]

    await websocket.send_json(
        {
            "type": "material_comparison",
            "peakDisplacement": round(peak, 3),
            # shared by construction — one mesh, one display surface, one ramp
            "faces": first.faces.reshape(-1).tolist(),
            "restVertices": first.display_vertices.reshape(-1).round(3).tolist(),
            "labels": first.labels,
            "materials": [
                {
                    "name": material.name,
                    "youngsModulus": material.E,
                    "peak": round(animation.peak_displacement, 3),
                    "frames": [f.reshape(-1).round(3).tolist() for f in animation.frames],
                    "displacement": normalised(animation.displacement),
                    **_animation_convergence(animation),
                }
                for material, animation in zip(comparison.materials, comparison.animations)
            ],
            # Every frame, including zero load, must have reached numerical
            # rest. This is a necessary condition, not a new accuracy claim;
            # applicability and calibration caveats remain in the notes.
            "certifiable": comparison.converged and not untrusted,
            "notes": list(fitted_notes) + comparison.notes + solver_notes,
        }
    )


def _run_comparison(field, bcs, names, frames: int, resolution: int, progress=None):
    from ..sim.compare import compare_animated

    return compare_animated(
        field, bcs,
        materials=list(names),
        resolution=resolution,
        frames=frames,
        max_steps=25,
        display_resolution=48,
        progress=progress,
    )


def _run_animation(field, bcs, mode: str, frames: int, resolution: int, progress=None):
    from ..sim.animate import dynamic, ramp

    if mode == "ramp":
        return ramp(field, bcs, resolution=resolution, frames=frames, max_steps=25, progress=progress)
    return dynamic(field, bcs, resolution=resolution, frames=frames, steps_per_frame=2, progress=progress)


def _run_tier2(field, bcs, target_elements: int, max_iterations: int = TIER2_MAX_ITERATIONS,
               order: int = 1):
    """Tier 2 is imported lazily: it pulls in tetgen and SciPy's optimizer,
    which the interactive edit loop never needs.

    `max_iterations` is capped for the interactive path. Newton-CG's cost
    scales with the system's condition number, and a graded part spanning
    rigid plastic to soft silicone is a ~10^4 stiffness ratio, which can take
    many minutes. The result carries `converged`, so a capped solve returns a
    partial answer explicitly flagged as such — which is more useful, and more
    honest, than a UI that appears to hang. Call `sim.tier2.solve_accurate`
    directly, without the cap, when the number has to be final.
    """
    from ..sim.tier2 import solve_accurate
    from ..sim.boundary import AppliedPressure

    model = "neo_hookean"
    coeffs = None
    if field.material is not None:
        # use the dominant material's own constitutive law and coefficients
        # rather than a generic default
        dominant = field.material.palette[0]
        if dominant.model in ("yeoh", "mooney_rivlin", "neo_hookean"):
            model, coeffs = dominant.model, dominant.coeffs
    mesh, result = solve_accurate(
        field,
        bcs,
        target_elements=target_elements,
        **({"surface_resolution": 48} if any(isinstance(bc, AppliedPressure) and bc.sealed_chamber for bc in bcs) else {}),
        order=order,
        model=model,
        coeffs=coeffs,
        max_iterations=max_iterations,
    )
    return mesh, result


#: How many distinct solver warnings an analysis may surface before the rest
#: are collapsed into a count. A single solve rarely reaches this; a sweep is
#: `2N` solves and each mesh warning carries its own measured numbers, so they
#: do not de-duplicate. Six is enough to show a pattern and short enough that
#: the analysis result is still the thing on screen.
SOLVER_NOTE_LIMIT = 6

#: Warning categories that never become a user-facing note.
#:
#: `_capturing_solver_notes` keeps everything raised in the worker thread, and
#: everything includes our dependencies' API churn. Measured: a preset-only
#: material comparison -- no fitted law, nothing wrong with the part -- arrived
#: in the browser carrying *"Setting the shape on a NumPy array has been
#: deprecated in NumPy 2.5"*, raised by scikit-image inside `marching_cubes`.
#:
#: The notes list is where this tool says the mesh is graded badly, or the
#: modulus is above the tier's ceiling, or the clock is not the material's. A
#: user who learns it also carries library chatter stops reading it, and then
#: the ceiling warning is lost to the same indifference it was written to
#: overcome.
#:
#: **Filtered by category rather than by source file**, which is the part worth
#: stating. Filtering on the warning's filename looks more precise and is
#: wrong: `warnings.warn(..., stacklevel=2)` attributes a warning to its
#: CALLER, so this project's own uncovered-modes `RuntimeWarning` is reported
#: against `concurrent/futures/thread.py` when raised through `to_thread`.
#: Filename-filtering would drop it. Category survives any stacklevel.
#:
#: The categories here are the ones that describe *code* -- an API that will
#: change, an import that resolved oddly, a file left open. A note describes
#: the user's *part*. `RuntimeWarning` and `MeshQualityWarning` are kept
#: precisely because a numeric warning during a solve is about the part even
#: when numpy raised it.
SILENT_NOTE_CATEGORIES = (
    DeprecationWarning,
    PendingDeprecationWarning,
    FutureWarning,
    ImportWarning,
    ResourceWarning,
)


def _group_solver_warnings(caught) -> list:
    """Collapse repeats of one check into a single line naming its range.

    An analysis runs many solves and each mesh warning quotes the number it
    measured, so plain de-duplication cannot collapse them: sixteen solves give
    sixteen paragraphs differing in a decimal. `MeshQualityWarning` carries a
    `kind` — a stable key for *which* check fired — so repeats can be
    recognised across solves whose values differ.

    A group reports the **range** its values spanned rather than the worst of
    them. Which end is worse depends on the check: a grading concentration is
    bad when low, an element count when high. A consumer that ranked them
    would need a direction per kind and would get it wrong for the next check
    added; a range needs no direction and cannot be wrong.

    Warnings without a `kind` — anything from outside the mesher — fall back
    to de-duplication by text, so this is additive rather than a replacement.
    First-seen order is preserved either way, because the order the checks
    fired in is information.

    `SILENT_NOTE_CATEGORIES` is dropped here rather than at the `warnings`
    filter, deliberately: the server log should keep every one of them. The
    question this function answers is not what was raised, it is what the user
    is told, and those are different lists.
    """
    notes: list = []
    groups: dict = {}

    for entry in caught:
        message = entry.message
        if isinstance(message, SILENT_NOTE_CATEGORIES):
            continue
        kind = getattr(message, "kind", None)
        text = str(message)

        if kind is None:
            if text not in notes and text not in groups:
                notes.append(text)
            continue

        if kind not in groups:
            groups[kind] = {"count": 0, "values": [], "text": text,
                            "slot": len(notes)}
            notes.append(None)          # reserve this position
        group = groups[kind]
        group["count"] += 1
        if getattr(message, "value", None) is not None:
            group["values"].append(float(message.value))

    for group in groups.values():
        text, count, values = group["text"], group["count"], group["values"]
        if count > 1:
            if values:
                lo, hi = min(values), max(values)
                spread = (f"measured {lo:.4g}" if lo == hi
                          else f"measured {lo:.4g} to {hi:.4g}")
            else:
                spread = "no value reported"
            text = (f"[{count} solves in this run reported this; {spread}] "
                    + text)
        notes[group["slot"]] = text

    return notes


def _capturing_solver_notes(fn, *args, **kwargs):
    """Run a solve, returning `(value, notes)` with its warnings as text.

    `_node_notes` states this project's rule already: *"A warning that reaches
    no user is not a warning."* Compile warnings reach the node that raised
    them. Mesher and solver warnings reached the server log and stopped there,
    so everything `sim/tier2.py` has learned to say — that the mesh is graded
    badly enough to sit outside the published accuracy band, that the solve
    will take minutes, that `quality_ratio` has left the envelope — was
    invisible to anyone using the tool through a browser.

    **Captured per THREAD, not per window, and the difference was a defect.**
    This used `warnings.catch_warnings(record=True)` and said it ran inside the
    worker thread to avoid picking up unrelated warnings. That reasoning was
    wrong: `catch_warnings` swaps `warnings.showwarning` for the WHOLE PROCESS
    whichever thread enters it, so the placement prevented nothing. Measured on
    this interpreter with two windows open at once, one collector received both
    threads' warnings and the other received none.

    It was reachable by ONE PERSON. `Document._compile` opens its own window
    on the event loop for every `set_param` -- reached via `_node_notes` ->
    `node_notes()` -> `compile()` -- and this one stayed open
    for the length of a solve, and the material-comparison test that covers
    it is marked at 250 seconds wall clock -- so
    adjusting a parameter mid-solve routed that solve's mesh warning, with its
    measured grading numbers, into a node's notes, or lost it. Nothing forced
    the two to be one person either: the one-job guard was a per-connection
    local and nothing then serialised one session's solve against another's.
    Jobs now have a project-wide guard and share one numerical worker.

    `warncapture.capturing` routes by the ident of the thread that RAISED the
    warning, so no session can see another's, and forwards everything to the
    previous handler so the server log still has the full text -- which is what
    the truncation note below promises a reader.

    De-duplicated: `conforming_tetmesh` can raise the same warning for the
    mesh and for a re-mesh, and a list that repeats itself reads as noise.

    **Capped, and never silently.** An analysis is not one solve: a sweep is
    `2N` of them, and the mesh warnings carry their own measured numbers — the
    grading warning quotes the concentration it saw — so de-duplication does
    not collapse them the way it does for a single solve. Twenty near-identical
    paragraphs is the same as no warning at all. Past `SOLVER_NOTE_LIMIT` the
    rest are replaced by a line saying how many there were, because a list that
    quietly stops is worse than a long one: it reads as "that was all".
    """
    with warncapture.capturing() as caught:
        value = fn(*args, **kwargs)

    notes = _group_solver_warnings(caught)

    if len(notes) > SOLVER_NOTE_LIMIT:
        hidden = len(notes) - SOLVER_NOTE_LIMIT
        notes = notes[:SOLVER_NOTE_LIMIT] + [
            f"...and {hidden} further distinct solver warning"
            f"{'s' if hidden > 1 else ''} from this run, not shown here. An "
            "analysis runs many solves and each reports its own measured "
            "numbers, so the list is truncated rather than allowed to bury "
            "the result. The full set is in the server log."
        ]
    return value, notes


def _run_tier1(field, bcs, resolution: int, quality: str, max_steps: int,
               inclusions=None):
    """Tier 1's mesh and solve, together, so both can be threaded and both
    can have their warnings captured.

    `tetrahedralize` used to run on the event loop. It is the call that warns
    about an under-resolved part and about elongated cells — the two things a
    user most needs told — so it belongs on the same side of the thread
    boundary as the capture.
    """
    mesh = tetrahedralize(field, resolution=resolution, inclusions=inclusions)
    solver = XPBDSolver(mesh, bcs, quality=quality)
    solver.field = field
    return mesh, solver.solve_to_rest(max_steps)


async def _send_solve(websocket: WebSocket, record: ProjectRecord, msg: dict) -> None:
    """Run a solve and stream back the deformed surface.

    This is request/response rather than part of the live edit loop: the
    solve takes seconds, not the ~16ms a drag frame allows, so driving it
    from every slider movement would just queue up stale work.
    """
    if record.document.is_empty:
        await websocket.send_json({"type": "error", "message": "nothing to solve: add geometry and a FixedSupport first"})
        return

    source_json = record.document.to_json()
    source_revision = record.revision
    field = record.document.compile()
    bcs = record.document.boundary_conditions()
    if not any(isinstance(bc, FixedSupport) for bc in bcs):
        # Without an anchor the body is unconstrained: any load accelerates
        # it as a rigid body forever and the "deflection" is meaningless.
        await websocket.send_json(
            {"type": "error", "message": "add a FixedSupport before solving — nothing is anchored"}
        )
        return

    quality = msg.get("quality", DEFAULT_QUALITY)
    from ..sim.boundary import AppliedPressure
    arm_setup = any(isinstance(bc, AppliedPressure) and bc.sealed_chamber for bc in bcs)
    resolution = int(msg.get("resolution", 36 if arm_setup else SOLVE_RESOLUTION))
    # "tier2_p2" is Tier 2 on quadratic elements. It is a separate menu
    # entry rather than a checkbox because the cost is not a small increment:
    # ten nodes per element instead of four, so the mesh wants to be coarser
    # when the order goes up, not the same.
    tier = 2 if quality in ("tier2", "tier2_p2") else 1
    order = 2 if quality == "tier2_p2" else 1
    await websocket.send_json(
        {"type": "solve_started", "quality": quality, "resolution": resolution, "tier": tier}
    )

    try:
        if 'arm_mesh_refinement' in msg:
            from ..arm_trials import arm_context
            from ..arm_reference import solve_structural
            arm_context(record)
            refinement = msg['arm_mesh_refinement']
            if quality!='tier2' or type(refinement) is not int or refinement not in (1,2):
                raise ValueError('The parametric arm mesh supports Tier 2 linear elements at refinement 1 or 2.')
            (mesh,result), solver_notes = await _run_in_worker(_capturing_solver_notes,solve_structural,
                record.document,refinement,int(msg.get('max_iterations',TIER2_MAX_ITERATIONS)))
            solver_notes.append(f'Parametric arm mesh refinement {refinement}, {len(mesh.tets)} linear tetrahedra. Compare refinements before interpreting a small displacement.')
        elif tier == 2:
            (mesh, result), solver_notes = await _run_in_worker(
                _capturing_solver_notes,
                _run_tier2,
                field,
                bcs,
                int(msg.get("target_elements", TIER2_P2_ELEMENTS if order == 2 else TIER2_ELEMENTS)),
                int(msg.get("max_iterations", TIER2_MAX_ITERATIONS)),
                order,
            )
        else:
            (mesh, result), solver_notes = await _run_in_worker(
                _capturing_solver_notes,
                _run_tier1,
                field,
                bcs,
                resolution,
                quality,
                int(msg.get("max_steps", 60)),
                # Declared rigid inclusions, read off the tree rather than the
                # compiled field: a union erases which operand a point came
                # from, so this is the only place that still knows.
                record.document.inclusions(),
            )
    except (ValueError, KeyError) as exc:
        await websocket.send_json({"type": "error", "message": f"solve failed: {exc}"})
        return

    if record.revision != source_revision or record.document.to_json() != source_json:
        await websocket.send_json({"type": "error", "message": "design changed during the solve; run it again"})
        return
    if not np.isfinite(result.positions).all():
        await websocket.send_json({"type": "error", "message": "solve diverged; try a coarser load or finer quality"})
        return

    # Retained for the analyses that run *after* a solve — `strain_report`
    # needs `mesh.tets`, which never goes on the wire and cannot be rebuilt
    # from the surface faces the client receives. Stamped with the document
    # that produced it so a consumer can check freshness rather than trusting
    # that invalidation fired.
    faces = outer_surface_faces(mesh.vertices, mesh.tets)
    observe_mesh(mesh)
    prediction = None
    if arm_setup:
        from ..arm_bench import active_setup, tip_observable
        setup = active_setup(record.document)
        if setup is not None:
            dims = setup.arm().dimensions()
            prediction = {'tip': tip_observable(mesh.vertices, faces, result.positions, dims['length'], dims['radius']),
                          'quality': quality, 'converged': bool(result.converged), 'iterations': int(result.iterations),
                          'tet_count': len(mesh.tets), 'solver_notes': solver_notes,
                          'mesh_diagnostics': current_mesh_diagnostics(),
                          'qualification': 'Exploratory simulation; no physical calibration or validation.'}
    record.last_solve = SolveSnapshot(
        mesh=mesh, result=result, quality=quality,
        document_json=source_json, revision_id=record.revision_id, arm_prediction=prediction,
    )

    magnitude = np.linalg.norm(result.displacement, axis=1)
    peak = float(magnitude.max())
    await websocket.send_json(
        {
            "type": "solve",
            **({'armPrediction': prediction} if prediction is not None else {}),
            "vertices": result.positions.reshape(-1).round(4).tolist(),
            "faces": faces.reshape(-1).tolist(),
            "displacement": magnitude.round(4).tolist(),
            # normalized for coloring; guard the all-zero case so an
            # unloaded solve doesn't divide by zero
            "displacementNormalized": (magnitude / peak).round(4).tolist() if peak > 1e-12 else magnitude.tolist(),
            "maxDisplacement": round(float(result.max_displacement), 4),
            "converged": bool(result.converged),
            "steps": int(result.iterations),
            "quality": quality,
            # What the mesher and solver said while producing this number.
            # Empty is the common case and means nothing was flagged — an
            # absent field would be indistinguishable from an older server.
            "notes": solver_notes,
        }
    )


def _stiffness_per_vertex(field, mesh) -> list:
    """Per-vertex log-normalized stiffness in [0, 1] for the viewport's
    stiffness-color mode. Log scale because the preset library spans ~6
    orders of magnitude (Ecoflex ~69 kPa to aluminium ~69 GPa) — on a linear
    scale every elastomer would collapse into the same color."""
    E = np.asarray(field.material.youngs_modulus(mesh.vertices))
    if not np.isfinite(E).all():
        return None
    lo, hi = stiffness_range()
    log_E = np.log10(np.clip(E, lo, hi))
    normalized = (log_E - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return np.round(normalized, 4).tolist()


#: Analyses reachable over the wire, by kind.
#:
#: A registry rather than a branch per analysis, so adding one is a dict entry
#: and the transport stays two message types instead of ten. Each entry names
#: the adapter that turns its result into `Quantity` objects — the frontend
#: never constructs one, because constructing it is what enforces "no number
#: without a basis", and a client free to build its own could pick the
#: flattering `trustworthy` flag.
#: The second mesh a strain margin solves on, to bound its peak-strain error.
#:
#: **16 — not 10, and not the 20 the sweep uses.** These are different
#: quantities and they were measured separately, which is the whole point of
#: this constant existing rather than reusing `harness.ALTERNATE_RESOLUTION`.
#:
#: Peak strain on a 60 x 10 x 8 Ecoflex cantilever, against the surface
#: closed form `eps = F L (H/2) / (E I)` = 0.01470:
#:
#:      res   peak strain   / closed form
#:        8      0.00701        0.477
#:       10      0.00824        0.561
#:       12      0.00918        0.625
#:       16      0.01030        **0.701**
#:       20      0.00984        0.670
#:
#: **The sequence turns around at 16.** `sim.strain` already documents that
#: peak and p95 both fail to converge and reverse at the same refinement,
#: because Tier 1 stair-steps its boundary and refining changes the part's
#: shape; this reproduces it on a different part.
#:
#: `StrainReport.peak` is an element-**centroid** maximum and the closed form
#: is a **surface** strain, so there is a geometric ceiling below 1.0. Measured
#: rather than derived: the outermost tet centroid sits at 3.5278 mm against a
#: half-thickness of 4.0, so the ceiling is **0.8819**, and it is the same at
#: every resolution because `min_cells` floors the through-thickness count at
#: 4. Against that ceiling the error at resolution 8 is **45.9%**.
#:
#: Which pair's disagreement actually bounds that error:
#:
#:      pair      shift   bounds 45.9%?   alternate solve
#:      8 / 10    17.7%   no                 88.3 s
#:      8 / 16    47.0%   **yes**           157.3 s
#:      8 / 20    40.5%   no                160.9 s
#:
#: So the widest pair is **not** the best one here, which is the opposite of
#: the sweep's answer and is only possible because this quantity is
#: non-monotone: resolution 20 sits back down the far side of the turn and
#: reports less spread than 16 while being no closer to the ceiling. Wider is
#: better only for a quantity that converges.
#:
#: Costs 69 s more than resolution 10, once, per strain margin — a strain
#: margin reuses the retained primary solve and adds only this one.
STRAIN_ALTERNATE_RESOLUTION = 16

#: The resolution `sweep_document` meshes at, mirrored here so the elongation
#: check describes the mesh the sweep actually used. `harness.DEFAULT_RESOLUTION`
#: is the source; a test pins the two equal.
DEFAULT_SWEEP_RESOLUTION = 8

#: Pressures the chamber is solved at to measure `dV/dP`, as fractions of the
#: requested target.
#:
#: **Sampled low, deliberately.** `pneumatic.cavity_compliance` documents that
#: compliance is flat to 1.5% from 1 to 5 kPa on a hollow sphere and then
#: **2.7x larger at 20 kPa**, where the chamber has nearly doubled. Sampling at
#: the target itself would measure the stiffening curve rather than the
#: chamber, and would do it while reporting a tidy single slope.
#:
#: Two points rather than one because `ComplianceReport.linear` needs at least
#: two slopes to test the plateau at all — with one sample it returns False and
#: the number is marked unverified, which is correct but useless.
COMPLIANCE_SAMPLE_FRACTIONS = (0.25, 0.5)

ANALYSIS_KINDS = ("parameter_sweep", "material_table", "strain_margin",
                  "chamber_fill", "convergence", "curl_curve", "inverse_design",
                  "interface_strain", "material_fit", "rod", "load_sensitivity",
                  "mass_properties", "fraction_sensitivity", "buoyancy",
                  "ballast_trim", "depth_envelope", "waterline",
                  "level_trim", "cavity_load")

#: The pair of grids used for the mass estimate and its observed sensitivity
#: to resolution. Their difference is retained as evidence, not as a total
#: uncertainty bound: both grids can miss the same feature. Neither grid
#: agreement nor a clear sampled shell independently verifies accuracy.
MASS_RESOLUTIONS = (64, 96)

#: Historical relative-gap threshold, shared with
#: `sim/convergence.CONVERGED_CHANGE`. For mass readouts this only labels the
#: sampled volume-grid agreement; it does not certify the estimate or bound
#: integration, geometry, material-density or physical error.
MASS_CONVERGED_CHANGE = 0.02


async def _analysis_with_defaults(websocket: WebSocket, record: ProjectRecord, msg: dict) -> None:
    """Apply saved environmental defaults without replacing explicit overrides."""
    params = dict(msg.get("params") or {})
    defaults = {}
    kind = msg.get("kind")
    if kind in {"buoyancy", "ballast_trim", "depth_envelope", "waterline", "level_trim", "cavity_load"}:
        brief = record.document.brief
        if "water" not in params and "water_density_kg_m3" not in params and brief["water"] is not None:
            defaults["water"] = params["water"] = brief["water"]
        if kind in {"depth_envelope", "cavity_load"} and "depth_m" not in params and brief["depth_m"] is not None:
            defaults["depth_m"] = params["depth_m"] = brief["depth_m"]
    note = ("Saved design brief supplied analysis defaults: "
            + ", ".join(f"{key}={value!r}" for key, value in defaults.items()) + ".") if defaults else ""

    class AnalysisSocket:
        async def send_json(self, payload):
            if payload.get("type") == "analysis" and defaults:
                payload = {**payload, "input_defaults": defaults,
                           "notes": [*payload.get("notes", []), note]}
            await websocket.send_json(payload)

    previous = getattr(record, "_brief_defaults_note", "")
    record._brief_defaults_note = note
    try:
        await _run_analysis(AnalysisSocket(), record, {**msg, "params": params})
    finally:
        record._brief_defaults_note = previous


async def _run_analysis(websocket: WebSocket, record: ProjectRecord, msg: dict) -> None:
    """One transport for every analysis: `run_analysis` in, `analysis` out.

    `certifiable` is the field the UI keys on, and it is deliberately *not*
    the same as "the solve finished". A sweep whose trend does not clear its
    own discretisation noise ran perfectly and means nothing; rendering that
    as an answer is the failure this whole reporting layer exists to prevent.

    **NEVER SILENTLY MIRROR THE DOCUMENT'S SIGN.** An `AppliedPressure` may be
    negative -- `sim/xpbd.py`, `sim/tier2.py` and `sim/p2.py` all apply it as a
    signed linear traction, so a chamber held below ambient is a load this
    project already solves, and nothing upstream rejects one. Three handlers
    took `abs()` of it or overwrote it, and each reported the inflated mirror of
    the user's part as though it were the part: #230 (`_run_depth_envelope`),
    #234 (`_run_chamber_fill`), #236 (`_run_curl_curve`, still open).

    The convention, set by those three and recorded here rather than in a
    design question nobody would reach: a handler either answers the signed
    question honestly, as `depth_envelope` does with `load_doubling_depth`, or
    REFUSES BY NAME and says what the other problem is. It never takes the
    magnitude and answers a question the user did not ask.
    """
    kind = msg.get("kind")
    request_id = msg.get("request_id")
    if kind not in ANALYSIS_KINDS:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"unknown analysis kind {kind!r}; expected one of {list(ANALYSIS_KINDS)}",
        })
        return

    params = msg.get("params") or {}
    if kind == "material_table":
        await _run_material_table(websocket, record, params, request_id)
        return
    if kind == "strain_margin":
        await _run_strain_margin(websocket, record, params, request_id)
        return
    if kind == "chamber_fill":
        await _run_chamber_fill(websocket, record, params, request_id)
        return
    if kind == "convergence":
        await _run_convergence(websocket, record, params, request_id)
        return
    if kind == "curl_curve":
        await _run_curl_curve(websocket, record, params, request_id)
        return
    if kind == "inverse_design":
        await _run_inverse_design(websocket, record, params, request_id)
        return
    if kind == "interface_strain":
        await _run_interface_strain(websocket, record, params, request_id)
        return
    if kind == "material_fit":
        await _run_material_fit(websocket, record, params, request_id)
        return
    if kind == "rod":
        await _run_rod(websocket, record, params, request_id)
        return
    if kind == "load_sensitivity":
        await _run_load_sensitivity(websocket, record, params, request_id)
        return
    if kind == "fraction_sensitivity":
        await _run_fraction_sensitivity(websocket, record, params, request_id)
        return
    if kind == "mass_properties":
        await _run_mass_properties(websocket, record, params, request_id)
        return
    if kind == "buoyancy":
        await _run_buoyancy(websocket, record, params, request_id)
        return
    if kind == "ballast_trim":
        await _run_ballast_trim(websocket, record, params, request_id)
        return
    if kind == "depth_envelope":
        await _run_depth_envelope(websocket, record, params, request_id)
        return
    if kind == "waterline":
        await _run_waterline(websocket, record, params, request_id)
        return
    if kind == "level_trim":
        await _run_level_trim(websocket, record, params, request_id)
        return
    if kind == "cavity_load":
        await _run_cavity_load(websocket, record, params, request_id)
        return

    node_id = params["node_id"]
    parameter = params["parameter"]
    values = [float(v) for v in params["values"]]

    from ..report import TIER_ENVELOPES, sweep_elongation_note, sweep_quantities
    from ..sim.harness import sweep_cell_elongations, sweep_document

    total = 2 * len(values)          # primary and alternate resolution
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    # Progress arrives from the worker thread, so it is scheduled onto this
    # loop rather than awaited there — the same pattern the animation uses.
    loop = asyncio.get_running_loop()

    def report(done: int, count: int) -> None:
        asyncio.run_coroutine_threadsafe(
            websocket.send_json({"type": "analysis_progress",
                                 "request_id": request_id,
                                 "done": done, "total": count}), loop)

    # `component` sweeps one entry of a vector parameter — section thickness
    # is `size[0]` on a Box. An integer rather than the harness's `apply`
    # callable, because a callable cannot cross a wire, and without it the
    # sweep this project checks against beam theory was unreachable from the
    # app.
    component = params.get("component")
    response = params.get("response", "peak_displacement")
    sweep, solver_notes = await _run_in_worker(
        _capturing_solver_notes,
        sweep_document, record.document, node_id, parameter, values,
        response=response,
        quality=params.get("quality", DEFAULT_QUALITY),
        component=None if component is None else int(component),
        on_progress=report,
    )

    envelope = TIER_ENVELOPES["tier1" if params.get("quality", DEFAULT_QUALITY)
                              in ("preview", "accurate") else "tier2"]
    built = sweep_quantities(sweep)
    quantities = [q.to_dict() for q in built]

    notes = list(sweep.notes) if hasattr(sweep, "notes") else []
    if not sweep.trustworthy:
        notes.append(
            "The trend does not clear this sweep's own discretisation noise, so "
            "the exponent is not reportable as a result. It is not that the "
            "solve failed — it ran and returned numbers; they just do not "
            "separate a design trend from a meshing one."
        )
    notes.append(
        "A swept exponent moves ~0.20 with the material on identical geometry, "
        "which it should not — quote it against the material it was measured on."
    )

    # Whether the tier's band describes this sweep. Measured per sample rather
    # than once, because the whole point is that elongation *varies* with the
    # swept parameter and so does not cancel from the slope. Meshing without
    # solving, which is cheap beside the 2N solves already done.
    try:
        elongations = await _run_in_worker(
            sweep_cell_elongations, record.document, node_id, parameter, values,
            resolution=DEFAULT_SWEEP_RESOLUTION,
            component=None if component is None else int(component),
        )
    except Exception:  # noqa: BLE001 — the sweep's numbers stand without this
        elongations = []
    varying = sweep_elongation_note(elongations)
    if varying:
        notes.append(varying)

    # Last, and deliberately: the analysis's own notes are about the result,
    # these are about how it was computed. They go into the retained report
    # too, so an exported page carries them — a caveat that exists only on
    # screen is the thing `Report` was built to stop.
    notes.extend(solver_notes)

    _retain_report(record, f"Parameter sweep: {parameter}",
                   "tier1" if params.get("quality", DEFAULT_QUALITY)
                   in ("preview", "accurate") else "tier2", built, notes,
                   figures=_sweep_figures(parameter, response, sweep),
                   kind="parameter_sweep")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": kind,
        "quantities": quantities,
        # Both traces, so the gap between them — which *is* the noise floor —
        # is visible rather than collapsed into a single flag.
        "series": [
            {"name": f"{parameter} (primary)", "xs": [float(v) for v in sweep.values],
             "ys": [float(v) for v in sweep.responses]},
            *([{"name": f"{parameter} (alternate resolution)",
                "xs": [float(v) for v in sweep.values],
                "ys": [float(v) for v in sweep.alternate]}]
              if sweep.alternate is not None else []),
        ],
        "overlays": [],
        "envelope": envelope.to_dict(),
        "certifiable": bool(sweep.trustworthy),
        "notes": notes,
        # What is exportable right now, newest last. One slot per kind, so a
        # sweep is still there after a strain margin runs.
        "retained": list(record.reports),
    })


def _sweep_figures(parameter: str, response: str, sweep) -> list:
    """The sweep's traces as one chart, both resolutions on one scale.

    Drawn as a single figure rather than two, and that is the whole reason
    this exists. The alternate trace is the same response at a different mesh
    resolution, so the vertical gap between the curves *is* the sweep's noise
    floor — the quantity `trustworthy` is a boolean summary of. Two charts,
    each scaled to its own data, would draw that gap as zero: the pair would
    agree beautifully and the disagreement would be gone from the page that
    exists to carry it. `line_chart(overlay=...)` shares one range across both
    series for exactly this.

    Returns `[]` rather than raising when there is nothing plottable — a
    one-point sweep, or a single-resolution one. A missing figure is a report
    without a picture; an exception here would be a report that cannot be
    exported at all, and the numbers are the part that must survive.
    """
    from ..report import line_chart

    values = [float(v) for v in sweep.values]
    if len(values) < 2:
        return []
    alternate = (None if sweep.alternate is None
                 else [float(v) for v in sweep.alternate])
    caption = f"{response} against {parameter}"
    if alternate is not None:
        caption += " (dashed: alternate mesh resolution; the gap is the noise floor)"
    try:
        svg = line_chart(
            values, [float(v) for v in sweep.responses],
            caption=caption, x_label=parameter, y_label=response,
            overlay=alternate, overlay_label="alternate resolution",
            # Log-log, because the number this analysis reports is a log-log
            # slope. On linear axes the two resolutions' constant *relative*
            # disagreement is drawn proportional to the response — measured on
            # an x**-2.5 sweep, a flat 2% renders as 0.30 px at one end and
            # 3.70 px at the other, so the picture says the noise floor grows
            # with the response. It does not. Falls back to linear if any
            # value is non-positive.
            log_axes=True,
        )
    except ValueError:
        return []
    return [(caption, svg)]


def _retain_report(record: ProjectRecord, title: str, tier: str, quantities, notes,
                   figures=None, kind: str = None) -> None:
    """Keep the analysis as a `Report`, so it can leave the screen intact.

    Stored per `kind` as well as in `last_report`. One slot total meant a
    sweep followed by a strain margin left only the strain margin exportable,
    and the two answer different questions — "how does the response scale with
    this parameter" and "how close to breaking is it" — so neither is a
    replacement for the other.

    Built from the live `Quantity` objects rather than from the JSON that was
    sent. Rebuilding them from a wire payload would skip
    `Quantity.__post_init__` — the thing that enforces "no number without a
    basis" — and the export would become the one path where that guarantee
    did not hold.

    `Report.__post_init__` refuses a tier that is not in `TIER_ENVELOPES`, so
    an analysis must state its accuracy basis and limits, including when no
    accuracy band has been established. That is why `tier` is explicit.
    """
    from ..report import Report

    if kind not in ANALYSIS_KINDS:
        raise ValueError(
            f"cannot retain a report under kind {kind!r}; expected one of "
            f"{', '.join(ANALYSIS_KINDS)}. The kind is what the export route "
            "asks for, so an unkeyed report would be retained and unreachable."
        )

    diagnostics = current_mesh_diagnostics()
    quantities, notes = list(quantities), list(notes)
    notes.extend(note for note in scope_notes(diagnostics) if note not in notes)
    if diagnostics and diagnostics["any_components_removed"]:
        quantities = [replace(quantity, trustworthy=False,
                              basis=quantity.basis + "; automatic component filtering limits this result to retained mesh geometry")
                      for quantity in quantities]
    report = Report(title=title, tier=tier,
                    quantities=quantities, notes=notes,
                    figures=list(figures or []),
                    provenance={"project_id": record.id, "revision_id": record.revision_id})
    if kind == "material_fit":
        # The raw-array legacy fit describes data, not the current geometry.
        # Durable batch fits use their separate immutable catalog records.
        report.provenance = {"project_id": record.id, "scope": "material_data"}
    if getattr(record, "_brief_defaults_note", ""):
        report.notes.append(record._brief_defaults_note)
    # Re-insert so dict order is recency, which is what `last_report` means.
    record.reports.pop(kind, None)
    record.reports[kind] = report
    record.last_report = report


def _resolve_materials(record, names):
    """Resolve presets, legacy names and reviewed immutable fit identities.

    Returns `(materials, notes, untrusted)`, where `untrusted` maps a failing
    fitted material's name to the reason it failed.

    `compare_materials` and `compare_animated` already accept `Material`
    objects alongside preset keys -- `preset(m) if isinstance(m, str) else m` --
    so this is a lookup, not a new resolution mechanism.

    This comparison path is currently the only fitted-material consumer.
    `MaterialAssign` still resolves presets. Durable catalog references use
    fit:<UUID>, retain dataset/options identity, require explicit density and
    Poisson ratio, and remain physically unverified after acknowledgement.
    Imported laws require a local refit before use here.
    """
    # `untrusted` maps name -> why, not just the names. The reason is computed
    # here anyway for the note below, and the consumer that marks a ratio
    # unverified has to say WHY on the quantity or the export renders a failed
    # row under a basis arguing the number is sound.
    resolved, notes, used, untrusted = [], [], [], {}
    for name in names:
        if isinstance(name, str) and name.startswith("fit:"):
            from ..materials.batches import find
            from ..materials.model import Material
            fit = find(record.material_catalog, "fits", name[4:])
            if fit["origin"] != "local":
                raise ValueError("imported fits must be refitted locally before material comparison")
            if fit["id"] not in record.material_catalog["reviewed_fit_ids"]:
                raise ValueError("review and acknowledge the material fit before comparison")
            options = fit["options"]
            if options["nu"] is None or options["rho_kg_m3"] is None or fit["youngs_modulus_pa"] <= 0:
                raise ValueError("comparison needs explicit Poisson ratio, density and a positive fitted modulus")
            batch = find(record.material_catalog, "batches", fit["batch_revision_id"])
            resolved.append(Material(name=name, E=fit["youngs_modulus_pa"], nu=options["nu"],
                                     rho=options["rho_kg_m3"], model=options["model"],
                                     coeffs=dict(fit["coefficients"])))
            untrusted[name] = "has no held-out or physical validation; acknowledgement does not establish material validity"
            notes.append(f"Fit {fit['name']} ({fit['id']}) uses batch revision {batch['id']} "
                         f"(declared source: {batch['source']['provenance']}; data hash {fit['dataset_hash']}). "
                         f"Fitted modes/ranges: {fit['stretch_ranges']}. Density and Poisson ratio are explicit user inputs. "
                         "Training residuals and conditional coefficient covariance are diagnostics, not physical validation. "
                         f"Numerical fit checks passed: {fit['diagnostics']['numerical_checks_passed']}.")
            continue
        fitted = record.fitted_materials.get(name)
        if fitted is None:
            resolved.append(name)
            continue
        resolved.append(fitted.material)
        used.append(name)
        if not fitted.trustworthy:
            # The reason, not an assumed one. This asserted the residual
            # explanation for every failure, so a law that failed on stretch
            # range or restart consensus was told its residual was too high --
            # quoting a number plainly inside the limit it was said to exceed.
            because = (fitted.failure_reason
                       or (f"relative residual {fitted.relative_residual:.4g}" if fitted.relative_residual is not None
                           else "no fit qualification was supplied"))
            untrusted[name] = f"was persisted despite failing its own fit checks: {because}"
            notes.append(
                f"`{name}` was persisted despite failing its own fit checks: "
                f"{because}. A ranking against it ranks against a curve that is "
                "not the material's, so this analysis cannot be certified while "
                "it is in the set.")
        if fitted.uncovered:
            notes.append(
                f"`{name}` is a fitted law, and it was not fitted to "
                f"{', '.join(fitted.uncovered)}. A law reproduces the modes it "
                "saw far better than the ones it did not -- uniaxial-only Yeoh "
                "reproduces uniaxial to 1.7% and equibiaxial to 16.2%, and a "
                "pressurised chamber wall is equibiaxial.")
    if used:
        notes.insert(0, (
            f"Solved with fitted material(s): {', '.join(used)}. These carry "
            "their measured curve rather than a datasheet modulus."))
    return resolved, notes, untrusted


async def _run_material_table(websocket, record, params: dict, request_id) -> None:
    """The same part in several materials, on one shared mesh.

    Quantitative where an absolute deflection is not, and for a specific
    reason: one mesh and one Poisson ratio mean the tier's systematic error is
    common to every solve and divides out of the ratio. That is also why
    `compare_materials` refuses `quality="preview"` with more than one
    material — preview reaches *self-inconsistent* fractions of closed form
    (0.55 and 0.88 for two silicones where accurate gives 0.50 and 0.56), and
    an error that varies with stiffness is exactly what a ranking cannot have.
    The refusal is left to raise: `_start_job` reports it, and softening it
    here would be re-adding the trap one layer up.
    """
    from ..report import TIER_ENVELOPES, comparison_quantities
    from ..sim.compare import compare_materials

    if record.document.is_empty:
        await websocket.send_json({"type": "error", "request_id": request_id,
                                   "message": "nothing to compare"})
        return

    requested = list(params.get("materials") or DEFAULT_COMPARE_MATERIALS)
    materials, fitted_notes, untrusted = _resolve_materials(record, requested)
    field = record.document.compile()
    bcs = record.document.boundary_conditions()
    total = len(materials)
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    comparison, solver_notes = await _run_in_worker(
        _capturing_solver_notes,
        compare_materials, field, bcs, materials,
        int(params.get("resolution", COMPARE_RESOLUTION)),
        "accurate",                       # the guard above, not a default
        int(params.get("max_steps", 60)),
    )

    # `untrusted` travels with the materials rather than on them — see
    # comparison_quantities. Passing it here is what stops the ratio row
    # shipping unmarked while this same message says certifiable=False.
    built = comparison_quantities(comparison, untrusted=untrusted)
    quantities = [q.to_dict() for q in built]
    unconverged = [r.material.name for r in comparison.results if not r.converged]
    notes = list(fitted_notes) + [
        "One shared mesh and one Poisson ratio across every material, so the "
        "tier's systematic error is common to all of them and cancels in the "
        "ratio. The absolute deflections are marked unverified for that same "
        "reason — the ratio is the result, not the millimetres.",
    ]
    if unconverged:
        notes.append(
            f"{len(unconverged)} of {len(comparison.results)} solves did not "
            f"converge ({', '.join(unconverged)}). A ratio against an "
            "unfinished number is not a ranking."
        )

    notes.extend(solver_notes)

    _retain_report(record, "Material comparison", "tier1", built, notes,
                   kind="material_table")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "material_table",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        # An untrustworthy fitted material in the set poisons the ranking: the
        # law does not follow the data it was fitted to, so the column is not
        # that material's behaviour. Converging says nothing about it.
        "certifiable": not unconverged and not untrusted,
        "notes": notes,
        "retained": list(record.reports),
    })


#: Strain a solve must reach before a margin means anything, as a fraction.
#:
#: Below this the peak is a handful of near-rigid elements and the margin is
#: ~100% of whatever elongation-at-break is passed — a reassuring number that
#: says only "this part barely moved". Set well under any real design case:
#: the seed cantilever reaches ~0.02 and a bending finger far more.
MIN_REPORTABLE_STRAIN = 1e-4


async def _run_strain_margin(websocket, record, params: dict, request_id) -> None:
    """How close the part is to tearing, and where.

    Uses the retained solve rather than re-solving — that is what C4 kept it
    for; `strain_report` needs `mesh.tets`, which never goes on the wire.

    A *second* solve at a different resolution is still run, because
    `magnitude_trustworthy` is False without one and rightly so: the peak is a
    single-element extremum sitting wherever the geometry is sharpest, and it
    is the statistic least entitled to be believed on one mesh. The location
    and the load-scaling hold up without it; the magnitude does not.
    """
    from ..report import TIER_ENVELOPES, elongation_note, strain_quantities
    from ..sim.strain import strain_report
    from ..sim.tetmesh import cell_elongation

    snapshot = record.last_solve
    if snapshot is not None:
        observe_mesh(snapshot.mesh)
    if snapshot is None:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "solve first — a strain margin is computed from a solved "
                       "configuration, and nothing has been solved since the last edit",
        })
        return

    total = 1
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def alternate_peak() -> float:
        field = record.document.compile()
        mesh = tetrahedralize(
            field,
            resolution=int(params.get("alternate_resolution",
                                      STRAIN_ALTERNATE_RESOLUTION)))
        solver = XPBDSolver(mesh, record.document.boundary_conditions(),
                            quality=snapshot.quality)
        solver.field = field
        result = solver.solve_to_rest(max_steps=int(params.get("max_steps", 60)))
        return float(strain_report(mesh.vertices, mesh.tets, result.positions).peak)

    other, solver_notes = await _run_in_worker(_capturing_solver_notes, alternate_peak)
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    report = strain_report(snapshot.mesh.vertices, snapshot.mesh.tets,
                           snapshot.result.positions, alternate_peak=other)
    built = strain_quantities(report)
    quantities = [q.to_dict() for q in built]

    notes = [
        "Peak location and peak magnitude are reported separately and carry "
        "different marks. The location holds across mesh resolutions; the "
        "magnitude is one element's value and needs the second resolution "
        "that was run here before it may be quoted at all.",
    ]
    # Whether the tier's published band describes this solve at all. Taken
    # from the mesh that was actually solved, not from the resolution asked
    # for — `min_cells` can stretch the cells regardless of what was
    # requested, and the envelope is characterised on near-cubic ones.
    outside = elongation_note(cell_elongation(snapshot.mesh.vertices))
    if outside:
        notes.append(outside)
    # Which material the peak actually sits in. A margin is the peak divided
    # by *that* material's break strain, so quoting one material's figure
    # against another's part is a confident wrong answer — and the panel
    # offers a list of materials with no idea what the part is made of.
    field = record.document.compile()
    at_peak, weight = (None, 0.0)
    if getattr(field, "material", None) is not None:
        at_peak, weight = field.material.dominant_at(report.location)

    if at_peak is not None:
        notes.append(
            f"The peak sits in {at_peak.name} ({weight:.0%} of the volume "
            f"fraction there)."
            + ("" if at_peak.elongation_at_break is not None else
               " This project has no citable elongation at break for it, so a "
               "margin against any figure is the caller's assertion, not a "
               "datasheet's.")
        )
    elif getattr(field, "material", None) is not None:
        notes.append(
            f"The peak sits in a graded region, no single material holding "
            f"more than {weight:.0%} of the volume fraction there. Elongation "
            "at break does not interpolate — a 50/50 blend of a silicone that "
            "breaks at 900% and a plastic that breaks at 6% does not break at "
            "453% — so no margin is quoted against a blended figure."
        )

    break_strain = params.get("elongation_at_break")
    if break_strain is not None and float(break_strain) <= 0:
        raise ValueError(
            "elongation_at_break must be positive and a fraction — 9.0 for "
            "900%, not 900. A percentage here divides the peak by 100x too "
            "much and reports every part as ~100% safe."
        )
    if break_strain is not None and at_peak is not None:
        own = at_peak.elongation_at_break
        if own is not None and abs(float(break_strain) - own) > 1e-9:
            raise ValueError(
                f"the peak strain sits in {at_peak.name}, whose elongation at "
                f"break is {own:.2f} ({own * 100:.0f}%), but {float(break_strain):.2f} "
                "was requested. A margin is the peak divided by the break "
                "strain of the material it is *in*; using another's is a "
                "confident wrong answer about whether the part survives."
            )
    if break_strain:
        margin = report.margin_to(float(break_strain))
        notes.append(
            f"Margin to break: {margin:.1%} of the way from the measured peak "
            f"to an elongation at break of {float(break_strain):.1%}. That "
            "margin inherits the peak's own trust: it is the peak divided by a "
            "datasheet figure, not an independent measurement."
        )
    else:
        notes.append(
            "No margin: none was requested. `elongation_at_break` is a "
            "datasheet figure this project has for two materials only, and a "
            "margin against a guessed one would be confident and made up."
        )
    if report.peak < MIN_REPORTABLE_STRAIN:
        notes.append(
            f"Peak strain is {report.peak:.2e}, below MIN_REPORTABLE_STRAIN "
            f"({MIN_REPORTABLE_STRAIN:.0e}). A margin computed from it would "
            "read as near-100% safe while saying only that the part barely moved."
        )

    notes.extend(solver_notes)

    _retain_report(record, "Strain margin", "tier1", built, notes,
                   kind="strain_margin")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "strain_margin",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        # The magnitude gates certifiability; the location is always sound and
        # is marked so on its own quantity.
        "certifiable": bool(report.magnitude_trustworthy)
                       and report.peak >= MIN_REPORTABLE_STRAIN,
        "notes": notes,
        "retained": list(record.reports),
    })


#: `pneumatic` is SI and the rest of this project is millimetres and kPa. Its
#: own docstring says that is where the errors live: a chamber volume handed
#: over in mm^3 is wrong by 10^9 and still returns a plausible-looking number
#: of seconds. These exist so the conversion is one named thing a test can
#: check, rather than a literal scattered through the adapter.
MM_TO_M = 1e-3
MM3_TO_M3 = 1e-9
KPA_TO_PA = 1e3
#: A pump rated in litres per minute, as free air at ambient, to m^3/s.
LPM_TO_M3_PER_S = 1.0 / 60000.0


async def _run_chamber_fill(websocket, record, params: dict, request_id) -> None:
    """How fast the part actually inflates, and which part of the plumbing decides.

    `sim/pneumatic.py` has had the whole model since it was written -- tube
    resistance, the choked-flow limit, gas compressibility, soft-chamber
    capacitance, fill and vent timing, a Reynolds regime estimator -- and none
    of it has ever been reachable from the app. This is the transport, not new
    physics.

    **The chamber's compliance comes from the solver, not from the caller.**
    That is the difference between this and a spreadsheet. `dV_dP` defaults to
    zero in `fill_report`, which treats the chamber as rigid and under-predicts
    the fill of anything soft -- by 2.7x for a chamber that doubles at 60 kPa.
    So the part is solved at low pressures and the cavity volume differenced,
    which is what `cavity_compliance` exists for.

    **It refuses a chamber authored below ambient rather than mirroring it.**
    A fill and an evacuation are different problems -- one driven by a source
    above the chamber, the other by a vacuum pump below it with at most one
    atmosphere available -- and `fill_report` refuses a non-positive target for
    that reason. Taking `abs()` to get past that refusal is what this route did
    until #234, and what `_run_depth_envelope` did until #230.

    **This reports a comparison, not a datasheet.** `cavity_compliance` ends
    with "use it to compare chambers, not to quote an absolute fill time", and
    that is not modesty: PROBLEMS.md C2 records Tier 1 at 0.09-0.13 of closed
    form under pressure, so a compliance measured there inherits an 8-11x
    under-prediction. `certifiable` is therefore False on Tier 1 no matter how
    cleanly everything converges, and the note says why.
    """
    from ..report import (MAX_COMPLIANCE_SPREAD, TIER_ENVELOPES,
                          compliance_quantities, elongation_note,
                          fill_quantities, vent_quantities)
    from ..sim.boundary import AppliedPressure
    from ..sim.pneumatic import cavity_compliance, fill_report, vent_report
    from ..sim.tetmesh import cavity_volume, cell_elongation

    bcs = record.document.boundary_conditions()
    pressures = [bc for bc in bcs if isinstance(bc, AppliedPressure)]
    if not pressures:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "no pressure boundary condition -- a fill time is the time "
                       "to pressurise a cavity, so there has to be one. Add an "
                       "AppliedPressure to the part first.",
        })
        return

    # Default the target to what the part is already driven at, so the analysis
    # describes the design on screen rather than a hypothetical one.
    #
    # THE SIGN IS KEPT, and the comment above is why. This read
    # `max(abs(bc.kilopascals) for bc in pressures)` until #234: a part whose
    # only chamber is authored at -20 kPa defaulted to +20 and got a fill time
    # for the OPPOSITE operation, and a mixed part at (-50, +20) defaulted to
    # 50, a pressure no chamber on it is driven at. The `<= 0` guard below was
    # written to catch exactly that and could not fire for any part with a
    # nonzero chamber, because `abs()` ran one line above it. (It did still
    # fire for a part authored entirely at 0.0 kPa, which `max(abs(...))`
    # leaves at zero -- the one case the magnitude could not disguise.)
    #
    # Largest MAGNITUDE, signed. On a tie the negative one wins, because that
    # routes to the refusal that explains rather than to an answer that looks
    # fine -- `min` on `(-abs, value)` picks the smaller value when the
    # magnitudes match.
    default_bc = min(pressures, key=lambda bc: (-abs(float(bc.kilopascals)),
                                                float(bc.kilopascals)))
    target_kpa = float(params.get("target_pressure", default_bc.kilopascals))
    if target_kpa <= 0:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"this route measures a FILL and the target is "
                       f"{target_kpa:g} kPa gauge. A chamber at or below its "
                       "surroundings is being EVACUATED, not filled, and that "
                       "is a different problem with a different answer: a fill "
                       "is driven by a source above the chamber, an evacuation "
                       "by a vacuum pump below it, with at most one atmosphere "
                       "of driving difference available. `vent_report` is not "
                       "that answer either -- it models self-driven blowdown to "
                       "ambient with no pump term at all. Sizing a vacuum "
                       "source is not built; ask for a positive target, or use "
                       "`depth_envelope`, which reports a suction chamber in "
                       "its own terms.",
        })
        return

    # AND THE COMPLIANCE HALF, which survives a positive target. `volume_at`
    # below sets EVERY `AppliedPressure` to the sample value, so on a part with
    # a chamber authored negative it measures dV/dP by INFLATING a chamber the
    # document evacuates -- the same mirror as the default, reached by an
    # explicit `target_pressure` instead. Refused by name rather than measured
    # on a part that is not the one on screen.
    evacuated = [bc for bc in pressures if float(bc.kilopascals) < 0.0]
    if evacuated:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"this part has {len(evacuated)} chamber(s) authored "
                       f"below ambient, the first at "
                       f"{float(evacuated[0].kilopascals):g} kPa gauge. "
                       "Measuring compliance means holding every chamber at the "
                       "sample pressure, which would drive that one positive -- "
                       "so the dV/dP would belong to a part inflated where "
                       "yours is evacuated. The number would be real and about "
                       "the wrong part.",
        })
        return

    tube_length_mm = float(params.get("tube_length", 2000.0))
    tube_diameter_mm = float(params.get("tube_diameter", 2.0))
    source_kpa = params.get("source_pressure")
    source_lpm = params.get("source_flow")
    resolution = int(params.get("resolution", DEFAULT_SWEEP_RESOLUTION))

    sample_kpa = [target_kpa * f for f in COMPLIANCE_SAMPLE_FRACTIONS]
    total = len(sample_kpa) + 1          # the samples, plus the zero reference
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    loop = asyncio.get_running_loop()
    done = 0

    def progress() -> None:
        nonlocal done
        done += 1
        asyncio.run_coroutine_threadsafe(
            websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                                 "done": done, "total": total}), loop)

    elongations: list = []

    def measure():
        field = record.document.compile()
        mesh = tetrahedralize(field, resolution=resolution)
        elongations.append(cell_elongation(mesh.vertices))

        def volume_at(kilopascals: float) -> float:
            """Cavity volume in mm^3 with every chamber held at `kilopascals`.

            Every `AppliedPressure` is set to that value rather than scaled,
            because compliance is measured at chosen pressures and a scale
            factor would only reach them when the document happened to start at
            the right one. Supports and gravity are untouched -- a support is
            not a load, and scaling gravity with pressure would fold the part's
            own weight into its compliance.

            Setting every chamber equal is the single-supply assumption, which
            is stated in the notes rather than hidden here.
            """
            driven = [replace(bc, kilopascals=kilopascals)
                      if isinstance(bc, AppliedPressure) else bc for bc in bcs]
            solver = XPBDSolver(mesh, driven, quality=DEFAULT_QUALITY)
            solver.field = field
            result = solver.solve_to_rest(max_steps=int(params.get("max_steps", 60)))
            progress()
            return float(cavity_volume(result.positions, mesh.tets))

        return cavity_compliance(volume_at, sample_kpa)

    compliance, solver_notes = await _run_in_worker(_capturing_solver_notes, measure)

    rest_mm3 = compliance.reference_volume
    if rest_mm3 <= 0:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "this part has no enclosed cavity, so there is nothing to "
                       "fill. `cavity_volume` returns 0 for a solid part, which is "
                       "a fact about the part rather than a solver failure.",
        })
        return

    fill = fill_report(
        volume=rest_mm3 * MM3_TO_M3,
        target_gauge_pressure=target_kpa * KPA_TO_PA,
        tube_length=tube_length_mm * MM_TO_M,
        tube_diameter=tube_diameter_mm * MM_TO_M,
        source_gauge_pressure=(float(source_kpa) * KPA_TO_PA
                               if source_kpa is not None else None),
        source_flow=(float(source_lpm) * LPM_TO_M3_PER_S
                     if source_lpm is not None else None),
        dV_dP=compliance.compliance,
    )
    vent = vent_report(
        volume=rest_mm3 * MM3_TO_M3,
        starting_gauge_pressure=target_kpa * KPA_TO_PA,
        tube_length=tube_length_mm * MM_TO_M,
        tube_diameter=tube_diameter_mm * MM_TO_M,
        dV_dP=compliance.compliance,
    )

    built = (fill_quantities(fill) + vent_quantities(vent)
             + compliance_quantities(compliance))
    quantities = [q.to_dict() for q in built]

    lo, hi = fill.bounds
    notes = [
        f"Fill is limited by the {fill.dominant}. The two bottlenecks are not "
        f"independent -- a source at its flow limit is also pushing through the "
        f"tube -- so the true fill sits between {1000 * lo:.0f} and "
        f"{1000 * hi:.0f} ms rather than at either end.",
        "Vent has no pump and is resistance-limited, so the tube that barely "
        "matters for the fill is the whole story on the way out. Which half of "
        "the cycle is slower is a property of the pump, not of the part.",
    ]
    if len(pressures) > 1:
        notes.append(
            f"This part has {len(pressures)} pressure boundary conditions and "
            "they were all held at the same value, which is the assumption that "
            "they share one supply. Chambers on separate supplies fill "
            "independently and this figure does not describe them.")
    if source_lpm is None:
        notes.append(
            "No source flow given, so only the tube term was computed and the "
            "binding term is unknown. Measured on this project's own chamber the "
            "source binds by roughly an order of magnitude, so a tube-only "
            "figure is likely to be the smaller half of the answer.")
    if not compliance.linear:
        notes.append(
            f"dV/dP is not flat across the sampled pressures -- spread "
            f"{compliance.spread:.1%} against a {MAX_COMPLIANCE_SPREAD:.0%} "
            "limit -- so it is an average over a stiffening curve and belongs to "
            "no pressure in particular. Sample lower.")
    if not fill.laminar:
        notes.append(
            f"Flow is turbulent at Re {fill.reynolds:.0f}. Hagen-Poiseuille gives "
            "the resistance only below Re 2300, so the RC model does not apply "
            "and the time above is not a bound on anything.")
    if fill.choked:
        notes.append(
            "Flow through the restriction is choked, so mass flow has stopped "
            "depending on downstream pressure entirely. The RC model assumes "
            "flow proportional to dP and therefore over-predicts early flow, "
            "making this fill look faster than it is.")
    outside = elongation_note(max(elongations) if elongations else 0.0)
    if outside:
        notes.append(outside)
    notes.append(
        "Compliance was measured on Tier 1, whose pressure response is recorded "
        "at 0.09-0.13 of closed form -- an 8-11x under-prediction. Halving the "
        "modulus multiplies the measured compliance by 1.58 where exact scaling "
        "requires 2.0. Use these times to compare two chambers, not to size a "
        "pump against an absolute figure.")
    notes.extend(solver_notes)

    _retain_report(record, "Chamber fill", "tier1", built, notes, kind="chamber_fill")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "chamber_fill",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        # Never True on Tier 1. The model can be perfectly well-posed -- laminar,
        # unchoked, a clean plateau -- and still rest on a compliance measured by
        # a tier that under-predicts pressure response by 8-11x. Certifying it
        # would be the exact failure `report.py` exists to prevent.
        "certifiable": False,
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_depth_envelope(websocket, record, params: dict, request_id) -> None:
    """What the water takes back, and the depth at which it has taken all of it.

    **The gap this closes is an answer the tool currently gets wrong by
    omission.** `sim/pneumatic.py` is gauge-referenced to ATMOSPHERE
    throughout -- its docstring says "a source above about 90 kPa gauge starts
    choked when filling from atmosphere", its API takes `target_gauge_pressure`
    and `source_gauge_pressure`, and it has an `ambient` parameter that
    `_run_chamber_fill` has never passed. Nothing in that path knows about
    depth. So every fill time and valve size the app reports is a DRY-AIR
    figure, and the target morphology is a swimmer (Mary, 2026-09-13).

    Submerged, the surroundings sit at `atmosphere + rho*g*h`, and what drives
    a chamber wall is the difference across it. A chamber specified at 20 kPa
    gauge -- the condition `library/actuators.py` quotes its headline figures
    at, twelve of its lines including `BEST_MEASURED_CURVATURE` -- has nothing
    left at 2.04 m in fresh water.

    **The first analysis whose `certifiable` is COMPUTED from neither a solve
    nor a grid.** The others that key it on something key it on a solver tier or
    on two resolutions agreeing, because a geometric integral has no solver to
    ask whether it converged; two more (`chamber_fill`, `curl_curve`) ship a
    literal False, the second of them because its noise floor was never
    measured. Here there is no integral: `rho*g*h` is closed form in three
    stated numbers. The one assumption that can fail is constant density with
    depth, so that is the whole of the test -- see
    `depth.incompressible_depth_limit`.

    **Both signs of `kilopascals`, and they are opposite questions.** A chamber
    above its surroundings loses load with depth and is eventually cancelled; a
    chamber below them gains load and never is. `sim/xpbd.py`, `sim/tier2.py`
    and `sim/p2.py` all apply an `AppliedPressure` as `forces -= area * P`,
    linear and signed, so a suction chamber is a load this project already
    solves -- and for one cycle this handler took `abs()` of it and reported it
    as its own opposite.

    **It reports pressure, never survival.** Whether a wall crushes needs a
    shell-buckling analysis and a measured modulus, and this project has
    neither. `PRODUCT.md:120` names the related unbuilt item.

    **It does not retrofit `chamber_fill`.** That analysis stays a dry-air
    figure until its own task is done; folding a silent correction into a
    different kind would leave the wrong number on screen under the old name.
    """
    from ..depth import (ATMOSPHERIC_PRESSURE, FRESH_WATER_KG_M3, GRAVITY_M_S2,
                         MAX_DENSITY_DRIFT, SEA_WATER_KG_M3, depth_envelope,
                         hydrostatic_pressure, incompressible_depth_limit)
    from ..report import TIER_ENVELOPES, Quantity
    from ..sim.boundary import AppliedPressure

    bcs = record.document.boundary_conditions()
    pressures = [bc for bc in bcs if isinstance(bc, AppliedPressure)]
    if not pressures:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "no pressure boundary condition -- a depth envelope is "
                       "what a chamber has left to push with once the water has "
                       "taken its share, so there has to be a chamber pressure "
                       "for it to take from. Add an AppliedPressure first.",
        })
        return

    # NO DEFAULT DEPTH, deliberately. Every other parameter here has a defensible
    # default because it is a property of the tool or of water; the depth is a
    # property of the user's design, and inventing one would put a number the
    # tool made up at the top of a report about their part. Zero is accepted and
    # means the surface.
    if params.get("depth_m") is None:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "`depth_m` is required and has no default: how deep the "
                       "part runs is a fact about the design, not about the "
                       "tool, and a made-up depth would head a report about "
                       "your part. Pass 0 for the surface.",
        })
        return
    try:
        depth_m = float(params["depth_m"])
    except (TypeError, ValueError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"`depth_m` must be a number in metres; got "
                       f"{params['depth_m']!r}.",
        })
        return
    if depth_m < 0.0 or not math.isfinite(depth_m):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"`depth_m` is {depth_m}, and a depth above the surface "
                       "is not a depth. Zero is the surface.",
        })
        return

    # TWO WAYS TO SAY IT, AND THE NAMED ONE EXISTS SO THE UI NEED NOT KNOW THE
    # NUMBER. A density literal in the frontend is a second copy of a datasheet
    # constant that lives in `buoyancy.py`, on the far side of a language
    # boundary no test crosses -- so the panel sends "sea" and the server
    # resolves it. `water_density_kg_m3` stays for anything that is neither.
    # THIS ROUTE'S TEXT IS THE ONE `_water_params` NOW CARRIES. It was the
    # superset of the five -- the only one that told a caller what to send
    # instead -- so unifying up cost no route a sentence (#295).
    try:
        density = _water_params(params)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    # DISTINCT pressures, not one per boundary condition. Two chambers driven at
    # the same value have the same envelope, and reporting it twice would read
    # as two findings.
    #
    # THE SIGN IS KEPT. This line took `abs()` for one cycle, under a comment
    # claiming a vacuum chamber's sign "says which way it pulls, not how much
    # pressure the water has to cancel" -- wrong physics, stated confidently,
    # one line above the code it justified. A negative `kilopascals` is a
    # chamber held BELOW its surroundings, and the column does not cancel that
    # load, it adds to it: -20 kPa at 1 m is -29.79 kPa across the wall, where
    # `abs()` reported +10.21 kPa cancelled at 2.04 m. Out by 40 kPa and in the
    # wrong direction, marked certifiable.
    #
    # Sorted ascending on the SIGNED value, so the suction chambers come first
    # and the note about which cancels first can say what it means.
    design_kpa = sorted({float(bc.kilopascals) for bc in pressures
                         if float(bc.kilopascals) != 0.0})
    if not design_kpa:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "every pressure boundary condition on this part is at "
                       "zero kPa, so the chambers sit at their surroundings and "
                       "there is no design pressure for the water to act on. "
                       "Set one and run this again.",
        })
        return
    too_deep = [kpa for kpa in design_kpa
                if kpa * KPA_TO_PA < -ATMOSPHERIC_PRESSURE]
    if too_deep:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"a chamber at {too_deep[0]:g} kPa gauge is a suction "
                       f"deeper than full vacuum -- its absolute pressure would "
                       f"be below zero. A perfect vacuum is "
                       f"{-ATMOSPHERIC_PRESSURE / KPA_TO_PA:.3f} kPa gauge and "
                       "is the floor.",
        })
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": 1})

    column_pa = hydrostatic_pressure(depth_m, density)
    envelopes = [depth_envelope(kpa * KPA_TO_PA, depth_m, density) for kpa in design_kpa]
    limit_m = incompressible_depth_limit(density)
    # One test, and it is a property of the depth rather than of any chamber, so
    # it is the same for all of them. Asserted rather than assumed, because a
    # per-chamber `trustworthy` would silently become a fifteen-way conjunction
    # of the kind #184 is open about.
    sound = all(e.trustworthy for e in envelopes)
    assert sound == (depth_m <= limit_m), (
        "`DepthEnvelope.trustworthy` is a function of depth and density only; "
        "if it has become chamber-dependent this note and the `certifiable` "
        "flag below are both describing something else"
    )

    basis = (f"rho*g*h, closed form: water at {density:g} kg/m^3 and g at "
             f"{GRAVITY_M_S2} m/s^2, both datasheet values -- nothing in this "
             f"project is measured -- with no mesh and no solver in the path")
    built = [
        Quantity(name="ambient pressure at depth (absolute)",
                 value=envelopes[0].ambient_pa / KPA_TO_PA, unit="kPa",
                 basis=f"atmosphere plus the column; {basis}", trustworthy=sound),
        Quantity(name="water column at depth",
                 value=column_pa / KPA_TO_PA, unit="kPa",
                 basis=basis, trustworthy=sound),
    ]
    for kpa, env in zip(design_kpa, envelopes):
        built.append(Quantity(
            name=f"effective gauge at {kpa:g} kPa",
            value=env.effective_gauge_pa / KPA_TO_PA, unit="kPa",
            basis=f"the design gauge less the column, and negative is the "
                  f"answer rather than an error; {basis}",
            trustworthy=sound))
        # TWO NAMES, NOT ONE FIELD WITH A SIGN. `|design| / (rho*g)` is the
        # same arithmetic on both branches and emphatically not the same fact:
        # a pressure chamber has lost all of its load at that depth, a suction
        # chamber has gained an equal one. Printing both under "cancellation
        # depth" is what the repaired defect did.
        if env.suction:
            built.append(Quantity(
                name=f"load-doubling depth at {kpa:g} kPa",
                value=env.load_doubling_depth_m, unit="m",
                basis=f"|design gauge| / (rho*g), the depth at which the column "
                      f"alone matches the design suction, so the wall carries "
                      f"twice its bench load; {basis}",
                trustworthy=sound))
        else:
            built.append(Quantity(
                name=f"cancellation depth at {kpa:g} kPa",
                value=env.cancellation_depth_m, unit="m",
                basis=f"design gauge / (rho*g), the depth at which the effective "
                      f"gauge reaches zero; {basis}",
                trustworthy=sound))
    quantities = [q.to_dict() for q in built]

    notes = []
    for kpa, env in zip(design_kpa, envelopes):
        left = env.effective_gauge_pa / KPA_TO_PA
        if env.suction:
            # NOT the cancelled branch. Letting the sign through on its own
            # would have routed every suction chamber here at every depth
            # including zero, since `cancelled` was a bare `effective <= 0` --
            # telling a user that a chamber which was never being inflated has
            # "nothing left to inflate it with". That never shipped: the old
            # `_check_design` refused a negative design gauge outright, which
            # is what pushed the handler into `abs()` in the first place. It is
            # the trap the fix had to avoid, not a bug it repaired.
            notes.append(
                f"A chamber at {kpa:g} kPa gauge is held BELOW its "
                f"surroundings, and the water does not cancel that load -- it "
                f"adds to it. At {depth_m:g} m the wall carries "
                f"{left:+.2f} kPa, {env.load_factor:.2f}x its bench value, and "
                f"it keeps growing with depth. It reaches twice the bench load "
                f"at {env.load_doubling_depth_m:.2f} m. There is no depth at "
                f"which this chamber is cancelled.")
        elif env.cancelled:
            notes.append(
                f"A chamber at {kpa:g} kPa gauge is fully cancelled at "
                f"{env.cancellation_depth_m:.2f} m in this water, and "
                f"{depth_m:g} m is at or past that: the surroundings hold it at "
                f"{left:+.2f} kPa, so there is nothing left to inflate it with.")
        else:
            notes.append(
                f"A chamber at {kpa:g} kPa gauge keeps {left:.2f} kPa at "
                f"{depth_m:g} m -- {env.fraction_remaining:.0%} of what it has "
                f"on the bench -- and reaches zero at "
                f"{env.cancellation_depth_m:.2f} m.")
    notes.append(
        "What deforms a wall is the pressure difference ACROSS it, and the "
        "solver applies an AppliedPressure as exactly that, with no ambient of "
        "its own. So at depth the number that belongs in the boundary condition "
        "is the effective gauge above, not the design gauge -- the difference "
        "is the whole of this analysis.")
    notes.append(
        "`sim/pneumatic.py` is gauge-referenced to atmosphere throughout, so "
        "every fill time, valve size and air requirement the chamber-fill "
        "analysis reports is a DRY-AIR figure. This analysis does not retrofit "
        "them: that is a defect in `chamber_fill`, and it is filed as its own "
        "task rather than folded into a different kind under the old name.")
    notes.append(
        "This says what pressure the surroundings apply and never whether the "
        "part survives it. Whether a wall crushes is a shell-buckling question "
        "needing a measured modulus, which this project does not have "
        "(Mary, 2026-09-13); PRODUCT.md:120 records the unbuilt item.")
    if len(design_kpa) > 1:
        # "the lowest cancels first" was true only while every design pressure
        # was positive. With the sign kept, the lowest is the deepest SUCTION,
        # which never cancels at all.
        positives = [kpa for kpa in design_kpa if kpa > 0.0]
        order = (f"the smallest positive one, {min(positives):g} kPa, is the "
                 f"first to be cancelled" if positives else
                 "none of them is a pressure the water can cancel")
        notes.append(
            f"This part has {len(pressures)} pressure boundary conditions at "
            f"{len(design_kpa)} distinct pressures, and each is reported "
            "separately. They are independent: the water takes the same column "
            f"off every chamber, so {order}.")
    if not sound:
        notes.append(
            f"At {depth_m:g} m the constant-density assumption behind rho*g*h "
            f"has drifted past {100 * MAX_DENSITY_DRIFT:.1f}% -- water compresses by "
            f"roughly P/K, and the limit for this fluid is {limit_m:.0f} m. The "
            "numbers above are marked unverified for that reason and for no "
            "other; the arithmetic is exact.")

    _retain_report(record, "Depth envelope", "hydrostatic", built, notes,
                   kind="depth_envelope")
    await websocket.send_json({
        "type": "analysis_progress", "request_id": request_id, "done": 1, "total": 1})
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "depth_envelope",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["hydrostatic"].to_dict(),
        # Not a solve and not a grid, so this is not the two-resolution gate the
        # geometric readouts use, and not a tier band either. `sound` is the
        # single documented domain check on rho*g*h; below the depth limit the
        # arithmetic is exact and there is nothing else to certify.
        "certifiable": sound,
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_level_trim(websocket, record, params: dict, request_id) -> None:
    """The ballast that makes the drawn attitude an equilibrium.

    THE HALF `_run_waterline` NAMED AND LEFT OPEN. That route tells the user
    "IT DOES NOT FLOAT LEVEL AS DRAWN ... Every figure above describes the part
    as drawn, not as it will sit", and then stops. This one answers it, in the
    same shape `ballast_trim` answers the submerged question: a mass, a place
    to put it, and what it actually achieves.

    **The residual is the point, not a caveat on it.** The closed form assumes
    the centre of buoyancy holds still while the ballast moves the centre of
    mass, and it does not -- more mass means more draft, and more draft on an
    asymmetric hull moves B sideways. So this route RE-SOLVES at the ballasted
    mass and reports the offset that re-solve measured. On the sponson fixture
    at resolution 96 the ballast leaves 12.6% of the offset at the default
    station; a route that quoted the mass and stopped would have implied zero.

    **Gated on the same two-grid rule as the offset it corrects.** A ballast
    computed from an offset indistinguishable from zero is noise with a unit.
    The gate is applied HERE rather than inside `level_trim`, once, against the
    gap between the two grids -- neither solve can know what the other found,
    so `offset_floor_mm` stays at its 0.0 default on both. When the offset is
    inside that gap this route reports NO quantities and says so in the note,
    and the note is careful about which claim it is making: declining to
    measure is not the same as measuring zero, and it does NOT say the part
    floats level.
    """
    from ..report import TIER_ENVELOPES, Quantity
    from ..leveltrim import level_trim

    try:
        coarse_res, fine_res, density, flooded, up, bounds = _flotation_params(params)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    station = params.get("station_mm")
    if station is not None:
        try:
            station = float(station)
        except (TypeError, ValueError):
            await websocket.send_json({
                "type": "error", "request_id": request_id,
                "message": f"`station_mm` must be a number; got {station!r}."})
            return
        if not station > 0.0:
            await websocket.send_json({
                "type": "error", "request_id": request_id,
                "message": f"`station_mm` must be positive; got {station}. It "
                           "is measured from the centre of mass ALONG the "
                           "offset direction, and ballast on the far side "
                           "makes the trim worse rather than better."})
            return

    total = 4
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def run():
        field = record.document.compile()
        common = dict(bounds=bounds, water_density_kg_m3=density, up=up,
                      cavities_flooded=flooded, station_mm=station)
        # BOTH GRIDS, because the offset this corrects is only believable to
        # the extent the two agree, and the residual has to be gated the same
        # way. `offset_floor_mm` stays 0.0 here -- the gate is applied below,
        # once, against the gap measured between these two answers, rather
        # than each grid guessing at its own floor.
        return (level_trim(field, resolution=coarse_res, **common),
                level_trim(field, resolution=fine_res, **common))

    try:
        (coarse, fine), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    reading = "flooded" if flooded else "sealed"

    if not fine.drawn.floats:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"this part sinks as drawn, so there is no attitude to "
                       f"level: at {fine.drawn.mass_g:.4g} g it needs "
                       f"{fine.drawn.mass_g / density * 1.0e6:,.0f} mm^3 of "
                       f"displacement and the whole body is only "
                       f"{fine.drawn.displacing_mm3:,.0f} mm^3 with cavities "
                       f"taken as {reading}. Ballast can only make that worse — "
                       "a point mass adds weight and no displacement at all."})
        return

    offset_gap = abs(fine.offset_before_mm - coarse.offset_before_mm)
    offset_resolved = abs(fine.offset_before_mm) > offset_gap

    basis = (f"two waterline solves on one cell-centred grid, {fine_res} cells "
             f"along the longest axis against {coarse_res}; cavities taken as "
             f"{reading}; water at {density:g} kg/m^3, a datasheet value — "
             f"nothing in this project is measured")

    if not offset_resolved:
        level_notes = list(solver_notes) + [
            f"NOTHING TO CORRECT THAT THESE GRIDS CAN SEE. The horizontal "
            f"offset is {fine.offset_before_mm:.4g}mm against a grid-to-grid "
            f"gap of {offset_gap:.4g}mm, so it is indistinguishable from zero "
            f"and any ballast computed from it would be noise with a unit on "
            f"it. That is NOT a claim that the part floats level — it is this "
            f"tool declining to invent a correction. Raise the resolution if "
            f"you need the finer answer; {basis}."]
        _retain_report(record, "Level trim", "geometry", [], level_notes,
                       kind="level_trim")
        await websocket.send_json({
            "type": "analysis",
            "request_id": request_id,
            "kind": "level_trim",
            "quantities": [],
            "series": [],
            "overlays": [],
            "envelope": TIER_ENVELOPES["geometry"].to_dict(),
            # NOT certifiable, and the reason is the finding itself: the route
            # declined to compute anything, so there is no number here for a
            # reader to act on.
            "certifiable": False,
            "notes": level_notes,
            "retained": list(record.reports),
        })
        return

    if not fine.feasible:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"no ballast anywhere in this part levels it. The offset "
                       f"is {fine.offset_before_mm:.4g}mm and the solid reaches "
                       f"only {fine.station_limit_mm:.4g}mm that way from the "
                       f"centre of mass, so the mass that would cancel it has "
                       f"to sit at or inside the point it is trying to move the "
                       f"centre of mass to. That is the floating analogue of "
                       "`ballast_trim`'s `upright_feasible`, and it is a "
                       "property of the shape rather than of the grid."})
        return

    if fine.sank:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"the ballast that would level this part SINKS it: "
                       f"{fine.ballast_g:.4g} g at a {fine.station_mm:.4g}mm "
                       f"station, against a part that displaces only "
                       f"{fine.drawn.displacing_mm3:,.0f} mm^3 in total. A "
                       f"point ballast adds weight and no displacement of its "
                       f"own, so this refusal is reachable by moving the "
                       f"station closer in — try a station further out, where "
                       "the same correction costs less mass."})
        return

    built = [
        Quantity(name="levelling ballast", value=fine.ballast_g, unit="g",
                 basis=(
                     (f"chosen with its position: over every solid cell, the "
                      f"mass and place predicted to leave the least offset. "
                      f"The lever arm is {fine.along_mm:.4g}mm along the "
                      f"offset direction with {fine.transverse_mm:.4g}mm "
                      f"across it, and that ratio is where the remaining "
                      f"offset comes from. "
                      if station is None else
                      f"m = M * offset / (station - offset), the mass whose "
                      f"moment about the centre of mass cancels the drawn "
                      f"offset, placed {fine.station_mm:.4g}mm from it along "
                      f"the offset direction. ")
                     + f"A POINT mass: a real insert "
                       f"displaces water and cannot have its centroid at a "
                       f"point, so this is a LOWER BOUND, the same limitation "
                       f"`ballast_trim` reports; {basis}"),
                 trustworthy=fine.improved,
                 uncertainty=abs(fine.ballast_g - coarse.ballast_g)
                 if coarse.ballast_g is not None else None),
        Quantity(name="horizontal offset as drawn", value=fine.offset_before_mm,
                 unit="mm",
                 basis=f"centre of buoyancy to centre of mass in plan, before "
                       f"any ballast; {basis}",
                 trustworthy=offset_resolved, uncertainty=offset_gap),
        Quantity(name="horizontal offset after ballast", value=fine.offset_after_mm,
                 unit="mm",
                 basis=f"MEASURED by re-solving the waterline at the ballasted "
                       f"mass, not assumed to be zero. The closed form above "
                       f"holds the centre of buoyancy still and it does not "
                       f"move: ballast deepens the draft, and a deeper draft on "
                       f"an asymmetric hull shifts B sideways — which is the "
                       f"quantity being cancelled; {basis}",
                 trustworthy=fine.improved,
                 uncertainty=abs(fine.offset_after_mm - coarse.offset_after_mm)),
        Quantity(name="offset remaining", value=100.0 * fine.residual_fraction,
                 unit="%",
                 basis=f"the measured residual over the offset it started from. "
                       f"Below 100% the ballast helped; at or above it the "
                       f"first-order answer overshot, which happens as the "
                       f"station comes in and the ballast needed grows; {basis}",
                 trustworthy=fine.improved),
        Quantity(name="ballast lever arm, along the offset",
                 value=fine.along_mm, unit="mm",
                 basis=f"the component of the ballast's position that does the "
                       f"levelling, measured from the centre of mass. The solid "
                       f"extends {fine.station_limit_mm:.4g}mm that way, which "
                       f"is a SUPPORTING-PLANE distance and not a distance "
                       f"along the ray — the two differ without bound; "
                       f"{basis}",
                 # NOT trustworthy, and the grid says so rather than an
                 # argument: the two grids this route already ran disagree.
                 # #278 is open on gating this properly.
                 trustworthy=False,
                 uncertainty=abs(fine.along_mm - coarse.along_mm)),
        Quantity(name="ballast lever arm, across the offset",
                 value=fine.transverse_mm, unit="mm",
                 basis=f"what the placement leaves UNCANCELLED. The ballast is "
                       f"a point in the solid, not a point on the ray, so its "
                       f"arm has a component the levelling cannot use — and "
                       f"the ratio of this to the along arm is the first-order "
                       f"prediction of the offset remaining above. Reported so "
                       f"that figure has a visible cause rather than arriving "
                       f"as a bare percentage; {basis}",
                 trustworthy=False,
                 uncertainty=abs(fine.transverse_mm - coarse.transverse_mm)),
    ]

    notes = list(solver_notes)
    notes.append(
        f"PLACE {fine.ballast_g:.4g} g AT "
        f"({fine.ballast_position_mm[0]:.4g}, {fine.ballast_position_mm[1]:.4g}, "
        f"{fine.ballast_position_mm[2]:.4g}) mm in the part's own frame — "
        f"{fine.along_mm:.4g}mm from the centre of mass measured ALONG the "
        f"offset direction, which is the component that does the work. Ballast "
        f"pulls G toward itself and levelling means moving G under B, so it "
        f"goes on B's side.")
    if station is None:
        notes.append(
            "THE POSITION IS A SOLID CELL OF THE GRID, chosen as the one "
            "whose ballast is predicted to leave the least offset, so it is "
            "INSIDE the part. It is NOT the cell reaching furthest along the "
            "direction -- that was the rule until #279, and maximising the "
            "reach bounds nothing about how far OFF-AXIS the cell sits, which "
            "on one shipped part tripled the offset it was meant to remove. "
            "It is NOT the point at that distance along the ray from the "
            "centre of mass — that point is not guaranteed to be in the part "
            "at all — on both shipped seeds that float with a resolved offset it "
            "sits about 5.4 cells outside — which is what #275 was filed for. "
            "Because "
            "it is a cell of the grid, the position MOVES WITH RESOLUTION, and "
            "here the two grids disagree: the coarse one picks "
            f"({coarse.ballast_position_mm[0]:.4g}, "
            f"{coarse.ballast_position_mm[1]:.4g}, "
            f"{coarse.ballast_position_mm[2]:.4g}) mm. Read the position as "
            "'in this region of the part', not as a drilling coordinate. "
            "(#278 is open on gating that spread numerically.)")
    else:
        notes.append(
            f"THE STATION WAS SUPPLIED, so the ballast sits at that distance "
            f"ALONG THE RAY from the centre of mass, at the centre of mass's "
            f"own height. NOTHING HERE CHECKS THAT POINT IS INSIDE THE PART, "
            f"and on a part whose centre of mass sits in its own sealed cavity "
            f"it very often is not. The solid extends "
            f"{fine.station_limit_mm:.4g}mm along this direction, but that is a "
            f"supporting-plane distance and NOT a bound on where the ray is "
            f"solid — a station inside it can still be in the void. Omit "
            "`station_mm` to get a position that is a solid cell by "
            "construction.")
    if fine.improved:
        notes.append(
            f"THE OFFSET DOES NOT GO TO ZERO, AND THIS IS THE MEASURED FIGURE "
            f"RATHER THAN THE ALGEBRA'S. It falls from {fine.offset_before_mm:.4g}mm "
            f"to {fine.offset_after_mm:.4g}mm — {100.0 * fine.residual_fraction:.1f}% "
            f"of it is still there, against a grid-to-grid gap of "
            f"{offset_gap:.4g}mm, so the remainder is real and not rounding. "
            "This is a FIRST-ORDER trim: one closed form and one re-solve. "
            "Re-running this analysis on the ballasted part would shrink what "
            "is left again.")
    else:
        notes.append(
            f"THIS BALLAST MAKES THE TRIM WORSE, AND THE ROUTE IS TELLING YOU "
            f"SO RATHER THAN QUOTING THE MASS AND STOPPING. The offset goes "
            f"from {fine.offset_before_mm:.4g}mm to {fine.offset_after_mm:.4g}mm "
            f"— {100.0 * fine.residual_fraction:.1f}% of where it started. The "
            f"closed form assumes the centre of buoyancy holds still, and at "
            f"this station the ballast needed is large enough to move it more "
            f"than the correction is worth. Move the station further out: the "
            f"same correction costs less mass there and perturbs less. The "
            f"solid reaches {fine.station_limit_mm:.4g}mm.")
    notes.append(
        "LEVEL IS NOT THE SAME AS STABLE. This makes the drawn attitude an "
        "EQUILIBRIUM — no trimming moment, so the part sits as drawn. Whether "
        "it STAYS there under a disturbance is the metacentric height, which "
        "the `waterline` analysis reports for the same part; a part can be "
        "perfectly level and capsize at the first nudge.")

    # CERTIFIABLE ONLY WHEN THE TRIM ACTUALLY HELPED AND THE OFFSET IT
    # CORRECTS IS RESOLVED. `improved` is measured, not assumed: at a close
    # station the first-order answer overshoots and leaves the part further
    # from level than it started, and a payload that called that certifiable
    # would be certifying an answer this very route reports as wrong.
    certifiable = bool(offset_resolved and fine.improved)

    _retain_report(record, "Level trim", "geometry", built, notes,
                   kind="level_trim")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "level_trim",
        "quantities": [q.to_dict() for q in built],
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["geometry"].to_dict(),
        "certifiable": certifiable,
        "notes": notes,
        "retained": list(record.reports),
    })


def _water_params(params: dict) -> float:
    """The water density a request asks for, or raise saying why not.

    ONE PARSER FOR FIVE ROUTES, AND THE COUNT IS THE DEFECT IT FIXES. Before
    #295 this logic existed five times: in `_run_depth_envelope`, in
    `_flotation_params` (serving `waterline` and `level_trim`), in
    `_run_cavity_load`, in `_run_buoyancy` and in `_run_ballast_trim`. THREE OF
    THE FIVE WERE WRONG, each silently substituting fresh water for what the
    caller asked:

      * `cavity_load` never read `water_density_kg_m3`, so a request for sea
        water by density shipped a fresh-water head 2.61% low, marked
        `trustworthy=True`, with a basis line naming a density nobody asked
        for. It ignored a requested 0.0 and a requested negative too.
      * `buoyancy` and `ballast_trim` never read `water`, so a request for sea
        water BY NAME shipped fresh water -- and `water="brine"` was accepted
        without comment.

    THE THREE DEFECTS POINTED IN DIFFERENT DIRECTIONS, which is why no single
    reading of any one route revealed them: one route ignored the density and
    honoured the name, two ignored the name and honoured the density. Only
    driving all five against the same inputs made the pattern visible.

    AND THIS IS THE THIRD REPAIR TO THIS FAMILY. `tests/test_buoyancy.py`
    records an earlier one in its own docstring -- "`buoyancy` errored and
    `ballast_trim` returned an analysis quoting water at 998.2 kg/m^3" -- and
    the `is None` comment below is the written post-mortem of another. Rule 10
    asks, at the third repair to one site, whether the DESIGN is wrong rather
    than the code. It is: five copies of one parser is the defect, and the
    repair is to leave one.

    IT RAISES RATHER THAN WRITING TO THE SOCKET, so it stays a pure function
    and each caller keeps its own error shape -- the same reason
    `_flotation_params` gives for raising, and what lets `_flotation_params`
    compose this rather than duplicate it.

    THE TEXT IS `_run_depth_envelope`'S, which was the superset: it is the only
    one of the five that told the caller what to send INSTEAD. Unifying up
    rather than down means no route loses a sentence.
    """
    from ..waterline import FRESH_WATER_KG_M3, SEA_WATER_KG_M3

    named = {"fresh": FRESH_WATER_KG_M3, "sea": SEA_WATER_KG_M3}
    water = params.get("water")
    requested = params.get("water_density_kg_m3")

    if water is not None and water not in named:
        raise ValueError(
            f"`water` must be one of {sorted(named)}; got {water!r}. "
            "For anything else pass `water_density_kg_m3` instead.")
    if water is not None and requested is not None and float(requested) != named[water]:
        # Refused rather than silently preferring one. They are the same field
        # said twice, and picking a winner would mean the report's basis line
        # names a density the caller did not ask for.
        raise ValueError(
            f"`water` is {water!r} ({named[water]} kg/m^3) and "
            f"`water_density_kg_m3` is {float(requested)}; they disagree. "
            "Send one of them.")

    # `is None`, not `or`: 0.0 is falsy, and the buoyancy handler shipped that
    # bug -- `or` swallowed a requested zero and silently returned fresh water,
    # past a guard written to reject exactly that.
    if requested is not None:
        density = float(requested)
    elif water is not None:
        density = named[water]
    else:
        density = FRESH_WATER_KG_M3

    if density <= 0.0:
        raise ValueError(
            f"`water_density_kg_m3` must be positive; fresh water is "
            f"{FRESH_WATER_KG_M3} and sea water {SEA_WATER_KG_M3}.")
    return density


def _flotation_params(params: dict):
    """Validate the arguments every flotation route takes, or raise.

    SHARED BY `waterline` AND `level_trim` because a level trim is two
    waterline solves, and two routes that parse the same arguments differently
    is a defect waiting on someone to notice the answers disagree. It raises
    rather than writing to the socket so that it stays a pure function and the
    caller keeps its own error shape.
    """
    from ..waterline import FRESH_WATER_KG_M3, SEA_WATER_KG_M3

    resolutions = params.get("resolutions") or MASS_RESOLUTIONS
    try:
        coarse_res, fine_res = (int(r) for r in resolutions)
    except (TypeError, ValueError):
        raise ValueError(
            "`resolutions` must be two integers, coarse then fine — the gap "
            "between their results records observed grid variation.")
    if coarse_res < 8 or fine_res <= coarse_res:
        raise ValueError(
            f"resolutions must rise and start at 8 or more; got {coarse_res} "
            f"then {fine_res}.")

    # COMPOSED, NOT DUPLICATED (#295). This function keeps the parameters only
    # a flotation solve needs -- resolutions, the cavity reading, the up axis,
    # the sampling box -- and defers the water to the one parser every route
    # shares. Folding those four INTO `_water_params` would force
    # `cavity_load` and `depth_envelope` to grow fields they have no use for.
    density = _water_params(params)

    flooded = bool(params.get("cavities_flooded", False))
    up = tuple(params.get("up") or (0.0, 0.0, 1.0))
    bounds = params.get("bounds")
    if bounds is not None:
        bounds = (tuple(bounds[0]), tuple(bounds[1]))
    return coarse_res, fine_res, density, flooded, up, bounds


def _waterline_sampling(coarse, fine) -> dict:
    """Observed outputs of two grids, never an enclosure of the CAD surface.

    Include each returned root as well as its sampled flat band. Field values
    have no universal distance or domain contract; even an empty sampled shell
    cannot establish whole-geometry containment. Agreement is not an error bound.
    """
    def finite(value):
        return float(value) if math.isfinite(value) else None

    def root_band(result):
        values = (result.waterline_mm, result.band_low_mm, result.band_high_mm)
        if not result.floats or not all(math.isfinite(v) for v in values):
            return None
        return [float(min(values)), float(max(values))]

    def observed(attribute):
        ranges = [getattr(result, attribute) for result in (coarse, fine)]
        available = [interval for interval in ranges if interval is not None]
        return ([min(interval[0] for interval in available),
                 max(interval[1] for interval in available)] if available else None)

    def change(attribute):
        if not coarse.floats or not fine.floats:
            return None
        return finite(abs(getattr(fine, attribute) - getattr(coarse, attribute)))

    grids = [{
        "resolution": result.resolution, "cellMm": result.cell_mm,
        "floats": result.floats,
        "sampledBottomMm": finite(result.sampled_bottom_mm),
        "sampledTopMm": finite(result.sampled_top_mm),
        "waterlineMm": finite(result.waterline_mm),
        "rootBandMm": root_band(result),
        "shellClear": result.sampling_shell_clear,
        "extentSource": result.extent_source,
    } for result in (coarse, fine)]
    freeboard = observed("sampled_freeboard_range_mm")
    draft = observed("sampled_draft_range_mm")
    complete = all(result.sampled_freeboard_range_mm is not None and
                   result.sampled_draft_range_mm is not None
                   for result in (coarse, fine))
    roots = [grid["rootBandMm"] for grid in grids if grid["rootBandMm"] is not None]
    limitations = [
        "Observed ranges cover only the sampled grids and sampled root bands; "
        "they are not a physical error bound. Unsampled tips, thin walls and "
        "disconnected geometry can be missed.",
        "The field has no verified distance or whole-domain contract. An empty "
        "sampled shell and agreement between grids do not verify clearance.",
        "Extent sampling and waterline integration can both contribute error, "
        "in either direction. Total physical uncertainty is unknown.",
    ]
    if not all(result.floats for result in (coarse, fine)):
        limitations.append("The grids disagree on whether a floating root exists; "
                           "the observed range contains only available floating results.")
    if not complete:
        limitations.append("Complete extent/root evidence is unavailable on at least "
                           "one grid; the observed ranges include only available samples.")
    if not all(result.sampling_shell_clear for result in (coarse, fine)):
        limitations.append("The sampled shell check failed on at least one grid; "
                           "the sampled region may clip the body.")
    if not all(result.extent_source == "interior_centres" for result in (coarse, fine)):
        limitations.append("At least one grid lacks interior-centre extent evidence. "
                           "Partial-cell centres can lie outside the body.")
    if any(result.root_is_interval for result in (coarse, fine)):
        limitations.append("At least one grid detects a near-flat root band at "
                           "the displacement tolerance; its sampled endpoints "
                           "are included in the range. Exact nonuniqueness is not established.")
    if np.count_nonzero(fine.up) > 1:
        limitations.append("For oblique up directions the submerged-cell fraction "
                           "is a linear approximation, not an exact plane/cube cut.")

    if fine.floats and math.isfinite(fine.freeboard_mm) and fine.freeboard_mm <= 0:
        clearance = "non_positive"
    elif (not complete or freeboard is None or freeboard[0] <= 0 or not all(result.floats and
            result.sampling_shell_clear and result.extent_source == "interior_centres"
            and not result.root_is_interval for result in (coarse, fine))):
        clearance = "unresolved"
    else:
        clearance = "sampled_positive"
    return {
        "kind": "observed_grid_range", "rangeIsPhysicalBound": False,
        "freeboardMm": freeboard, "draftMm": draft,
        "waterlineMm": ([min(interval[0] for interval in roots),
                         max(interval[1] for interval in roots)] if roots else None),
        "gridChangeMm": {"freeboard": change("freeboard_mm"),
                         "draft": change("draft_mm"),
                         "waterline": change("waterline_mm"),
                         "top": change("sampled_top_mm"),
                         "bottom": change("sampled_bottom_mm")},
        "grids": grids, "clearance": clearance, "limitations": limitations,
    }


def _waterline_stability(fine, sampled: dict, model) -> dict:
    """Report numerical-model qualification separately from physical safety.

    The general sampled path has no validated geometry/error contract. Its
    legacy drift guard remains evidence, never a substitute for that contract.
    Supported polyhedral results carry their own coherent hydrostatic terms.
    """
    section = sampled["section"]
    usable_model = (model is not None and model.floats
                    and model.numerically_qualified and model.gm_mm is not None)
    axis = np.asarray(fine.up)
    finite = lambda value: float(value) if value is not None and math.isfinite(value) else None
    sampled_gm = sampled["gm_mm"] if not fine.root_is_interval else None
    terms = {
        "kbMm": finite(np.asarray(fine.centre_of_buoyancy_mm) @ axis),
        "kgMm": finite(np.asarray(fine.centre_of_mass_mm) @ axis),
        "bmMm": finite(section.i_min_mm4 / fine.submerged_mm3) if section else None,
        "displacementMm3": finite(fine.submerged_mm3),
        "waterplaneAreaMm2": finite(section.area_mm2) if section else None,
        "iMinMm4": finite(section.i_min_mm4) if section else None,
    }
    assumptions = ["Rigid body at its authored rest shape, in still water of the requested density."]
    limitations = [
        "Numerical-model qualification is conditional on the authored geometry and density; it is not physical validation.",
        "Small-angle GM does not predict finite-angle capsize resistance, waves, leakage, free-surface tank motion or deformation.",
        "Observed GM ranges and sampled-sign agreement are not physical error bounds and do not qualify magnitude.",
    ]
    equilibrium = "unresolved"
    model_height = None
    numerical_evidence = None
    if usable_model:
        axis = np.asarray(model.up)
        terms = {
            "kbMm": finite(np.asarray(model.centre_of_buoyancy_mm) @ axis),
            "kgMm": finite(np.asarray(model.centre_of_mass_mm) @ axis),
            "bmMm": finite(model.i_min_mm4 / model.submerged_mm3),
            "displacementMm3": finite(model.submerged_mm3),
            "waterplaneAreaMm2": finite(model.waterplane_area_mm2),
            "iMinMm4": finite(model.i_min_mm4),
        }
        model_height = finite(model.waterline_mm)
        assumptions.extend(model.assumptions)
        # This is a numerical alignment tolerance, not a physical trim limit.
        scale = model.volume_mm3 ** (1.0 / 3.0)
        alignment_tolerance = 1e-8 * scale
        equilibrium = "aligned" if model.horizontal_offset_mm <= alignment_tolerance else "offset"
        numerical_evidence = {
            "rootBracketMm": list(model.root_bracket_mm),
            "volumeResidualMm3": finite(model.root_residual_mm3),
            "horizontalOffsetMm": finite(model.horizontal_offset_mm),
            "alignmentToleranceMm": alignment_tolerance,
        }
        limitations.append(model.reason)
        limitations.append(
            "GM uses the supported polyhedral model's own waterline and centroids. "
            "The existing draft/freeboard readings remain separate sampled estimates.")
        if equilibrium == "offset":
            limitations.append("Buoyancy and mass centres are horizontally offset in the supported model; this drawn attitude is not a free-floating equilibrium.")
    else:
        limitations.append(
            "No qualified polyhedral floating model is available for this result. "
            "The sampled GM magnitude remains unverified even when its legacy guard passes.")
        if model is not None:
            limitations.append(f"Supported-model check: {model.reason}")
        if fine.root_is_interval:
            limitations.append("The sampled near-flat root band does not qualify a single waterplane or GM.")
    return {
        "method": "polyhedral_uniform" if usable_model else "sampled_field",
        "magnitudeQualified": bool(usable_model),
        "gmMm": finite(model.gm_mm) if usable_model else sampled_gm,
        "sampledGmMm": sampled_gm,
        "observedGmRangeMm": sampled["range_mm"],
        "sampledSign": sampled["sign"],
        "physicalCapsizeValidated": False,
        "equilibrium": equilibrium,
        "modelWaterlineMm": model_height,
        "modelNumericalEvidence": numerical_evidence,
        "terms": terms,
        "legacyGuardPassed": sampled["legacy_guard_passed"],
        "assumptions": assumptions,
        "limitations": limitations,
    }


async def _run_waterline(websocket, record, params: dict, request_id) -> None:
    """Where a floating part sits, and whether it floats in the attitude drawn.

    THE HALF `_run_buoyancy` DECLINED, and its note said so in the payload
    until this landed. `buoyancy()` holds the part fully submerged; a surface
    swimmer is not, and its centre of buoyancy is the centroid of the SUBMERGED
    PORTION ONLY -- a different point, on a body that changes with the answer.

    Small-angle metacentric height uses the waterplane's second moment and
    the 3D enclosed-cavity classification. A slice filled in 2D would invent
    displacement in an open cup. The sampled height band supplies a separate
    sensitivity diagnostic; the result does not solve a freely rotating body's
    equilibrium attitude or predict finite-angle capsize.

    Draft and freeboard remain signed sampled estimates. Their observed
    ranges and grid changes describe numerical variation, not total physical
    uncertainty. Without a verified geometric/error contract these lengths
    cannot certify clearance, even when both grids agree.
    """
    from ..report import TIER_ENVELOPES, Quantity
    from ..waterline import FRESH_WATER_KG_M3, SEA_WATER_KG_M3, waterline
    from ..waterplane import sampled_metacentric_evidence
    from ..hydrostatics import evaluate_polyhedral_hydrostatics

    try:
        coarse_res, fine_res, density, flooded, up, bounds = _flotation_params(params)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    total = 2
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def run():
        field = record.document.compile()
        common = dict(bounds=bounds, water_density_kg_m3=density, up=up,
                      cavities_flooded=flooded)
        coarse = waterline(field, resolution=coarse_res, **common)
        fine = waterline(field, resolution=fine_res, **common)
        sampled = sampled_metacentric_evidence(field, coarse, fine) if fine.floats else None
        model = evaluate_polyhedral_hydrostatics(field, density, up=up, bounds=bounds)
        return coarse, fine, sampled, model

    try:
        (coarse, fine, sampled_stability, model), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    reading = "flooded" if flooded else "sealed"

    if not fine.floats:
        # NOT a number with a caveat. There is no height at which this part
        # displaces its own weight, so every quantity below would be a
        # property of the bottom of the sampling box rather than of the part.
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"this part sinks: at {fine.mass_g:.4g} g it needs "
                       f"{fine.mass_g / density * 1.0e6:,.0f} mm^3 of "
                       f"displacement and the whole body is only "
                       f"{fine.displacing_mm3:,.0f} mm^3 with cavities taken as "
                       f"{reading}. There is no waterline. Use the `buoyancy` "
                       "analysis, which holds it fully submerged and reports "
                       "which way up it hangs — and if the part is meant to "
                       "float, check its material density and cavity reading: "
                       "sealed air can supply displacement without solid mass.",
        })
        return

    stability = _waterline_stability(fine, sampled_stability, model)
    section = sampled_stability["section"]
    gm_centre = stability["gmMm"]

    def gap(attribute):
        if not coarse.floats:
            return None
        difference = abs(float(getattr(fine, attribute)) - float(getattr(coarse, attribute)))
        return difference if math.isfinite(difference) else None

    offset_gap = gap("horizontal_offset_mm")
    volume_gap = gap("submerged_mm3")

    volume_converged = (volume_gap is not None and
                        volume_gap <= MASS_CONVERGED_CHANGE * abs(fine.submerged_mm3))
    # The offset is compared against ITSELF, which is the only honest test for
    # a quantity whose interesting value is zero: an offset smaller than the
    # gap between grids is indistinguishable from none.
    offset_resolved = offset_gap is not None and abs(fine.horizontal_offset_mm) > offset_gap

    basis = (f"cell-centred grid with a partial-cell fraction, {fine_res} cells "
             f"along the longest axis against {coarse_res}; cavities taken as "
             f"{reading}; water at {density:g} kg/m^3, a datasheet value — "
             f"nothing in this project is measured")

    sampling = _waterline_sampling(coarse, fine)

    def number(value):
        return f"{value:.6g}" if value is not None else "unavailable"

    def range_basis(name):
        interval = sampling[f"{name}Mm"]
        change = sampling["gridChangeMm"][name]
        observed = (f"[{interval[0]:.6g}, {interval[1]:.6g}] mm"
                    if interval is not None else "unavailable")
        delta = f"{change:.6g} mm" if change is not None else "unavailable"
        return (f"Observed {name} range across sampled grids and root bands: "
                f"{observed}; grid-to-grid change: {delta}. This is not a "
                "physical error bound; total physical uncertainty is unknown.")

    built = [
        Quantity(name="waterline height", value=fine.waterline_mm, unit="mm",
                 basis=f"root of sampled rho_water * V_submerged(z) = M; "
                       f"{range_basis('waterline')} {basis}",
                 trustworthy=False),
        Quantity(name="draft", value=fine.draft_mm, unit="mm",
                 basis=f"sampled waterline less the lowest selected cell centre; "
                       f"extent and waterline errors can make this either shallow "
                       f"or deep relative to the physical body. "
                       f"{range_basis('draft')} {basis}",
                 trustworthy=False),
        Quantity(name="freeboard", value=fine.freeboard_mm, unit="mm",
                 basis=f"signed estimate: highest selected cell centre less "
                       f"the sampled waterline. A non-positive value is not "
                       f"verified above-water clearance; a positive sampled "
                       f"value is not a guarantee either. Extent and waterline "
                       f"errors can act in either direction. "
                       f"{range_basis('freeboard')} {basis}",
                 trustworthy=False),
        Quantity(name="displacement at the waterline", value=fine.submerged_mm3,
                 unit="mm^3",
                 basis=f"sum of each cell's displacing volume below the "
                       f"waterline; equals mass/rho_water by construction; {basis}",
                 trustworthy=volume_converged, uncertainty=volume_gap),
        Quantity(name="submerged fraction", value=100.0 * fine.submerged_fraction,
                 unit="%",
                 basis=f"displacement at the waterline over the whole body's; "
                       f"{basis}",
                 trustworthy=volume_converged),
        Quantity(name="horizontal offset, centre of buoyancy to centre of mass",
                 value=fine.horizontal_offset_mm, unit="mm",
                 basis=f"the bisection balances VERTICAL force only; this is "
                       f"what is left in plan, and a part with a real offset "
                       f"trims until it is gone; {basis}",
                 trustworthy=offset_resolved, uncertainty=offset_gap),
        Quantity(name="trimming moment", value=fine.trimming_moment_n_mm,
                 unit="N.mm",
                 basis=f"weight times the horizontal offset; {basis}",
                 trustworthy=offset_resolved),
    ]
    if gm_centre is not None:
        terms = stability["terms"]
        method = ("supported convex polyhedral model with uniform authored density"
                  if stability["magnitudeQualified"] else "unqualified sampled field")
        built.append(Quantity(
            name="metacentric height GM", value=gm_centre, unit="mm",
            basis=f"KB + BM - KG with BM = I/V, I the SMALLER PRINCIPAL second "
                  f"moment of the waterplane; {method}. KB={terms['kbMm']:.6g} mm, "
                  f"BM={terms['bmMm']:.6g} mm, KG={terms['kgMm']:.6g} mm. "
                  "KB and KG are coordinates along up from the same origin, not keel-relative heights. "
                  "Positive is a local restoring tendency at an equilibrium attitude; "
                  "negative is a local overturning tendency, not a failed solve. "
                  "Unlike the fully submerged B-G criterion, a floating body includes "
                  "the waterplane contribution BM and can have restoring tendency with B below G. "
                  "Numerical qualification does not validate physical capsize resistance. "
                  "The observed sampling range is not a total uncertainty; "
                  f"water at {density:g} kg/m^3.",
            trustworthy=stability["magnitudeQualified"], uncertainty=None))
    else:
        built.append(Quantity(
            name="waterplane area", value=section.area_mm2, unit="mm^2",
            basis=f"the sampled cut at the waterline, {section.samples} samples per "
                  f"axis. GM is NOT reported for this part: "
                  f"{'a sampled near-flat root band prevents qualification of a single section' if fine.root_is_interval else 'the section at the waterline is empty'}"
                  f"; {basis}",
            trustworthy=False))

    quantities = [q.to_dict() for q in built]

    notes = list(solver_notes)
    notes.append(
        f"The sampled model has a floating root: "
        f"{100.0 * fine.submerged_fraction:.1f}% of its displacement is under "
        f"water, with sampled draft {fine.draft_mm:.2f} mm and signed freeboard "
        f"{fine.freeboard_mm:.2f} mm. The centre of buoyancy is the centroid of the SUBMERGED "
        f"PORTION ONLY — a different point from the whole-body centroid the "
        f"`buoyancy` analysis uses, and it moves as the part settles.")
    if sampling["clearance"] == "non_positive":
        notes.append("No above-water clearance is verified: the numerical waterline "
                     "is at or above the sampled top. This does not prove the "
                     "physical body is fully submerged.")
    elif sampling["clearance"] == "unresolved":
        notes.append("Above-water clearance is unresolved by these samples. Read "
                     "the observed range and sampling limits before changing the design.")
    else:
        notes.append("The sampled freeboard is positive on both grids, but "
                     "above-water clearance remains unverified without a physical error bound.")
    notes.extend(sampling["limitations"])
    for grid in sampling["grids"]:
        band = grid["rootBandMm"]
        notes.append(
            f"Sampling grid {grid['resolution']}: pitch {grid['cellMm']:.6g} mm; "
            f"selected bottom/top {number(grid['sampledBottomMm'])} / "
            f"{number(grid['sampledTopMm'])} mm; extent source {grid['extentSource']}; "
            f"sampled shell {'clear' if grid['shellClear'] else 'not clear'}; "
            f"sampled root band "
            f"{f'[{band[0]:.6g}, {band[1]:.6g}] mm' if band else 'unavailable'}. "
            "These coordinates describe the sampled region, not guaranteed CAD extents.")
    changes = sampling["gridChangeMm"]
    notes.append(f"Separate grid-to-grid changes: sampled top "
                 f"{number(changes['top'])} mm, sampled bottom "
                 f"{number(changes['bottom'])} mm, waterline "
                 f"{number(changes['waterline'])} mm. They are observed "
                 "differences, not independent error bounds.")
    if offset_resolved:
        notes.append(
            f"IT DOES NOT FLOAT LEVEL AS DRAWN. The centre of buoyancy sits "
            f"{fine.horizontal_offset_mm:.4g}mm from the centre of mass in plan, "
            f"giving a trimming moment of {fine.trimming_moment_n_mm:.4g} N.mm. "
            "A free body rotates until that offset is gone, so the attitude "
            "measured here is not the one it settles into. Every figure above "
            "describes the part as drawn, not as it will sit.")
    elif offset_gap is not None:
        notes.append(
            f"The horizontal offset between the two centres is "
            f"{fine.horizontal_offset_mm:.4g}mm against a grid-to-grid gap of "
            f"{offset_gap:.4g}mm, so it is indistinguishable from zero at these "
            "resolutions. That is not the same as floating level — it is the "
            "tool declining to claim either way.")
    else:
        notes.append("Horizontal-offset grid comparison is unavailable because "
                     "both grids did not supply finite floating results. No "
                     "level-attitude conclusion is qualified.")
    notes.append(
        "Small-angle metacentric height GM is reported when the waterplane "
        "can be evaluated; read its numerical-model qualification and limits. Positive "
        "GM alone does not establish a freely floating equilibrium attitude, "
        "finite-angle capsize resistance, wave response or stability after "
        "deformation. A part this reports as floating may still capsize.")
    notes.append(
        f"Stability calculation: {stability['method']}; numerical magnitude "
        f"{'qualified for the supported rigid model' if stability['magnitudeQualified'] else 'unverified'}; "
        f"sampled-sign consistency: {stability['sampledSign']}; "
        f"horizontal alignment in the supported model: {stability['equilibrium']}. "
        "Physical capsize resistance has not been validated.")
    if stability["modelWaterlineMm"] is not None:
        notes.append(f"Supported-model waterline for GM: {stability['modelWaterlineMm']:.6g} mm. "
                     "It is calculated from the model's own mass and displacement, "
                     "separately from the sampled waterline, draft and freeboard above.")
        numerical = stability["modelNumericalEvidence"]
        bracket = numerical["rootBracketMm"]
        notes.append(f"Supported-model numerical evidence: root bracket "
                     f"[{bracket[0]:.12g}, {bracket[1]:.12g}] mm; volume residual "
                     f"{numerical['volumeResidualMm3']:.6g} mm^3; horizontal offset "
                     f"{numerical['horizontalOffsetMm']:.6g} mm against an alignment "
                     f"tolerance of {numerical['alignmentToleranceMm']:.6g} mm. "
                     "This computational alignment classification is not a measured trim tolerance.")
    interval = stability["observedGmRangeMm"]
    if interval is not None:
        notes.append(f"Observed GM range: [{interval[0]:.6g}, {interval[1]:.6g}] mm "
                     "across the two grids' central readings and fine-grid section-height probes. "
                     "The probes hold volume and centroids fixed; they are not alternative "
                     "equilibria or physical error bounds.")
    notes.extend(stability["assumptions"])
    notes.extend(stability["limitations"])
    if fine.root_is_interval:
        from ..waterline import FLAT_ROOT_FRACTION
        notes.append(
            f"A sampled near-flat root band extends from {fine.band_low_mm:.6g} "
            f"to {fine.band_high_mm:.6g} mm around the returned root "
            f"{fine.waterline_mm:.6g} mm. The detector compares displacement "
            f"changes with {FLAT_ROOT_FRACTION:g} of the total sampled displacement. "
            "The recorded endpoints and root are included in the observed ranges. "
            "This does not establish exact nonuniqueness or bound physical waterline error.")
    if fine.awash:
        notes.append(
            f"The legacy awash indicator is set because sampled freeboard is "
            f"no greater than one grid pitch ({fine.cell_mm:.4g} mm). This "
            "heuristic does not locate the true surface, bound clearance error, "
            "or select between floating and submerged stability models.")
    if not flooded:
        notes.append(
            "Cavities taken as SEALED. Air pockets can make a body float even "
            "when its solid material is denser than water. Walls thinner than "
            "the grid pitch can be missed, changing the sampled cavity state "
            "and floating verdict. Compare the flooded displacement reading too.")
    else:
        notes.append(
            "Cavities taken as FLOODED on a PARTIALLY submerged part, which is "
            "a free-surface case: water inside a compartment moves as the part "
            "heels and reduces stability further. Nothing here models that. "
            "Treat this reading as the pessimistic bound on displacement only.")
    notes.append(
        "Hydrostatics, not fluid physics. No waves, no added mass, no drag, and "
        "the part is taken as rigid at its rest shape — a soft part floating "
        "changes shape under its own weight and this does not.")

    # No verified geometry/error contract exists for general Field callables.
    # Small two-grid changes cannot certify physical draft or freeboard.
    certifiable = False

    _retain_report(record, "Waterline", "geometry", built, notes, kind="waterline")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "waterline",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["geometry"].to_dict(),
        "sampling": sampling,
        "stability": stability,
        "certifiable": certifiable,
        "notes": notes,
        "retained": list(record.reports),
    })


#: Mesh resolutions a convergence study samples by default.
#:
#: **Geometric, ratio 2, because Richardson assumes it.** `ConvergenceReport.order`
#: reads the observed order from successive differences on the premise that each
#: refinement halves `h`, and `extrapolated` divides by `ratio**p - 1`. A
#: non-uniform sequence still produces both numbers and they quietly mean less;
#: the analysis says so in a note rather than leaving it to the reader.
#:
#: Three points is the minimum that yields an order at all -- with two there are
#: no successive differences to compare, so `order` is nan and the
#: implausible-order guard cannot fire. That guard is the one that catches a
#: sequence which reversed and made its last difference small by cancellation,
#: which is the failure mode this module exists for.
DEFAULT_CONVERGENCE_RESOLUTIONS = (5, 10, 20)


async def _run_convergence(websocket, record, params: dict, request_id) -> None:
    """Refine the mesh until the answer stops moving, and report that.

    Every accuracy figure in this project is quoted against a closed form,
    which works only where one exists. For a real part there is none, and this
    is the honest substitute -- `sim/convergence.py` has said so since it was
    written and has never been reachable from the app.

    **A converged answer is not a correct one.** A systematically wrong
    formulation converges beautifully to the wrong number, and this project has
    produced several. What this rules out is discretisation error, one of the
    two things that can be wrong. `certifiable` therefore tracks convergence and
    the notes say plainly that it is necessary rather than sufficient.
    """
    from ..report import TIER_ENVELOPES, elongation_note
    from ..sim.convergence import (CONVERGED_CHANGE, ORDER_PLAUSIBILITY_CEILING,
                                   convergence_study)
    from ..sim.harness import RESPONSES
    from ..sim.tetmesh import cell_elongation

    response = params.get("response", "peak_displacement")
    if response not in RESPONSES:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"unknown response {response!r}; choose one of "
                       f"{sorted(RESPONSES)}",
        })
        return

    resolutions = [int(r) for r in params.get(
        "resolutions", DEFAULT_CONVERGENCE_RESOLUTIONS)]
    if len(resolutions) < 2 or any(
            b <= a for a, b in zip(resolutions, resolutions[1:])):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "resolutions must be at least two values that strictly "
                       "increase -- the whole report is about what happens as the "
                       "mesh refines, and an unsorted sequence produces changes "
                       "that mean nothing.",
        })
        return

    quality = params.get("quality", "preview")
    total = len(resolutions)
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    loop = asyncio.get_running_loop()
    done = 0
    elongations: list = []
    extract = RESPONSES[response]

    def study():
        def solve_at(resolution: int) -> float:
            nonlocal done
            field = record.document.compile()
            mesh = tetrahedralize(field, resolution=resolution)
            elongations.append(cell_elongation(mesh.vertices))
            solver = XPBDSolver(mesh, record.document.boundary_conditions(),
                                quality=quality)
            solver.field = field
            result = solver.solve_to_rest(max_steps=int(params.get("max_steps", 80)))
            done += 1
            asyncio.run_coroutine_threadsafe(
                websocket.send_json({"type": "analysis_progress",
                                     "request_id": request_id,
                                     "done": done, "total": total}), loop)
            return float(extract(mesh, result))

        return convergence_study(solve_at, resolutions)

    report, solver_notes = await _run_in_worker(_capturing_solver_notes, study)

    from ..report import Quantity

    built = [
        Quantity(
            name=f"{response} at the finest mesh",
            value=float(report.values[-1]),
            unit="mm",
            basis=(f"resolution {int(report.resolutions[-1])}, last change "
                   f"{report.changes[-1]:.2%} against a {CONVERGED_CHANGE:.0%} "
                   "threshold"),
            trustworthy=bool(report.converged),
        ),
        Quantity(
            name="Richardson extrapolation to zero mesh size",
            value=float(report.extrapolated),
            unit="mm",
            basis=("returned unchanged from the finest value unless the sequence "
                   "is converging geometrically -- an extrapolation from a "
                   "wandering sequence is a confident number with nothing behind it"),
            trustworthy=bool(report.monotone and report.plausible_order),
        ),
    ]
    if np.isfinite(report.order):
        built.append(Quantity(
            name="observed order of convergence",
            value=float(report.order),
            unit="",
            basis=(f"from the last three values; linear tets should show about 2 "
                   f"on a smooth problem, and anything above "
                   f"{ORDER_PLAUSIBILITY_CEILING:.0f} is not refinement but a "
                   "sequence that reversed and cancelled"),
            # `plausible_order` alone is not enough to mark this verified. It
            # only tests the ceiling, so a NEGATIVE order passes it -- and a
            # negative order means the successive differences are *growing*,
            # which is the opposite of converging. Measured on this project's
            # own `loaded_finger` seed: values 2.03, 2.09, 2.89 give an order
            # of -3.76, comfortably under the ceiling and meaning the mesh is
            # diverging. An "order of convergence" is only a property of a
            # sequence that is converging, so all three conditions hold here.
            trustworthy=bool(report.plausible_order and report.monotone
                             and report.order > 0),
        ))
    quantities = [q.to_dict() for q in built]

    notes = [
        "A converged answer is not a correct one. A systematically wrong "
        "formulation converges beautifully to the wrong number, and this project "
        "has produced several. What this rules out is discretisation error, which "
        "is one of the two things that can be wrong -- necessary, not sufficient.",
    ]
    if not report.monotone:
        notes.append(
            "The successive changes are not shrinking, so this sequence is not "
            "converging, it is wandering. Its last value carries no more "
            "authority than its first, and a small final change on a wandering "
            "sequence happens by luck and reads exactly like convergence.")
    if not report.plausible_order:
        notes.append(
            f"The observed order is {report.order:.2f}, above the "
            f"{ORDER_PLAUSIBILITY_CEILING:.0f} that refinement can produce. That "
            "is not fast convergence -- it is the values turning around and making "
            "the last difference small by cancellation. The changes were shrinking "
            "the whole time, which is why the order is the check that catches it.")
    ratios = [resolutions[i + 1] / resolutions[i] for i in range(len(resolutions) - 1)]
    if len(set(round(r, 6) for r in ratios)) > 1:
        notes.append(
            f"The refinement ratios are not uniform ({', '.join(f'{r:.2f}' for r in ratios)}). "
            "The observed order and the Richardson extrapolation both assume a "
            "constant ratio, so they still compute and mean less than they appear to.")
    outside = elongation_note(max(elongations) if elongations else 0.0)
    if outside:
        notes.append(outside)
    notes.extend(solver_notes)

    _retain_report(record, f"Convergence: {response}", "tier1", built, notes,
                   kind="convergence")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "convergence",
        "quantities": quantities,
        "series": [{
            "name": f"{response} vs resolution",
            "xs": [float(r) for r in report.resolutions],
            "ys": [float(v) for v in report.values],
        }],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        "certifiable": bool(report.converged),
        "notes": notes,
        "retained": list(record.reports),
    })


#: Pressures a curl curve samples by default, kPa gauge.
#:
#: Three, because the two checks that separate a curl from an artifact both
#: need a *sweep*: `plateau_spread` asks whether curvature-per-kPa is flat, and
#: `load_independent_fraction` asks whether the curl scales with the load at
#: all. Neither is computable from one solve, and `curl_report` says so -- a
#: single-load report "cannot check the one property that separates a curl from
#: an artifact: that it scales with the load".
#:
#: Each pressure costs TWO solves, not one: `mirror.solve_debiased` runs both
#: cell-split handednesses and averages the chirality out. That is not
#: optional. On the finger this project built the machinery for, the raw answer
#: was 10.5x artifact -- 0.288 mm of chirality carrying 0.027 mm of real curl --
#: and no amount of refining or reloading would have helped.
DEFAULT_CURL_PRESSURES = (5.0, 10.0, 15.0)


async def _run_curl_curve(websocket, record, params: dict, request_id) -> None:
    """How far the actuator sweeps, and whether that number is a curl at all.

    `sim/curvature.py` is 1415 lines, the largest module in the project, and
    has never been reachable from the app. It exists because curl is signed and
    small compared with the deformation carrying it, which is the regime where
    a confident wrong answer is easiest to produce.

    **Never certifiable, and the reason is structural.** `curl_report` takes a
    `noise_floor` -- the curvature a *symmetric control* produces, whose true
    value is exactly zero -- and marks the report untrustworthy when the signal
    is under `MIN_FLOOR_RATIO` times it. A control is a different part, with the
    asymmetry removed, so the server cannot synthesise one from the document it
    was given. `noise_floor=None` therefore means nobody checked, and this
    project already knows what that costs: on the finger this was built for the
    ratio was 0.86, meaning the signal sat *below* its own noise floor, and it
    took five sessions to notice.
    """
    from ..report import TIER_ENVELOPES, Quantity, elongation_note
    from ..sim.boundary import AppliedPressure
    from ..sim.curvature import (MAX_LOAD_INDEPENDENT, MAX_PLATEAU_SPREAD,
                                 actuator_curve, load_independent_fraction,
                                 plateau_spread)
    from ..sim.mirror import solve_debiased
    from ..sim.tetmesh import cell_elongation

    bcs = record.document.boundary_conditions()
    if not any(isinstance(bc, AppliedPressure) for bc in bcs):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "no pressure boundary condition -- a curl curve sweeps the "
                       "pressure driving a bending actuator, so there has to be "
                       "one. Add an AppliedPressure to the part first.",
        })
        return

    pressures = [float(p) for p in params.get("pressures", DEFAULT_CURL_PRESSURES)]
    if len(pressures) < 2 or any(p <= 0 for p in pressures):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "pressures must be at least two positive gauge values -- a "
                       "zero-pressure curl is zero by definition, and one pressure "
                       "cannot check that the curl scales with the load.",
        })
        return

    axis = params.get("axis", "x")
    plane = params.get("plane", "xz")
    resolution = int(params.get("resolution", 14))

    # Two solves per pressure: the normal split and the mirrored one.
    total = 2 * len(pressures)
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    loop = asyncio.get_running_loop()
    done = 0
    elongations: list = []

    def sweep():
        field = record.document.compile()

        def solve_at(kilopascals: float):
            nonlocal done
            driven = [replace(bc, kilopascals=kilopascals)
                      if isinstance(bc, AppliedPressure) else bc for bc in bcs]
            mesh, averaged = solve_debiased(
                field, driven, resolution=resolution,
                axis=params.get("mirror_axis", "z"),
                max_steps=int(params.get("max_steps", 120)))
            elongations.append(cell_elongation(mesh.vertices))
            done += 2
            asyncio.run_coroutine_threadsafe(
                websocket.send_json({"type": "analysis_progress",
                                     "request_id": request_id,
                                     "done": done, "total": total}), loop)
            return mesh.vertices, averaged.displacement, averaged.bias

        return actuator_curve(solve_at, pressures, axis=axis, plane=plane,
                              bins=int(params.get("bins", 12)))

    curve, solver_notes = await _run_in_worker(_capturing_solver_notes, sweep)

    curvatures = [abs(r.curvature) for r in curve.reports]
    spread = plateau_spread(pressures, curve.response)
    independent = load_independent_fraction(pressures, curvatures)
    worst_bias = max((r.bias_ratio for r in curve.reports
                      if np.isfinite(r.bias_ratio)), default=float("nan"))
    finest = curve.reports[-1]

    built = [
        Quantity(
            name=f"sweep angle at {pressures[-1]:g} kPa",
            value=float(finest.sweep_degrees),
            unit="deg",
            basis=(f"arc fit over {int(params.get('bins', 12))} centreline bins, "
                   f"chirality averaged out across both cell splits; no symmetric "
                   f"control was run, so the noise floor is unmeasured"),
            trustworthy=False,
        ),
        Quantity(
            name="curvature per kPa, flattest span",
            value=float(curve.linear_fraction),
            unit="ratio",
            basis=("1.0 is a perfectly linear response; below that the actuator is "
                   "stiffening geometrically or the solver is losing accuracy with "
                   "load, and one pressure cannot tell those apart"),
            trustworthy=bool(curve.linear_fraction > 0),
        ),
        Quantity(
            name="plateau spread",
            value=float(spread),
            unit="ratio",
            basis=(f"spread of curvature-per-kPa across the sweep, against a "
                   f"{MAX_PLATEAU_SPREAD:.2f} limit; agreement that sweeps through "
                   "the right answer as the load varies is two errors cancelling"),
            trustworthy=bool(spread <= MAX_PLATEAU_SPREAD),
        ),
        Quantity(
            name="load-independent fraction",
            value=float(independent),
            unit="ratio",
            basis=(f"share of the response that fails to scale with the load, "
                   f"against a {MAX_LOAD_INDEPENDENT:.2f} limit; a curl that does "
                   "not scale with the load is not a curl"),
            trustworthy=bool(independent <= MAX_LOAD_INDEPENDENT),
        ),
    ]
    if np.isfinite(worst_bias):
        built.append(Quantity(
            name="worst discretisation bias ratio",
            value=float(worst_bias),
            unit="ratio",
            basis=("artifact removed by mirror-averaging, over the signal left "
                   "behind. Above 1 the raw answer was mostly mesh chirality -- "
                   "measured at 10.5 on the finger this machinery was built for"),
            trustworthy=bool(worst_bias < 1.0),
        ))
    quantities = [q.to_dict() for q in built]

    notes = [
        "NO SYMMETRIC CONTROL WAS RUN, so the noise floor is unmeasured and none "
        "of these curvatures may be quoted. A control is the same part with the "
        "asymmetry removed -- a different document -- so the server cannot make "
        "one from what it was given. This is not a formality: on the finger this "
        "module was built for the signal measured 0.86 of its own floor, meaning "
        "the curl was smaller than the artifact, and that took five sessions to "
        "notice. An unmeasured floor is not a small one.",
        "Every pressure was solved twice, once per cell-split handedness, and the "
        "two averaged. Curl is signed and small compared with the deformation "
        "carrying it, which is exactly where mesh chirality wins: the raw answer "
        "on the reference finger was 10.5x artifact.",
    ]
    if spread > MAX_PLATEAU_SPREAD:
        notes.append(
            f"Curvature per kPa is not flat across the sweep -- spread {spread:.3f} "
            f"against a {MAX_PLATEAU_SPREAD:.2f} limit. Either the actuator is "
            "stiffening geometrically or the solver is degrading with load, and "
            "this sweep cannot distinguish them.")
    if independent > MAX_LOAD_INDEPENDENT:
        notes.append(
            f"{independent:.1%} of the response does not scale with the load, over "
            f"a {MAX_LOAD_INDEPENDENT:.0%} limit. A curl that does not scale with "
            "the load is not a curl -- it is an offset that survived the averaging.")
    unfittable = [f"{p:g} kPa" for p, r in zip(pressures, curve.reports)
                  if not r.trustworthy]
    if unfittable:
        notes.append(
            f"The arc fit is not clear of the centreline scatter at {', '.join(unfittable)}. "
            "A circle fit does not fail on a too-shallow arc, it returns a confident "
            "wrong radius -- measured at 24x the true sagitta -- so those pressures "
            "are refused rather than reported.")
    notes.append(
        "For context on any sweep angle above: PROBLEMS.md C1 records the best "
        "curvature measured in this project at 0.204 deg/mm against the ~3.0 a "
        "PneuNet needs, and notes the shortfall is not cleanly attributable -- "
        "linear tets cannot represent bending in a thin wall, so an unknown share "
        "of it is the solver rather than the design.")
    outside = elongation_note(max(elongations) if elongations else 0.0)
    if outside:
        notes.append(outside)
    notes.extend(solver_notes)

    _retain_report(record, "Curl curve", "tier1", built, notes, kind="curl_curve")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "curl_curve",
        "quantities": quantities,
        "series": [
            {"name": "sweep angle (deg)", "xs": list(pressures),
             "ys": [float(r.sweep_degrees) for r in curve.reports]},
            {"name": "curvature per kPa", "xs": list(pressures),
             "ys": [float(v) if np.isfinite(v) else 0.0 for v in curve.response]},
        ],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        # False regardless of how cleanly the sweep behaves, because the floor
        # was never measured. `MIN_FLOOR_RATIO` exists precisely because a curl
        # can sit below its own artifact while every other check passes.
        "certifiable": False,
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_inverse_design(websocket, record, params: dict, request_id) -> None:
    """Solve for the parameter that hits a target, instead of sweeping to find it.

    `sim/inverse.py` has been reachable only from Python. This is the question a
    designer actually has -- "what wall thickness gives me 30 mm of tip
    deflection" -- where a sweep answers the one they had to ask instead.

    **One parameter, by bisection.** `solve_for_targets` handles several at once
    by Levenberg-Marquardt, and it needs a starting guess, has local minima, and
    reports a Jacobian condition number that decides whether the parameters were
    separated or merely traded off. Bisection needs a bracket and nothing else,
    and it cannot land in a local minimum. The multi-parameter route stays a
    Python API until there is a UI that can honestly present conditioning.

    **Without a measured noise floor this is never trustworthy**, and that is
    `InverseResult.trustworthy`'s own rule rather than a choice made here: a root
    quoted without a tolerance implies one it has not earned. The floor comes
    from a parameter sweep over the same parameter, so the honest workflow is
    sweep first, then invert -- and the notes say so rather than leaving the
    caller to wonder why a clean-looking answer is marked.
    """
    from ..report import TIER_ENVELOPES, elongation_note, inverse_quantities
    from ..sim.harness import RESPONSES, response_probe
    from ..sim.inverse import solve_for_target
    from ..sim.tetmesh import cell_elongation

    try:
        node_id = params["node_id"]
        parameter = params["parameter"]
        target = float(params["target"])
        bounds = params["bounds"]
        lo, hi = float(bounds[0]), float(bounds[1])
    except (KeyError, TypeError, ValueError, IndexError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "inverse design needs node_id, parameter, target and "
                       "bounds [low, high]. Both ends of the bracket are solved "
                       "first, and a target they do not straddle has no answer.",
        })
        return

    response = params.get("response", "peak_displacement")
    if response not in RESPONSES:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"unknown response {response!r}; choose one of "
                       f"{sorted(RESPONSES)}",
        })
        return

    resolution = int(params.get("resolution", DEFAULT_SWEEP_RESOLUTION))
    max_evaluations = int(params.get("max_evaluations", 24))
    noise = params.get("response_noise")

    # Bisection halves the bracket each step and stops early once it is tighter
    # than the noise allows, so the count is an upper bound rather than a plan.
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": max_evaluations})

    loop = asyncio.get_running_loop()
    done = 0
    elongations: list = []

    def search():
        probe = response_probe(
            record.document, node_id, parameter, response=response,
            resolution=resolution, quality=params.get("quality", "preview"),
            max_steps=int(params.get("max_steps", 80)),
            component=params.get("component"))

        def solve_at(value: float) -> float:
            nonlocal done
            out = probe(value)
            done += 1
            asyncio.run_coroutine_threadsafe(
                websocket.send_json({"type": "analysis_progress",
                                     "request_id": request_id,
                                     "done": min(done, max_evaluations),
                                     "total": max_evaluations}), loop)
            return out

        return solve_for_target(
            solve_at, target, (lo, hi), parameter=parameter,
            response_noise=float(noise) if noise is not None else None,
            tolerance=float(params.get("tolerance", 0.01)),
            max_evaluations=max_evaluations)

    try:
        result, solver_notes = await _run_in_worker(_capturing_solver_notes, search)
    except ValueError as exc:
        # An unreachable target is the common one, and `solve_for_target` says
        # what range *is* achievable -- which is the useful half of the answer
        # and would be lost by reporting a generic failure.
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc),
        })
        return

    # The mesh the search actually ran on, for the envelope note.
    try:
        elongations.append(cell_elongation(
            tetrahedralize(record.document.compile(), resolution=resolution).vertices))
    except Exception:                                    # pragma: no cover
        pass

    built = inverse_quantities(result)
    quantities = [q.to_dict() for q in built]

    notes = [
        f"Bisection over [{lo:g}, {hi:g}], {result.evaluations} solves. Both ends "
        "were evaluated first: a target the bracket does not straddle is refused "
        "rather than answered with an endpoint dressed as a solution.",
        f"Achieved {result.achieved:.6g} against a target of {target:.6g}. The "
        "achieved value is what was measured; the parameter is inferred from it.",
    ]
    if noise is None:
        notes.append(
            "NO RESPONSE NOISE WAS GIVEN, so this root is quoted without a "
            "tolerance and is marked unverified for that reason alone. Run a "
            "parameter sweep over the same parameter first and pass its noise "
            "floor: an unmeasured uncertainty is not a small one. Pass the "
            "largest local disagreement rather than the value at the root -- "
            "discretisation error is a bias, not scatter, so the search sits "
            "consistently to one side of the true parameter rather than "
            "wandering around it.")
    if not result.monotone:
        notes.append(
            "The response turned around inside the bracket, so bisection's "
            "single-root assumption does not hold and there may be another "
            "parameter value hitting this target. The one returned is a root, "
            "not the root.")
    if result.noise_limited:
        notes.append(
            "The search stopped because further bisection would have narrowed "
            "the bracket past what the noise supports, not because it ran out of "
            "evaluations. That is the correct place to stop -- narrowing beyond "
            "it buys precision the solve cannot back.")
    notes.append(
        "One parameter, by bisection. Several at once is `solve_for_targets` in "
        "Python: it needs a starting guess, can land in a local minimum, and "
        "reports a Jacobian condition number deciding whether the parameters "
        "were separated or only traded off. Two confident numbers come back "
        "either way, which is why it is not offered here yet.")
    outside = elongation_note(max(elongations) if elongations else 0.0)
    if outside:
        notes.append(outside)
    notes.extend(solver_notes)

    _retain_report(record, f"Inverse design: {parameter}", "tier1", built, notes,
                   kind="inverse_design")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "inverse_design",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        "certifiable": bool(result.trustworthy),
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_fraction_sensitivity(websocket, record, params: dict, request_id) -> None:
    """Where material should go — per element, from one linear solve.

    The first user of the density-on-a-fixed-grid decision of 2026-09-13, and
    slice 1 of six. `_run_load_sensitivity` differentiates the loads; this
    differentiates the MATERIAL LAYOUT, which is the question `PROBLEMS.md` D1
    asks and could not previously be answered at all.

    **It is not d(deflection)/d(wall thickness), and the difference matters.** A
    feature-tree parameter has no gradient at this tier: the mesh is
    regenerated from the SDF rather than morphed, so nothing relates the
    parameter to where the nodes went, and the discretisation moves in steps.
    Measured on a shelled box, a 0.1% and a 1% wall change left both counts
    untouched while a 10% change moved the element count -- so the derivative
    of the discretisation is either zero, ignoring the shape change, or taken
    across a mesh that is no longer the same assembly. The retained tet mesh is
    the fixed grid, for one solve, and the answer is per element of it.

    **One CG solve covers every element.** The adjoint is agnostic to parameter
    shape, so a 384-element fraction vector costs the linear solve a single
    scalar would — against 2N full re-solves for a finite-difference sweep.
    Measured against a re-solved central difference on the three
    largest-|gradient| elements: 0.169%, 0.683% and 0.079%.

    **The readout is a ranking, not a field.** A per-element colour channel is
    slice 2; this rides the existing quantities channel, so it reports the
    concentration of the field and names the strongest few elements with their
    centroids. The centroid is the half of a per-element answer that survives a
    mesh change.

    Refuses exactly what `_run_load_sensitivity` refuses, for the same reasons:
    no retained solve is the user not having done something yet, and a
    `tier2_p2` snapshot is a different node count that would mismatch vector
    lengths into a confidently wrong array rather than raising.
    """

    from ..report import TIER_ENVELOPES, fraction_sensitivity_quantities
    from ..sim.tier2 import fraction_gradient

    snapshot = record.last_solve
    if snapshot is not None:
        observe_mesh(snapshot.mesh)
    if snapshot is None:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "solve first — a fraction sensitivity is a derivative AT a "
                       "solved state, and nothing has been solved since the last edit",
        })
        return

    if snapshot.quality != "tier2":
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"the retained solve is {snapshot.quality!r}; fraction "
                       "sensitivity needs a `tier2` solve. The adjoint is assembled "
                       "at P1, and a P2 result has a different node count — "
                       "re-solve at Tier 2.",
        })
        return

    bcs = record.document.boundary_conditions()
    if not any(isinstance(bc, (AppliedLoad, AppliedPressure, Gravity)) for bc in bcs):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "nothing is loading this part, so it does not deform and "
                       "every element's sensitivity is zero. Add a Pressure, Load "
                       "or Gravity.",
        })
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": 1})

    def measure():
        # The law the retained solve actually used, taken as a PAIR. Passing
        # neither -- which this did until #161 -- assembles neo_hookean
        # against a Yeoh solve, so R(u*) != 0 and the route reports "not at
        # equilibrium, re-solve", which cannot help because re-solving
        # reproduces the same state. Every soft preset in this repo is yeoh.
        model, coeffs = snapshot.result.constitutive()
        return fraction_gradient(snapshot.mesh, bcs, snapshot.result,
                                 model=model, coeffs=coeffs)

    (gradients, report), solver_notes = await _run_in_worker(
        _capturing_solver_notes, measure)

    vertices = np.asarray(snapshot.mesh.vertices, dtype=float)
    centroids = vertices[np.asarray(snapshot.mesh.tets)].mean(axis=1)

    built = fraction_sensitivity_quantities(gradients, centroids, report,
                                            "peak deflection")
    notes = list(solver_notes)
    notes.append(
        f"One adjoint solve covered all {len(gradients)} elements: the adjoint does "
        "not care how many parameters there are, only how many degrees of freedom. "
        "A finite-difference sweep over the same elements would be "
        f"{2 * len(gradients)} full solves.")
    notes.append(
        "The fraction is a dimensionless multiplier on an element's elastic energy, "
        "1.0 everywhere in the solve this reads. It is NOT a wall thickness and NOT "
        "a mass density — this answers 'where should material be', not 'how thick "
        "should this wall be', which has no gradient at this tier because changing "
        "it remeshes.")
    notes.append(
        "Read the ranking before the magnitudes. A derivative at this tier carries "
        "several times the discretisation error of the deflection it differentiates "
        "— measured on a beam, between its two finest meshes the peak deflection "
        "moved 1.7% while its derivative moved 4.9% — and the element centroids are "
        "more stable across meshes "
        "than the values at them.")
    if not report.at_equilibrium:
        notes.append(
            f"The retained state is not at equilibrium (residual "
            f"{report.residual_norm:.4g} against a load scale of "
            f"{report.load_scale:.4g}), so the identity this rests on does not "
            "attach to it. Re-solve before acting on these numbers.")
    elif not report.trustworthy:
        notes.append(
            f"The adjoint linear solve stopped at a relative residual of "
            f"{report.linear_residual:.2g} after {report.iterations} iterations, "
            "which is above the bar this reports as trustworthy.")

    _retain_report(record, "Fraction sensitivity", "tier2", built, notes,
                   kind="fraction_sensitivity")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "fraction_sensitivity",
        "quantities": [q.to_dict() for q in built],
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier2"].to_dict(),
        "certifiable": bool(report.trustworthy and report.at_equilibrium),
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_load_sensitivity(websocket, record, params: dict, request_id) -> None:
    """How much more it deflects per kPa, per newton, per g — without solving again.

    The adjoint's first user. `sim/adjoint.py` has been correct and
    unreachable since it was written; PROBLEMS.md D1b lists it as one of the
    last rows where a subsystem exists and nothing in the app can call it, and
    `modulus_gradient` is still in that position. This is the same machinery
    pointed at the parameters a designer actually turns.

    **It costs zero solves.** Loads enter the Tier 2 potential only through
    `work = sum(forces * u)` and are built on the rest mesh, so the potential
    is exactly linear in each load parameter and `dR/dp` is a constant vector.
    One adjoint solve against the same `K` the solver used, then one dot
    product per load. What it replaces is a `2N`-solve finite-difference
    sweep — measured on a 250-node beam, the adjoint agreed with a central
    difference at h=2% to 0.077%.

    **It refuses more than it computes, and the two refusals differ.** A
    missing solve is the user not having done something yet. A `tier2_p2`
    snapshot is the analysis being unable to answer at all — `_assemble` is
    P1, so a P2 result has a different node count and would mismatch vector
    lengths somewhere downstream rather than raising. That is a confidently
    wrong number, which is worse than an error.
    """

    from ..report import TIER_ENVELOPES, load_sensitivity_quantities
    from ..sim.tier2 import load_gradient

    snapshot = record.last_solve
    if snapshot is not None:
        observe_mesh(snapshot.mesh)
    if snapshot is None:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "solve first — a load sensitivity is a derivative AT a solved "
                       "state, and nothing has been solved since the last edit",
        })
        return

    # `_assemble` is P1. A `tier2_p2` snapshot carries a different node count,
    # and handing it in would not raise — it would mismatch vector lengths
    # somewhere downstream and produce a confidently wrong number, which is
    # the failure mode #2 was rewritten for. Name the tier in the message so
    # the user knows what to re-run rather than what to avoid.
    if snapshot.quality != "tier2":
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"the retained solve is {snapshot.quality!r}; load sensitivity "
                       "needs a `tier2` solve. The adjoint is assembled at P1, and a "
                       "P2 result has a different node count — re-solve at Tier 2.",
        })
        return

    bcs = record.document.boundary_conditions()
    if not any(isinstance(bc, (AppliedLoad, AppliedPressure, Gravity)) for bc in bcs):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "nothing is loading this part, so there is no load to "
                       "differentiate. Add a Pressure, Load or Gravity.",
        })
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": 1})

    def measure():
        # No response argument: `load_gradient`'s default is the deflection of
        # the node that was peak in this very solve, in millimetres. Choosing
        # it there rather than here keeps it next to the free mask it needs.
        #
        # The model/coeffs pair is the #161 fix, and this site shipped with
        # the same omission in #86 -- the adjoint was assembling neo_hookean
        # against whatever law the part was actually solved with.
        model, coeffs = snapshot.result.constitutive()
        return load_gradient(snapshot.mesh, bcs, snapshot.result,
                             model=model, coeffs=coeffs)

    (gradients, contributions, report), solver_notes = await _run_in_worker(
        _capturing_solver_notes, measure)

    built = load_sensitivity_quantities(gradients, contributions, report,
                                        "peak deflection")
    notes = list(solver_notes)
    notes.append(
        "Computed without re-solving: the loads enter the energy linearly, so one "
        "adjoint solve against the stiffness the solver already built gives every "
        "load's derivative at once. A finite-difference sweep would be 2N full solves."
    )
    if not report.at_equilibrium:
        notes.append(
            f"The retained state is not at equilibrium (residual "
            f"{report.residual_norm:.4g} against a load scale of {report.load_scale:.4g}), "
            "so the identity this rests on does not attach to it. Re-solve before "
            "acting on these numbers.")
    elif not report.trustworthy:
        notes.append(
            f"The adjoint linear solve stopped at a relative residual of "
            f"{report.linear_residual:.2g} after {report.iterations} iterations, "
            "which is above the bar this reports as trustworthy.")

    _retain_report(record, "Load sensitivity", "tier2", built, notes,
                   kind="load_sensitivity")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "load_sensitivity",
        "quantities": [q.to_dict() for q in built],
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier2"].to_dict(),
        "certifiable": bool(report.trustworthy and report.at_equilibrium),
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_interface_strain(websocket, record, params: dict, request_id) -> None:
    """Strain where a soft part meets a rigid one -- Stage 3.

    Reuses the retained solve, as `strain_margin` does and for the same reason:
    the element connectivity never goes on the wire, so this has to run where
    the mesh is. One further solve at a second resolution, because the peak is a
    single-element extremum and PROBLEMS.md C3 records peak strain failing to
    converge and reversing under refinement.

    **The ranking is the product here, not the magnitude.** `share_of_part_peak`
    near 1.0 says the worst place in the part IS an interface, which is the case
    Stage 3 exists for; well below 1.0 says the part will fail somewhere else
    first and the interface is not the thing to redesign.
    """
    from ..report import TIER_ENVELOPES, Quantity, elongation_note
    from ..sim.interface import (DEFAULT_CONTRAST, SEVERE_CONTRAST,
                                 interface_strain)
    from ..sim.tetmesh import cell_elongation

    snapshot = record.last_solve
    if snapshot is not None:
        observe_mesh(snapshot.mesh)
    if snapshot is None:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "solve first -- interface strain is computed from a solved "
                       "configuration, and nothing has been solved since the last edit",
        })
        return

    field = record.document.compile()
    if getattr(field, "material", None) is None:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "this part has one material, so it has no interface. "
                       "Assign a second material or a gradient -- reporting every "
                       "element as an interface would be a confident answer to a "
                       "question the part does not pose.",
        })
        return

    threshold = float(params.get("contrast_threshold", DEFAULT_CONTRAST))
    total = 1
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def alternate():
        mesh = tetrahedralize(
            field, resolution=int(params.get("alternate_resolution",
                                             STRAIN_ALTERNATE_RESOLUTION)))
        solver = XPBDSolver(mesh, record.document.boundary_conditions(),
                            quality=snapshot.quality)
        solver.field = field
        result = solver.solve_to_rest(max_steps=int(params.get("max_steps", 60)))
        other = interface_strain(mesh.vertices, mesh.tets, result.positions,
                                 field.material, contrast_threshold=threshold)
        return other.peak

    other_peak, solver_notes = await _run_in_worker(_capturing_solver_notes, alternate)
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    try:
        report = interface_strain(
            snapshot.mesh.vertices, snapshot.mesh.tets, snapshot.result.positions,
            field.material, contrast_threshold=threshold,
            alternate_peak=other_peak)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    if not report.found:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"no element spans a modulus ratio of {threshold:g}x or "
                       "more. The part has a material field but no contrast sharp "
                       "enough to be an interface at this threshold -- lower it, or "
                       "read this as the part having no soft-rigid boundary.",
        })
        return

    built = [
        Quantity(
            name="peak strain at an interface",
            value=float(report.peak),
            unit="strain",
            basis=(f"worst of {len(report.elements)} elements spanning a modulus "
                   f"ratio of {threshold:g}x or more; a second resolution "
                   f"measured {other_peak:.4g}"),
            trustworthy=bool(report.magnitude_trustworthy),
            location=tuple(float(v) for v in report.location),
        ),
        Quantity(
            name="share of the part's own peak",
            value=float(report.share_of_part_peak),
            unit="ratio",
            basis=("interface peak over whole-part peak. Near 1.0 the worst place "
                   "in the part is an interface; well below it the part fails "
                   "somewhere else first and the interface is not what to redesign"),
            # A ratio of two peaks from ONE mesh. Both numerator and denominator
            # move under refinement, and there is no measurement here of whether
            # they move together, so this is unchecked rather than verified.
            trustworthy=None,
        ),
        Quantity(
            name="worst modulus contrast",
            value=float(report.worst_contrast),
            unit="ratio",
            basis=("largest Young's modulus ratio across any single element, "
                   "evaluated at its four vertices rather than its centroid -- a "
                   "centroid sits mid-blend and reports the interpolated value "
                   "that hides the jump"),
            trustworthy=True,
        ),
    ]
    quantities = [q.to_dict() for q in built]

    notes = [
        "A linear tet cannot represent a strain discontinuity. At a modulus jump "
        "the soft side stretches and the rigid side does not, and one linear "
        "element spanning that jump carries a single constant strain -- so this "
        "reports a volume-weighted smear of both sides and under-states the soft "
        "side's peak. Refining makes the smeared elements smaller and never "
        "removes the smearing, because every mesh has elements on the boundary.",
        "The interface has a width this project chose, not one the design has. "
        "`MaterialField` blends by weight, so a narrower blend concentrates the "
        "same contrast into fewer elements and raises this number. Comparing two "
        "parts blended differently compares the blends.",
        "What survives both is the ranking and the location: which interface is "
        "the worst one and where it sits. That is what a design change acts on.",
    ]
    if report.severe:
        notes.append(
            f"Contrast reaches {report.worst_contrast:.3g}x, past the "
            f"{SEVERE_CONTRAST:.0f}x where the stiff side is effectively rigid. "
            "Essentially all the displacement a spanning element sees belongs to "
            "its soft half while the element reports one averaged strain, so the "
            "smear is not a correction here -- it is most of the answer.")
    if not report.magnitude_trustworthy:
        notes.append(
            f"The two resolutions disagree ({report.peak:.4g} against "
            f"{other_peak:.4g}), so the magnitude may not be quoted. Peak strain "
            "does not converge on Tier 1 and reverses under refinement; at an "
            "interface it is worse, because the element is also smearing a "
            "discontinuity.")
    notes.append(
        "`library.gripper` already says what this is for: a sharp re-entrant "
        "corner between a rigid palm and a compliant finger is where the part "
        "tears first, and it is also where a mold traps.")
    outside = elongation_note(cell_elongation(snapshot.mesh.vertices))
    if outside:
        notes.append(outside)
    notes.extend(solver_notes)

    _retain_report(record, "Interface strain", "tier1", built, notes,
                   kind="interface_strain")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "interface_strain",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["tier1"].to_dict(),
        "certifiable": bool(report.magnitude_trustworthy),
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_material_fit(websocket, record, params: dict, request_id) -> None:
    """Legacy raw-array fitting, preserving its session-only material names.

    **The trust gating is the product here, not the coefficients.** This module
    measured its own failure modes and they are not subtle: with 2% measurement
    noise a Yeoh fit reproduces the data to 3% while `C20` is 44% wrong; eleven
    distinct Ogden local minima all sat inside the residual threshold carrying
    wrong coefficients; and a Yeoh fit to uniaxial data alone reproduces
    uniaxial to 1.7% and **equibiaxial to 16.2%** while passing every other
    check. So `is_trustworthy`, `well_determined`, `start_agreement` and the
    covered modes all travel with the numbers. A caller handed coefficients
    alone would quote them.

    The material-batch API/UI provides CSV preview, immutable source revisions,
    durable fit records and explicit review. This existing JSON-array entry
    remains available for callers that do not use that catalog workflow.
    """
    from ..materials.fit import (DEFORMATION_MODES, MAX_RELATIVE_RESIDUAL,
                                 MIN_USEFUL_STRETCH, fit_modes,
                                 material_from_fit)
    from ..report import Quantity, TIER_ENVELOPES

    model = params.get("model", "yeoh")
    # No default when persisting. `"fitted material"` for every unnamed fit
    # meant a second fit silently replaced the first while the response
    # reported it as persisted -- and a fitted law is a claim about one
    # physical batch, so quietly overwriting one with another is the exact
    # confusion this module exists to end.
    name = params.get("name") or ("" if params.get("persist") else "fitted material")
    if params.get("persist") and name:
        from ..materials.model import PRESETS
        if name in PRESETS:
            await websocket.send_json({
                "type": "error", "request_id": request_id,
                "message": f"`{name}` is a preset key, and a fitted material is "
                           "resolved before presets are -- persisting under that "
                           "name would silently replace the datasheet material "
                           "in every comparison, including the default one the "
                           "Compare button uses. Name it for the batch instead, "
                           f"e.g. `{name}-batch-1`.",
            })
            return
    if params.get("persist") and not name:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "persisting a fit needs a `name`. A fitted law describes "
                       "one batch of one material, and an unnamed one would "
                       "overwrite whatever was fitted before it.",
        })
        return

    # Two shapes: one curve, or several modes at once. `fit_modes` is worth the
    # extra path -- a law reproduces the modes it saw far better than the ones
    # it did not, and fitting several at once is the only way to be trusted
    # outside the one that was pulled.
    modes_in = params.get("modes")
    curve = params.get("stretch"), params.get("stress")

    try:
        if modes_in:
            unknown = sorted(set(modes_in) - set(DEFORMATION_MODES))
            if unknown:
                raise ValueError(
                    f"unknown deformation mode(s) {unknown}; use "
                    f"{sorted(DEFORMATION_MODES)}")
            data = {m: (list(v["stretch"]), list(v["stress"]))
                    for m, v in modes_in.items()}
            fit = await _run_in_worker(
                fit_modes, data, model, name,
                int(params.get("ogden_terms", 2)),
                int(params.get("starts", 24)), int(params.get("seed", 0)))
        elif all(c is not None for c in curve):
            # Through `fit_modes`, not `fit_uniaxial`. `fit_uniaxial` supports
            # neo_hookean and yeoh only, so `model="ogden"` on the plain
            # stretch/stress path -- the shape this route's docstring makes the
            # headline case -- failed with "unsupported model", which reads as
            # "this project has no Ogden" when it has `fit_ogden`. Worse, it put
            # `start_agreement` and the degenerate/at-bounds/redundant notes out
            # of reach for the only data shape anyone actually has, while the
            # docstring cites Ogden's eleven local minima as the headline
            # justification for the whole trust layer.
            #
            # `fit_modes` with one mode is the same least-squares solve for the
            # linear laws and routes Ogden to the same search `fit_ogden` wraps.
            fit = await _run_in_worker(
                fit_modes, {"uniaxial": (list(curve[0]), list(curve[1]))},
                model, name, int(params.get("ogden_terms", 2)),
                int(params.get("starts", 24)), int(params.get("seed", 0)))
        else:
            await websocket.send_json({
                "type": "error", "request_id": request_id,
                "message": "a fit needs data: either `stretch` and `stress` "
                           "arrays, or a `modes` object mapping each mode to "
                           "{stretch, stress}. Stretch is L = 1 + strain, so 2.0 "
                           "is 100% strain, and stress is engineering stress in "
                           "pascals -- force over the ORIGINAL cross-section, "
                           "which is what a test machine reports.",
            })
            return
    except (ValueError, KeyError, TypeError) as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    determined = fit.well_determined
    built = [
        Quantity(
            name="relative residual",
            value=float(fit.relative_residual),
            unit="ratio",
            basis=(f"RMS of fitted minus measured stress over RMS of measured, "
                   f"against a {MAX_RELATIVE_RESIDUAL:.2f} limit. This says the "
                   "curve is reproduced; it does not say the coefficients are "
                   "determined"),
            trustworthy=bool(fit.relative_residual <= MAX_RELATIVE_RESIDUAL),
        ),
        Quantity(
            name="Young's modulus implied by the fit",
            value=float(fit.youngs_modulus),
            unit="Pa",
            basis=("6*C10 for an incompressible solid, not 2*C10 -- a factor of "
                   "three that is easy to lose and silently triples every "
                   "stiffness. Taken from the fitted law so the small-strain "
                   "number and the large-strain curve are one material"),
            trustworthy=bool(fit.is_trustworthy),
        ),
        Quantity(
            name="max stretch in the data",
            value=float(fit.max_stretch),
            unit="L",
            basis=(f"below {MIN_USEFUL_STRETCH} a uniaxial test says nothing "
                   "about the curve's shape -- every hyperelastic law is linear "
                   "near the origin, so a fit to small-strain data alone is "
                   "fitting one number and inventing the rest"),
            trustworthy=bool(fit.max_stretch >= MIN_USEFUL_STRETCH),
        ),
    ]
    for key, value in fit.coeffs.items():
        sigma = (fit.uncertainty or {}).get(key)
        built.append(Quantity(
            name=key,
            value=float(value),
            unit="Pa" if key.startswith(("C", "mu")) else "",
            basis=("one-sigma from the least-squares covariance; well-determined "
                   "means that sigma is inside 10% of the value. A good residual "
                   "means the curve is reproduced, not that this number is "
                   "measured -- at 2% noise a Yeoh fit reproduced its data to 3% "
                   "with C20 44% wrong"),
            trustworthy=bool(determined.get(key, False)),
            uncertainty=(float(sigma) if sigma is not None
                         and np.isfinite(sigma) else None),
        ))
    quantities = [q.to_dict() for q in built]

    notes = [
        f"Fitted {fit.model} to {fit.n_points} points over "
        f"{', '.join(fit.modes)}.",
        "The CURVE is the result; the individual coefficients often are not. "
        "Read `well_determined` before quoting any of them -- the higher-order "
        "terms are nearly collinear over a finite stretch range, so they trade "
        "off against each other while reproducing the data.",
    ]
    uncovered = [m for m in DEFORMATION_MODES if not fit.covers(m)]
    if uncovered:
        notes.append(
            f"Not fitted to {', '.join(uncovered)}. Predicting an uncovered mode "
            "is extrapolation across deformation space, not interpolation along "
            "a curve: a Yeoh fit to uniaxial data alone reproduces uniaxial to "
            "1.7% and equibiaxial to 16.2% while passing every other check here.")
    if fit.start_agreement is not None:
        notes.append(
            f"{fit.start_agreement:.0%} of random restarts reached this residual. "
            "The Ogden search has local minima and the residual does not "
            "distinguish them -- eleven distinct minima on clean data all sat "
            "inside the residual threshold carrying wrong coefficients.")
    if fit.degenerate_terms:
        notes.append(
            "Two term exponents collapsed together, so the model is carrying "
            "parameters the data does not support. Fit fewer terms.")
    if fit.at_bounds:
        notes.append(
            "A parameter is sitting on its bound, which means the optimiser "
            "wanted to keep going and the data stopped identifying it.")
    if fit.redundant_terms:
        notes.append(
            "A term carries essentially no weight, so its exponent is arbitrary "
            "and the model has more terms than the data supports.")
    if not any(determined.values()):
        notes.append(
            "NO coefficient is well determined. The curve may still be usable -- "
            "that is what `relative residual` says -- but nothing here is a "
            "measured material property.")

    # Persisting is the step that makes fitting worth doing: without it the fit
    # is a number on a screen and every solve still runs on a datasheet modulus.
    persisted = None
    if params.get("persist"):
        try:
            material = await _run_in_worker(
                material_from_fit, fit, name,
                float(params.get("nu", 0.499)), float(params.get("rho", 1070.0)),
                bool(params.get("strict", True)))
        except ValueError as exc:
            notes.append(f"Not persisted: {exc}")
        else:
            if name in record.fitted_materials:
                notes.append(f"Replaced the fit previously persisted as `{name}`.")
            record.fitted_materials[name] = FittedMaterial(
                material=material, modes=tuple(fit.modes),
                trustworthy=bool(fit.is_trustworthy),
                relative_residual=float(fit.relative_residual),
                failure_reason=fit.failure_reason or "")
            if not fit.is_trustworthy:
                notes.append(
                    f"PERSISTED DESPITE FAILING ITS OWN CHECKS, because "
                    "`strict` was false. `material_from_fit` refuses this "
                    "normally on the grounds that the resulting Material would "
                    "be indistinguishable from a good one downstream. It is not "
                    "indistinguishable here -- the mark travels with it and any "
                    "comparison naming it will refuse to certify -- but nothing "
                    "downstream of a solve knows the difference.")
            persisted = name
            notes.append(
                f"Persisted as `{name}`. **Name it in a material comparison** to "
                "solve the part in this law -- that is where a fitted material "
                "reaches a solve. This raw-array name lasts for the current server "
                "session. Use the material-batch workflow for durable datasets "
                "and fit records. A `MaterialAssign` node still resolves presets only.")
            notes.append(
                f"Poisson's ratio is {params.get('nu', 0.499)} -- a real "
                "silicone's, not the solver's working cap of 0.45. The material "
                "describes the material; the tiers apply their own cap for "
                "conditioning.")

    # `fit`, not `tier1`. There is no solver in this path -- it is one
    # least-squares solve -- so shipping the XPBD envelope told the reader the
    # result was 0.36-0.56 of closed form against an analytic cantilever, with
    # caveats about substep counts, for a fit whose residual measured 1e-16.
    _retain_report(record, f"Material fit: {name}", "fit", built, notes,
                   kind="material_fit")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "material_fit",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["fit"].to_dict(),
        # `is_trustworthy` certifies the CURVE, not the coefficients, and this
        # module says so directly. A caller acting on a fit is usually acting on
        # the curve -- solving with the material -- so that is what gates here,
        # with `well_determined` carried per coefficient for anyone quoting one.
        "certifiable": bool(fit.is_trustworthy),
        "persisted": persisted,
        "notes": notes,
        "retained": list(record.reports),
    })


#: Nodes the rod reduction uses by default.
#:
#: `rod.DEFAULT_SEGMENTS` is 24, giving 25 nodes -- the count the analytic
#: cantilever test measures at, so the envelope's band describes this
#: discretisation and not some other one. Mirrored here rather than imported
#: so a change to either is visible as a change; a test pins them equal.
ROD_SEGMENTS = 24


async def _run_cavity_load(websocket, record, params: dict, request_id) -> None:
    """Every sealed void, its extent, and the external head it takes at depth.

    THE HALF OF A BLOCKED QUESTION THAT IS NOT BLOCKED. `PRODUCT.md` Stage 3
    lists "Sealed unpressurized cavity flagging, since those collapse at
    depth", and `depth.py` records why it stopped: whether a wall crushes is a
    shell-buckling question needing a measured modulus, and this project has
    none (Mary, 2026-09-13). But "will it survive" and "what load does it see"
    are different questions, and only the first needs material data. This
    answers the second and REFUSES the first in those words.

    **The load is not the risk, and that is this route's main obligation.** A
    thick-walled small cavity and a thin-walled large one at the same depth see
    the SAME differential and behave completely differently. Ordering these
    rows by pressure is not a risk ranking, and nothing here says which void
    fails first.

    **The differential is `rho*g*D` exactly, and it is an UPPER BOUND.** A void
    sealed at one atmosphere and held rigid sees `atm + rho*g*D` outside
    against `atm` inside -- the atmospheres cancel identically, leaving the
    hydrostatic head. That is `depth.hydrostatic_pressure`, already tested. It
    is the MOST the void can see: a wall that deflects compresses the gas and
    lowers the difference, and how much it deflects is the refused question.

    **`DepthEnvelope` is deliberately not reused.** `depth.py`'s `_check_design`
    raises on a zero design gauge -- "A boundary condition at 0 kPa is not a
    driven chamber" -- and relaxing that would be worse than useless here:
    `suction` is `design < 0`, so an unpressurised void would read as a
    pressure chamber; `cancelled` would be True at every depth INCLUDING THE
    SURFACE; and `load_factor` divides by `abs(design)`.

    **It cannot tell a pressurised chamber from a plain void**, and says so
    rather than implying otherwise. Matching a cavity to a pressure boundary
    condition is a three-valued question -- the workhorse `half_space` selector
    contains every cavity on its side -- and no seed document carries an
    `AppliedPressure` to test such a match against. A driven chamber's own
    figure is the `depth_envelope` route's `effective_gauge`, which is correct.

    **Two grids, and when they disagree BOTH lists ship.** Each grid labels its
    cavities independently, so labels are grid-local and `Cavity` carries
    nothing that survives a change of grid. Volume rank and centroid proximity
    both invent a correspondence in exactly the case the gate is for, and
    nearest-centroid pairs a jacket to the chamber it wraps. Three cavities at
    one resolution and two at the other IS the answer.
    """
    from ..report import TIER_ENVELOPES, Quantity
    from ..depth import hydrostatic_pressure, incompressible_depth_limit
    from ..measure import displaced_volume
    from ..waterline import FRESH_WATER_KG_M3, SEA_WATER_KG_M3

    try:
        depth_m = float(params.get("depth_m", 0.0))
    except (TypeError, ValueError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"`depth_m` must be a number; got {params.get('depth_m')!r}."})
        return
    if depth_m < 0.0:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"`depth_m` must be at or below the surface; got "
                       f"{depth_m}. Zero is a real input and means no load."})
        return

    # #295 WAS HERE: this read `water` and NEVER `water_density_kg_m3`, so
    # `named.get(water, FRESH)` quietly handed back fresh water for any
    # density a caller asked for -- and for a requested zero or a negative,
    # neither of which it refused. The head then shipped `trustworthy=True`
    # with a basis line naming 998.2, so the payload stated the substitution
    # and gave the reader no reason to doubt the figure beside it.
    try:
        density = _water_params(params)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    resolutions = params.get("resolutions") or MASS_RESOLUTIONS
    try:
        coarse_res, fine_res = (int(r) for r in resolutions)
    except (TypeError, ValueError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "`resolutions` must be two integers, coarse then fine."})
        return
    if coarse_res < 8 or fine_res <= coarse_res:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"resolutions must rise and start at 8 or more; got "
                       f"{coarse_res} then {fine_res}."})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": 2})

    def run():
        field = record.document.compile()
        return (displaced_volume(field, resolution=coarse_res),
                displaced_volume(field, resolution=fine_res))

    try:
        (coarse, fine), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 2, "total": 2})

    head_pa = hydrostatic_pressure(depth_m, density)
    # PAST THIS DEPTH `rho*g*D` IS NO LONGER AN UPPER BOUND, AND THE BASIS
    # BELOW WOULD BE WRONG IN THE UNSAFE DIRECTION. `depth.py` states it:
    # water is compressible, so the real column is heavier than the formula
    # says and the formula UNDER-predicts. `_run_depth_envelope` already gates
    # on exactly this; this route shipped without the guard until rule 11
    # measured that "the MOST the void can see" reverses past the limit.
    limit_m = incompressible_depth_limit(density)
    incompressible = depth_m <= limit_m
    counts_agree = len(coarse.cavities) == len(fine.cavities)
    basis = (f"enclosed voids by SDF sign on a cell-centred grid, {fine_res} "
             f"cells along the longest axis against {coarse_res}; water at "
             f"{density:g} kg/m^3, a datasheet value — nothing in this project "
             f"is measured")

    built = [
        Quantity(name="external head at depth", value=head_pa / 1000.0, unit="kPa",
                 basis=f"rho*g*D at {depth_m:g}m — the differential across a "
                       f"void sealed at one atmosphere, since the atmospheres "
                       f"cancel exactly. "
                       + (f"An UPPER BOUND: a wall that deflects compresses "
                          f"the gas and lowers the difference. "
                          if incompressible else
                          f"NOT an upper bound at this depth: past "
                          f"{limit_m:.4g}m water's own compression makes the "
                          f"real column heavier than rho*g*D, so this "
                          f"UNDER-predicts. ")
                       + f"This figure is a property of the water and the "
                       f"depth ALONE and does not depend on the grid; {basis}",
                 trustworthy=incompressible),
        Quantity(name="sealed cavities found", value=float(len(fine.cavities)),
                 unit="",
                 basis=f"connected components of the enclosed-void mask at "
                       f"{fine_res}; the coarse grid found "
                       f"{len(coarse.cavities)}; {basis}",
                 trustworthy=counts_agree,
                 uncertainty=float(abs(len(fine.cavities) - len(coarse.cavities)))),
    ]

    for rank, cavity in enumerate(fine.cavities, start=1):
        lo, hi = cavity.bounds_mm
        span = tuple(h - l for l, h in zip(lo, hi))
        built.append(Quantity(
            name=f"cavity {rank} volume", value=cavity.volume_mm3, unit="mm^3",
            basis=f"void fraction summed over the component, so the cavities "
                  f"sum to the envelope's addition exactly. SYSTEMATICALLY LOW "
                  f"and first-order in cell size — measured against an analytic "
                  f"cavity at -3.03% at resolution 64 and -2.06% at 96. Extent "
                  f"{span[0]:.3g} x {span[1]:.3g} x {span[2]:.3g}mm about "
                  f"({cavity.centroid_mm[0]:.4g}, {cavity.centroid_mm[1]:.4g}, "
                  f"{cavity.centroid_mm[2]:.4g}); the extent is cell CENTRES so "
                  f"it is short by up to half a cell a face, and the centroid "
                  f"is the void's centre of mass and may be a point of the "
                  f"SOLID on a non-convex cavity; {basis}",
            trustworthy=counts_agree,
            location=cavity.centroid_mm))

    quantities = [q.to_dict() for q in built]

    notes = list(solver_notes)
    if not fine.cavities:
        notes.append(
            "NO SEALED CAVITY WAS FOUND, which is not the same as there being "
            "none. A void whose wall is thinner than a cell leaks into the "
            "outside and vanishes from this list entirely — it changes the "
            "VERDICT here, not a number. Raise the resolution before reading "
            "this as a part with no voids.")
    else:
        notes.append(
            f"{len(fine.cavities)} sealed void(s) each take "
            f"{head_pa / 1000.0:.4g} kPa of external differential at "
            f"{depth_m:g}m. THAT IS THE LOAD, NOT THE RISK. A thick-walled "
            "small cavity and a thin-walled large one see the same number and "
            "behave completely differently; nothing here says which fails "
            "first, or that any of them fails at all.")

    if not incompressible:
        notes.append(
            f"BELOW {limit_m:.4g}m THE HEAD ABOVE UNDER-REPORTS. `rho*g*D` "
            f"assumes water does not compress; it does, so the real column at "
            f"{depth_m:g}m is heavier than this figure says. Every other "
            "sentence here calls the differential an upper bound, and past "
            "this depth that direction reverses. Nothing in this project is "
            "meant for that depth, and the figure is marked unverified.")

    notes.append(
        "WHETHER A WALL SURVIVES IS NOT ANSWERED AND CANNOT BE HERE. That is a "
        "shell-buckling question needing a measured modulus, and this project "
        "has no measured material. This route reports the load a void takes "
        "and stops there, exactly as the `depth_envelope` route does: a "
        "pressure that exceeds a chamber's design gauge does not mean the part "
        "fails, and nothing in either route says it does.")

    notes.append(
        "THIS TOOL CANNOT TELL A PRESSURISED CHAMBER FROM A PLAIN VOID. Every "
        "enclosed void is listed, and a chamber held at a design pressure is "
        "not under this differential — it is under what the `depth_envelope` "
        "analysis reports as the effective gauge. If this part has a driven "
        "chamber, the rows above are the load on the voids that chamber does "
        "NOT pressurise, and you are the one who knows which those are.")

    if not counts_agree:
        notes.append(
            f"THE TWO GRIDS DISAGREE ON HOW MANY VOIDS THERE ARE: "
            f"{len(coarse.cavities)} at resolution {coarse_res} against "
            f"{len(fine.cavities)} at {fine_res}. Both lists are the answer and "
            "neither is a correction of the other. They are not matched up "
            "because there is nothing to match them by — each grid labels its "
            "own components, and pairing by volume or by nearest centroid would "
            "invent a correspondence precisely where one is missing. The rows "
            f"above are the {fine_res} grid's.")
    elif fine.wall_unresolved or coarse.wall_unresolved:
        notes.append(
            "A WALL IS UNRESOLVED AT ONE OF THESE RESOLUTIONS, so a void may be "
            "leaking into the outside and missing from this list. The counts "
            "agreeing does not settle it — two grids can miss the same thin "
            "wall and agree on the wrong answer.")
    else:
        notes.append(
            "Both grids found the same number of voids and neither reported an "
            "unresolved wall. THAT IS NOT A GUARANTEE THE LIST IS COMPLETE: a "
            "void only one or two cells across, behind a wall thinner than a "
            "cell, goes missing from the sign mask AND from the conservative "
            "one at the same time, so both gates stay silent together. Read "
            "this as 'nothing contradicted the list', not as 'this is every "
            "void'.")

    certifiable = bool(counts_agree and not fine.wall_unresolved
                       and incompressible)

    _retain_report(record, "Cavity load", "geometry", built, notes,
                   kind="cavity_load")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "cavity_load",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["geometry"].to_dict(),
        "certifiable": certifiable,
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_buoyancy(websocket, record, params: dict, request_id) -> None:
    """Does it sink, and which way up does it hang — held fully submerged.

    `PRODUCT.md:119` asks for centre-of-buoyancy against centre-of-mass with a
    righting-moment readout. It became near-term when the target morphology was
    answered as a swimmer rather than a gripper, and it is built on the mass
    readout `_run_mass_properties` added, whose own docstring names this as the
    thing it would be wrong for.

    **The displaced volume is the ENVELOPE, not the solid.** A submerged body
    pushes aside everything inside its outer watertight surface, sealed
    gas-filled cavities included. `mass_properties` measures the solid. Using
    its centroid as the centre of buoyancy is not a small error: centroid and
    centre of mass are the same integral differing only by the density weight,
    so on any uniform-material part they coincide exactly and the separation
    comes out zero — "neutrally stable" for every single-material part in the
    repo. Measured on a test cube with a sealed cavity: +0.1006mm from the
    envelope against -0.0000mm from the solid.

    **Both cavity readings are reported, because the tool cannot tell which is
    meant.** Whether a chamber is flooded or sealed is a design fact, and
    sealed-cavity flagging is itself an unbuilt Stage 3 item. On a part with no
    enclosed void the two agree and the distinction collapses.

    **Two grids, and the gap is the uncertainty**, exactly as the mass readout
    does and for the same reason: a geometric integral has no solver to ask
    whether it converged.

    **Hydrostatics, not fluid physics.** Nothing here changes a solve, so
    `describe.py`'s verdict that a submerged part is SOLVED as a part in air
    stands, and thrust and swim speed stay `unmodelled`. Added mass is the
    dominant term for a soft body accelerating in water and is still absent.

    **Rest configuration only.** A righting moment on a body that has rotated
    needs the deformed centre of mass. This is the part as drawn.
    """
    from ..buoyancy import FRESH_WATER_KG_M3, GRAVITY_M_S2, buoyancy
    from ..report import TIER_ENVELOPES, Quantity

    resolutions = params.get("resolutions") or MASS_RESOLUTIONS
    try:
        coarse_res, fine_res = (int(r) for r in resolutions)
    except (TypeError, ValueError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "`resolutions` must be two integers, coarse then fine — "
                       "the gap between them is what makes the number "
                       "certifiable or not.",
        })
        return
    if coarse_res < 8 or fine_res <= coarse_res:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"resolutions must rise and start at 8 or more; got "
                       f"{coarse_res} then {fine_res}.",
        })
        return

    # THE MIRROR OF #295: this read `water_density_kg_m3` and never `water`,
    # so a caller asking for sea water BY NAME got fresh water with no error,
    # and `water="brine"` was accepted without comment. The `is None` lesson
    # this route learned the hard way now lives in `_water_params`, along with
    # the two checks it never had.
    try:
        density = _water_params(params)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return
    flooded = bool(params.get("cavities_flooded", False))
    up = tuple(params.get("up") or (0.0, 0.0, 1.0))
    bounds = params.get("bounds")
    if bounds is not None:
        bounds = (tuple(bounds[0]), tuple(bounds[1]))

    total = 2
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def run():
        field = record.document.compile()
        common = dict(bounds=bounds, water_density_kg_m3=density, up=up,
                      cavities_flooded=flooded)
        return (buoyancy(field, resolution=coarse_res, **common),
                buoyancy(field, resolution=fine_res, **common))

    try:
        (coarse, fine), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        # No material, or bounds a coarse lattice never saw. Both messages say
        # what to do, so they are forwarded rather than turned into a number.
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    def gap(attribute):
        return abs(float(getattr(fine, attribute)) - float(getattr(coarse, attribute)))

    reading = "flooded" if fine.cavities_flooded else "sealed"
    basis = (f"cell-centred grid with a partial-cell fraction, {fine_res} cells "
             f"along the longest axis, against {coarse_res}; cavities taken as "
             f"{reading}; water at {fine.water_density_kg_m3:g} kg/m^3, a "
             f"datasheet value — nothing in this project is measured")

    # Each quantity is gated on ITS OWN two-grid gap and on containment, the way
    # `_run_mass_properties` does. An earlier version computed every gap and then
    # took trust from `contained` alone, which let a net force of 0.0192 N with
    # an uncertainty of 0.0296 N -- a band spanning zero, so "does it sink" was
    # undetermined -- ship marked trustworthy.
    #
    # VOLUME takes a relative test, like the mass readout's.
    #
    # NET FORCE and SEPARATION are SIGNED, and each has taken three wrong gates
    # already, so the reasoning is written out rather than left in the diff.
    #
    #   v1  trust came from `contained` alone and every gap computed here was
    #       ignored. A net force of 0.0192 N +/- 0.0296 N shipped certifiable.
    #   v2  net force was gated against the WEIGHT, on the reasoning that a
    #       near-neutral part has a net near zero and a relative test divides by
    #       nothing. True, and an unrelated scale tests nothing: a part 0.05%
    #       off neutral passed with an allowance 19x its own gap. A swimmer is
    #       ballasted near-neutral on purpose.
    #   v3  both were gated on "the uncertainty band does not span zero". Right
    #       for net force. Wrong for separation, twice over. A uniform part with
    #       no cavity has a STRUCTURAL zero separation -- centroid and centre of
    #       mass are the same integral -- so both sides are float noise and the
    #       test decides on rounding residue: a sphere came out False with a
    #       nonsense note, a box True, 1e-17 apart. And a leaking cavity gives
    #       coarse 1.4e-15 against fine 0.3057, a 14-order disagreement about
    #       whether the part hangs upright, whose band misses zero by 1.4e-15 --
    #       so it passed, where the absolute 0.05mm gate v3 replaced had caught
    #       it.
    #
    # The rule below is the first that gets all of those right: compare the gap
    # against the LARGER of the two magnitudes, and treat both grids agreeing
    # within a float-noise floor as converged on a structural zero. Comparing
    # against the larger is what catches the leaking cavity -- the fine value
    # alone cannot see that the coarse one is noise.
    # Extracted to `_buoyancy_convergence` so `ballast_trim` inherits this rule
    # rather than carrying a second copy. Every ballast figure is derived from
    # the net force and the separation, so it has to be gated on exactly what
    # gates those -- and a second copy of a gate that has already been rewritten
    # four times is how the copies drift apart.
    convergence = _buoyancy_convergence(coarse, fine)
    volume_gap = convergence.volume_gap
    volume_converged = convergence.volume_converged
    net_gap = convergence.net_gap
    net_converged = convergence.net_converged
    separation_gap = convergence.separation_gap
    separation_converged = convergence.separation_converged
    moment_gap = convergence.moment_gap
    settled = convergence.settled
    built = [
        Quantity(
            name=f"displaced volume ({reading})",
            value=float(fine.displaced_mm3),
            unit="mm^3",
            basis=basis,
            uncertainty=volume_gap,
            trustworthy=bool(settled and volume_converged),
        ),
        Quantity(
            name="net downward force",
            value=float(fine.net_downward_force_n),
            unit="N",
            basis=(f"weight minus buoyancy, both at {GRAVITY_M_S2} m/s^2. "
                   f"POSITIVE SINKS. Weight {fine.weight_n:.4g} N against "
                   f"buoyancy {fine.buoyant_force_n:.4g} N. " + basis),
            uncertainty=net_gap,
            trustworthy=bool(settled and net_converged),
        ),
        Quantity(
            name="centre of buoyancy above centre of mass",
            value=float(fine.separation_mm),
            unit="mm",
            basis=("signed along `up`. POSITIVE IS STABLE: a SUBMERGED body "
                   "rights itself when its centre of buoyancy sits above its "
                   "centre of mass. That is the opposite of the floating-hull "
                   "rule — there is no waterplane, so the metacentre sits at "
                   "the centre of buoyancy. Rest configuration: a body that "
                   "has rotated has a different centre of mass. " + basis),
            uncertainty=separation_gap,
            trustworthy=bool(settled and separation_converged),
        ),
        Quantity(
            name="righting moment at small tilt",
            value=float(fine.righting_moment_n_mm_per_rad),
            unit="N.mm per radian",
            basis=("buoyant force times the separation, taken ABOUT THE CENTRE "
                   "OF MASS — a pure couple only when the part is neutrally "
                   "buoyant, since otherwise it also accelerates and the "
                   "moment depends on the reference point. " + basis),
            uncertainty=moment_gap,
            # Buoyant force times separation. The buoyant force is
            # rho*g*displaced, so `volume_converged` IS the gate on it -- not
            # `net_converged`, which is a different quantity and gated on its
            # own sign. An earlier comment here said "the two above", naming the
            # net force, which is not what this tests.
            trustworthy=bool(settled and separation_converged and volume_converged),
        ),
    ]

    notes = list(solver_notes)
    notes.append(
        "Fully submerged. A FLOATING part is a different calculation — its "
        "centre of buoyancy is the centroid of the submerged portion only — "
        "and the `waterline` analysis reports that position and a sampled "
        "small-angle metacentric height, with its own qualification checks. "
        "The submerged separation reported here is not a floating stability test.")
    notes.append(
        "Hydrostatics, not fluid physics. This changes no solve: a submerged "
        "part is still solved exactly as a part in air, with no added mass and "
        "no drag, and added mass is the dominant term for a soft body "
        "accelerating in water. A part this calls stable may still be "
        "unswimmable.")
    notes.append(
        "Rest configuration. Mass does not change when a part deforms; the "
        "centre of mass does, and a righting moment on a body that has already "
        "rotated needs the deformed one.")
    if fine.cavity_count:
        notes.append(
            f"{fine.cavity_count} enclosed cavity(s) found, {fine.cavity_volume_mm3:.4g} "
            f"mm^3 in total, taken as {reading}. Whether a chamber is flooded or "
            f"sealed is a design fact this tool cannot see, so both readings are "
            f"available — re-run with `cavities_flooded` to see the other bound. "
            f"The CAVITY figure is systematically low and first-order in cell size "
            f"(about 3.8% at resolution 48 on a test sphere); the displaced volume "
            f"it feeds is far more accurate and is not one-signed, running high on "
            f"coarse grids and low on fine ones.")
    else:
        notes.append(
            "No enclosed cavity found, so the flooded and sealed readings are the "
            "same number.")

    # UNCONDITIONAL, and it was not. An earlier version put this only on the
    # no-cavity branch, so a part with one detectable chamber and a second
    # thin-walled one got no cell size and no warning -- and the chamber it DID
    # find read as confirmation. A hollow swimmer takes that branch by
    # construction, which is the morphology this feature was built for.
    notes.append(
        f"The sampling cell here is {fine.cell_mm:.4g} mm, and that is the only "
        f"guard on a missed cavity. A wall thinner than about one cell leaks: the "
        f"flood fill reaches the cavity from outside, finds nothing, and reports a "
        f"sealed part as solid. The two-grid gap does NOT catch it — measured, a "
        f"0.1mm wall leaks at BOTH default grids and ships 51% low marked as "
        f"converged. Compare this cell against the thinnest wall in the design.")
    for label, converged, size, unit in (
            ("displaced volume", volume_converged, volume_gap, "mm^3"),
            ("net downward force", net_converged, net_gap, "N"),
            ("centre-of-buoyancy separation", separation_converged, separation_gap, "mm")):
        if not converged:
            notes.append(
                f"The two grids disagree on {label} by {size:.4g} {unit}, past "
                f"what this project calls converged, so that number has not "
                f"settled. Raise the resolutions.")

    if not fine.contained:
        notes.append(
            f"THE SAMPLED BOX DOES NOT CONTAIN THE PART. Displaced volume and "
            f"weight are LOWER BOUNDS. The net force is not: the error is "
            f"g*V_clipped*(rho_clipped - rho_water), so its direction follows "
            f"whether the clipped material is denser than the water you asked "
            f"for — {fine.water_density_kg_m3:g} kg/m^3 here — and NOT whether "
            f"the part floats. Materials in this project run 1040-2700 kg/m^3, "
            f"so at this density the reported net force is normally too "
            f"NEGATIVE and a floating part reads as floating harder than it "
            f"does; ballast tuned on it errs unsafely. Above about 2700 kg/m^3 "
            f"of water the sign reverses. The magnitude moves with density too "
            f"— measured on one clipped hollow body, 1.64% further from zero at "
            f"1000 kg/m^3 against 1.48% at 1060 — so treat the direction as the "
            f"finding and the size as indicative. The separation is a difference "
            f"of two centroids and is not bounded either way. Pass explicit "
            f"`bounds`.")

    # The leak gate, and it is deliberately NOT another revision of
    # `signed_converged` above. That gate was rewritten four times in one
    # session -- trust from containment alone, net force against the weight, a
    # band-does-not-span-zero sign test, then the max-scale rule with a floor
    # -- and every revision introduced the defect the next audit found, which
    # is #173's non-convergence pattern. A fifth threshold guess was the wrong
    # move. This adds an INDEPENDENT measurement none of those four had.
    #
    # What it closes: two grids cannot see a cavity whose wall is thinner than
    # a cell, because both leak. The separation then reads a structural zero,
    # `signed_converged`'s floor calls that converged -- correctly, for a part
    # that really is uniform and solid -- and a leaking part was shipped
    # certifiable with a separation of ~4e-14mm against an analytic +2.5608mm.
    # THE FINE GRID ONLY, and the pair is not consulted. Every VALUE sent below
    # is `fine.*` -- displaced volume, net force, separation, righting moment --
    # so "was a cavity missed in the numbers being reported" is a question about
    # one grid, and asking it of one grid is what lets the note name
    # `fine.cell_mm` truthfully. (The UNCERTAINTIES are not fine-only: `gap`
    # above is a two-grid difference, and the basis string names both
    # resolutions. It is the values a missed cavity corrupts.)
    #
    # BOTH SYMMETRIC VERSIONS WERE WRONG, in opposite directions, and they are
    # recorded here because each looked obviously right:
    #
    #   `coarse or fine` fires when the coarse grid leaks and the FINE one
    #   resolves the cavity. The note then describes neither: it says the fine
    #   cells found no void while the fine grid had just reported the cavity's
    #   volume, and tells the user to raise a resolution already finer than the
    #   wall. Those two grids DISAGREE, which is what `volume_converged` and
    #   `separation_converged` are for, and they already refuse that part.
    #
    #   `coarse and fine` suppresses the note whenever the coarse grid is too
    #   coarse for its own conservative mask to form a component. That mask
    #   dilates the solid by half a cell, so a cavity smaller than about two
    #   coarse cells is swallowed whole and `coarse.wall_unresolved` reads
    #   False -- on a part BOTH sign masks leak. Measured at the shipped
    #   (64, 96): box(800,26,40) minus sphere(11) at z=+8, a sealed 1.0mm wall,
    #   coarse cell 12.6mm, reports separation 7.2e-16mm trustworthy against an
    #   analytic +0.054mm, certifiable, and with no note naming this part --
    #   only the unconditional cell-size warning every buoyancy result carries.
    #   That is exactly the defect this gate exists to catch, and `and` let it
    #   through.
    #
    # #186 then changed what `wall_unresolved` MEANS, per component rather than
    # per part: it had asked "the generous mask found something and the sign
    # mask found no cavity at all", so one resolved chamber immunised every
    # other chamber in the same part and a two-chamber body shipped a flipped
    # stability sign. It now fires when some generous component is covered by no
    # cavity at all. That refuses one class of part it used to pass -- a
    # resolved cavity beside a genuine sub-two-cell passage -- which is stated
    # on `wall_unresolved` with its measured example.
    wall_unresolved = bool(fine.wall_unresolved)
    if wall_unresolved:
        # The unseen components only, not the whole conservative mask. On a part
        # with one resolved chamber and one leaking one the whole mask carries
        # both, and reporting that total would name the resolved chamber as part
        # of what went missing -- 1307.2mm3 against the 471.7mm3 actually
        # unaccounted for, measured.
        bound = fine.unseen_cavity_mm3
        notes.append(
            f"A cavity may have been missed. At {fine.cell_mm:.3g}mm cells a "
            f"deliberately generous mask -- one that treats any cell within "
            f"half a cell of the surface as solid -- enclosed a region no "
            f"cavity found here covers, of at least {bound:,.1f}mm3. That "
            f"brackets two cases and does not tell them apart: a sealed cavity "
            f"whose wall is thinner than a cell and so was walked through, or a "
            f"real passage narrower than about two cells that the generous mask "
            f"sealed shut. Displaced volume, buoyant force and the centre of "
            f"buoyancy are all reported as though that region were open, so if "
            f"it is in fact sealed they are wrong by its worth -- and "
            f"{bound:,.1f}mm3 is a LOWER bound on that, since the generous mask "
            f"shrinks what it encloses. Raise the resolution until "
            f"{fine.cell_mm:.3g}mm is under the thinnest wall, or state the "
            f"cavity in the model.")

    certifiable = bool(settled and volume_converged and net_converged
                       and separation_converged and not wall_unresolved)
    _retain_report(record, "Buoyancy", "geometry", built, notes, kind="buoyancy")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "buoyancy",
        "quantities": [q.to_dict() for q in built],
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["geometry"].to_dict(),
        "certifiable": certifiable,
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_mass_properties(websocket, record, params: dict, request_id) -> None:
    """What the part weighs and where it balances, with no solver in the path.

    `PRODUCT.md:87` asks for a live mass, volume and density readout. Until now
    the only mass in this repo was the lumped nodal mass inside the solvers,
    which is never reported, so a user could export a part for casting and had
    no way to ask what it weighs.

    **Integrated twice; the gap is observed grid sensitivity, not uncertainty.**
    Both grids can miss the same thin feature even inside a complete authored
    domain. Earlier responses promoted a small gap and a clear sampled shell
    to verified accuracy and printed the gap with a plus/minus sign. Retain
    those exact differences as qualification evidence, while total uncertainty
    remains unknown and the sampled estimates remain unverified.

    **Rest configuration only**, and the notes say so. Mass does not change
    when a part deforms; the centre of mass does, and the deformed one is what
    a righting moment needs. Reading this after a solve and assuming it
    describes the deformed part would be wrong in exactly the way that matters
    for the buoyancy readout `PRODUCT.md:119` asks for next.

    **No material cost**, which the same PRODUCT.md line asks for. There is no
    price anywhere in this repo and a figure per kilogram would be invented.
    """
    from ..measure import mass_properties
    from ..report import TIER_ENVELOPES, Quantity

    resolutions = params.get("resolutions") or MASS_RESOLUTIONS
    try:
        coarse_res, fine_res = (int(r) for r in resolutions)
    except (TypeError, ValueError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "`resolutions` must be two integers, coarse then fine — "
                       "their gap records observed grid variation.",
        })
        return
    if coarse_res < 8 or fine_res <= coarse_res:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"resolutions must rise and start at 8 or more; got "
                       f"{coarse_res} then {fine_res}.",
        })
        return

    bounds = params.get("bounds")
    if bounds is not None:
        bounds = (tuple(bounds[0]), tuple(bounds[1]))

    total = 2
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def run():
        field = record.document.compile()
        return (mass_properties(field, resolution=coarse_res, bounds=bounds),
                mass_properties(field, resolution=fine_res, bounds=bounds))

    try:
        (coarse, fine), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        # Unknown-field automatic bounds or an unresolved integration may
        # fail. Forward the actionable refusal rather than invent a value.
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    def _gap(a, b):
        return abs(float(a) - float(b))

    volume_gap = _gap(fine.volume_mm3, coarse.volume_mm3)
    volume_converged = volume_gap <= MASS_CONVERGED_CHANGE * abs(fine.volume_mm3)
    basis = (f"cell-centred grid with a partial-cell fraction, {fine_res} cells "
             f"along the longest axis, against {coarse_res}; sampled estimate, "
             "with no independent integration-error bound")
    grid_gaps = {
        "volume_mm3": volume_gap, "mass_g": None,
        "mean_density_kg_m3": None, "centre_of_mass_distance_mm": None,
    }

    built = [
        Quantity(
            name="volume",
            value=float(fine.volume_mm3),
            unit="mm^3",
            basis=basis,
            uncertainty=None,
            trustworthy=False,
        ),
    ]

    if fine.has_material:
        mass_gap = _gap(fine.mass_g, coarse.mass_g)
        grid_gaps["mass_g"] = mass_gap
        grid_gaps["mean_density_kg_m3"] = _gap(fine.mean_density_kg_m3, coarse.mean_density_kg_m3)
        built.append(Quantity(
            name="mass",
            value=float(fine.mass_g),
            unit="g",
            basis=basis + "; density from the material field at each cell centre",
            uncertainty=None,
            trustworthy=False,
        ))
        built.append(Quantity(
            name="mean density",
            value=float(fine.mean_density_kg_m3),
            unit="kg/m^3",
            basis="mass over volume, both from the fine grid",
            trustworthy=False,
        ))
        # The centre of mass is compared in ABSOLUTE mm, never relatively: a
        # symmetric part in its own frame has a centre of mass of exactly 0.0,
        # and a relative gate there divides by zero.
        centre_gap = float(np.linalg.norm(
            np.asarray(fine.centre_of_mass_mm) - np.asarray(coarse.centre_of_mass_mm)))
        grid_gaps["centre_of_mass_distance_mm"] = centre_gap
        for axis, value in zip("xyz", fine.centre_of_mass_mm):
            built.append(Quantity(
                name=f"centre of mass {axis}",
                value=float(value),
                unit="mm",
                basis=basis + "; density-weighted, in the document's own frame",
                uncertainty=None,
                trustworthy=False,
                location=tuple(float(v) for v in fine.centre_of_mass_mm),
            ))

    quantities = [q.to_dict() for q in built]
    qualification = {
        "method": "sampled_partial_cells",
        "accuracy_verified": False,
        "physical_validation": "unknown",
        "sampled_grid_converged": bool(volume_converged),
        "convergence_metric": "relative_volume_gap",
        "relative_gap_limit": MASS_CONVERGED_CHANGE,
        "sampled_shell_clear": bool(coarse.contained and fine.contained),
        "grid_gap_is_total_uncertainty": False,
        "grid_gaps": grid_gaps,
        "grids": [{"resolution": result.resolution, "cell_mm": result.cell_mm,
                   "sampled_shell_clear": bool(result.contained)}
                  for result in (coarse, fine)],
    }

    notes = [
        "REST CONFIGURATION. Every number here integrates the undeformed part. "
        "Mass is the same whatever the part is doing, but the centre of mass "
        "is not, and a solved part's balance point is not this one.",
        "No material cost, because there is no price data in this project. It "
        "is omitted for want of a number, not forgotten.",
        f"Integrated on two grids, {coarse_res} and {fine_res} cells along the "
        f"longest axis — cells of {coarse.cell_mm:.3f}mm and "
        f"{fine.cell_mm:.3f}mm. Each grid-to-grid gap is observed sensitivity, "
        "not a total uncertainty. Earlier results printed these gaps as uncertainty; "
        "they are now retained separately because both grids can share an error.",
        f"Observed volume grid-to-grid gap: {volume_gap:.12g} mm^3. "
        f"It {'meets' if volume_converged else 'does not meet'} the existing "
        f"{MASS_CONVERGED_CHANGE:.0%} relative-gap diagnostic. Passing this "
        "diagnostic does not verify numerical accuracy.",
        "ACCURACY UNVERIFIED. Supported authored bounds can enclose all geometry "
        "without resolving it. A clear sampled shell and agreement between grids "
        "do not establish an integration-error bound or physical validation. "
        "All estimates remain available; total uncertainty is unknown.",
        f"A FEATURE THINNER THAN ABOUT {fine.cell_mm:.3f}mm IS NOT MEASURED "
        "RELIABLY. Partial cells can overestimate a thin wall, while a strut "
        "thin in two axes can contribute nothing at all. Both grids can miss "
        "the same feature. Check the cell pitch against known dimensions; "
        "the sampled grid cannot prove that unseen features are absent.",
    ]
    if fine.has_material:
        notes.append(
            f"Observed mass grid-to-grid gap: {grid_gaps['mass_g']:.12g} g; "
            f"mean-density gap: {grid_gaps['mean_density_kg_m3']:.12g} kg/m^3; "
            f"centre-of-mass displacement between grids: "
            f"{grid_gaps['centre_of_mass_distance_mm']:.12g} mm. "
            "These are numerical differences, not error bounds or measured material uncertainty.")
    if not qualification["sampled_shell_clear"]:
        notes.append(
            "THE SAMPLED BOX SHELL CHECK FAILED on at least one grid after "
            "growing its bounds. The sampled region may clip the part. "
            "This distance-based shell check is a heuristic for general fields; "
            "it is not a proof of global containment. Pass bounds that contain "
            "the intended geometry. Partial-cell bias can have either sign, "
            "so even clipped estimates are not guaranteed lower bounds.")
    if not volume_converged:
        notes.append(
            f"The two grids disagree by {volume_gap:.4g} mm^3, more than the "
            f"{MASS_CONVERGED_CHANGE:.0%} this project calls converged, so the "
            "volume has not settled. Raise the resolutions.")
    notes.extend(solver_notes)

    certifiable = False
    _retain_report(record, "Mass properties", "mass_sampling", built, notes,
                   kind="mass_properties")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "mass_properties",
        "quantities": quantities,
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["mass_sampling"].to_dict(),
        "qualification": qualification,
        "certifiable": certifiable,
        "notes": notes,
        "retained": list(record.reports),
    })


async def _run_rod(websocket, record, params: dict, request_id) -> None:
    """Solve the part as a 1D Cosserat rod instead of a 3D continuum.

    For a tentacle or a bending finger -- anything whose length dominates its
    cross-section -- a 3D tet solve spends nearly all its effort resolving a
    cross-section that barely deforms, and a rod carries the same bending
    physics in a handful of elements.

    **An analysis rather than a quality tier, and that is not a detail.** The
    quality selector's four entries are all solves on a tet mesh of the same
    part, sharing one payload the viewport draws as an indexed mesh. A rod
    returns a 25-node centreline with no faces and no tets: the viewport would
    draw nothing, `record.last_solve` would carry no `mesh.tets` for
    `strain_margin` or `interface_strain` to run on, and -- worst -- an
    unrecognised quality string is classified as Tier 2 by both the server and
    the toolbar, so a rod result would have silently inherited Tier 2's
    accuracy band. It has its own.

    **This is a mode, chosen explicitly, never an automatic optimisation.** The
    reduction is valid only while the cross-section stays roughly rigid, and
    only the user knows whether theirs does. Switching to it silently would
    discard exactly the behaviour some parts are designed around.
    """
    from ..report import TIER_ENVELOPES, Quantity
    from ..sim.rod import solve_as_rod
    from ..sim.boundary import FixedSupport, AppliedLoad, Gravity

    axis = params.get("axis", "z")
    if axis not in ("x", "y", "z"):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": f"unknown axis {axis!r}; the reduction needs to be told "
                       "which way the part is long, and it does not find a "
                       "curved centreline -- use x, y or z.",
        })
        return

    bcs = record.document.boundary_conditions()
    if not bcs:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "add a support and something driving it — a rod with no "
                       "boundary conditions has no equilibrium to find.",
        })
        return

    unsupported = sorted({type(bc).__name__ for bc in bcs
                          if not isinstance(bc, (FixedSupport, AppliedLoad, Gravity))})
    if unsupported:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "rod mode cannot apply " + ", ".join(unsupported)
                       + "; use a 3D solve for these boundary conditions.",
        })
        return
    if (not any(isinstance(bc, FixedSupport) for bc in bcs)
            or not any(isinstance(bc, (AppliedLoad, Gravity)) for bc in bcs)):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "rod mode needs a FixedSupport and an AppliedLoad or Gravity.",
        })
        return

    counts = {}
    for name, default, minimum in (("segments", ROD_SEGMENTS, 2), ("max_steps", 400, 1)):
        value = params.get(name, default)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value < minimum or value != int(value)):
            await websocket.send_json({
                "type": "error", "request_id": request_id,
                "message": f"{name} must be a whole number of at least {minimum}.",
            })
            return
        counts[name] = int(value)
    segments = counts["segments"]
    total = 1
    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": total})

    def run():
        field = record.document.compile()
        if field.material is None:
            raise ValueError(
                "Rod analysis needs an assigned material. Add a Material or "
                "Gradient feature to the active model before calculating its "
                "deflection; no stiffness or density is assumed for you."
            )
        return solve_as_rod(field, bcs, axis=axis, segments=segments,
                            max_steps=counts["max_steps"])

    try:
        (centreline, properties, result), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        # `reduce_to_rod` refuses a support narrower than two nodes, among
        # others. Its messages say what to change, so they are forwarded.
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": total, "total": total})

    arc = np.linalg.norm(np.diff(result.rest, axis=0), axis=1)
    arc_length = np.concatenate([[0.0], np.cumsum(arc)])
    deflection = np.linalg.norm(result.displacement, axis=1)

    built = [
        Quantity(
            name="tip deflection",
            value=float(result.tip_displacement),
            unit="mm",
            basis=(f"{len(result.positions)}-node Cosserat rod, {result.iterations} "
                   "solver steps; the tier's benchmark band is for a 25-node "
                   "analytic cantilever, not a guarantee at other node counts"),
            trustworthy=bool(result.converged),
        ),
        Quantity(
            name="peak deflection",
            value=float(result.max_displacement),
            unit="mm",
            basis="largest nodal displacement along the centreline",
            trustworthy=bool(result.converged),
        ),
        Quantity(
            name="bending stiffness EI",
            value=float(properties.bending_stiffness),
            unit="N*m^2",
            basis=("reduced from the 3D part, cross-section averaged along the "
                   "length and about ONE bending direction"),
            # Reduced, not measured. Nothing here checks the averaged section
            # against the real one, and a part whose section varies is
            # represented by a number belonging to no station along it.
            trustworthy=None,
        ),
    ]
    quantities = [q.to_dict() for q in built]

    notes = [
        "Rod mode is a MODE, chosen explicitly, never an automatic "
        "optimisation. The reduction holds only while the cross-section stays "
        "roughly rigid, and only you know whether yours does -- a bellows that "
        "balloons or a chamber that bulges is precisely the behaviour it "
        "discards.",
        "Twist is not modelled at all. A part meant to twist should use a 3D "
        "tier rather than take a rod result that silently ignores its primary "
        "mode.",
        f"Solved in {result.iterations} steps. Accuracy tracks iteration count "
        "rather than converging to a fixed error: on a 41-node analytic "
        "cantilever, 80 iterations gave 1.85x the true deflection, 300 gave "
        "1.05x and 900 gave 0.99x. An under-iterated rod reads as a softer "
        "material, not as an error.",
    ]
    notes.append(
        "ROD MODE IS NOT THE FAST TIER, whatever its premise suggests. It exists "
        "because a 3D tet solve of a slender part spends nearly all its effort "
        "on a cross-section that barely deforms -- but the reduction trades "
        "element count for iteration count, and the iterations are a "
        "Gauss-Seidel sweep scaling with the SQUARE of the node count. Measured "
        "here over the wire: about 200 s for a 120 mm tentacle at 25 nodes, "
        "against roughly 50-100 ms for a Tier 1 preview of the same part. Use "
        "it for the bending physics, not to save time.")
    if not result.converged:
        notes.append(
            "The solve did not reach rest, so this deflection is a snapshot of "
            "a part still moving. Given how this tier's error behaves, it is "
            "under-stiff rather than merely imprecise.")
    notes.extend(solver_notes)

    _retain_report(record, "Rod deflection", "rod", built, notes, kind="rod")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "rod",
        "quantities": quantities,
        # Deflection along the length, which is the shape of the answer a rod
        # gives and the one the viewport cannot draw -- it renders an indexed
        # mesh, and a rod has no faces.
        "series": [{
            "name": "deflection along the centreline",
            "xs": [float(v) for v in arc_length],
            "ys": [float(v) for v in deflection],
        }],
        "overlays": [],
        "envelope": TIER_ENVELOPES["rod"].to_dict(),
        "certifiable": bool(result.converged),
        "notes": notes,
        "retained": list(record.reports),
    })


@dataclass(frozen=True)
class _BuoyancyConvergence:
    """Whether each buoyancy quantity has stopped moving between two grids."""

    volume_gap: float
    volume_converged: bool
    net_gap: float
    net_converged: bool
    separation_gap: float
    separation_converged: bool
    moment_gap: float
    settled: bool
    #: The deepest-solid-point depth. Nothing read this until #205, and it is
    #: an input to the ballast figures rather than to anything the buoyancy
    #: readout reports -- which is how it went untested while every quantity
    #: derived from it was marked trustworthy.
    limit_gap: float
    limit_converged: bool


def _buoyancy_convergence(coarse, fine) -> _BuoyancyConvergence:
    """The two-grid rule every buoyancy-derived quantity is gated on.

    Split out of `_run_buoyancy` for `ballast_trim`, which derives every number
    it reports from the net force and the separation and so must inherit the
    same gate. A second copy would be worse than useless here: this rule has
    been rewritten four times -- trust from containment alone, net force against
    the weight, a band-does-not-span-zero sign test, then the max-scale rule
    below -- and each revision introduced the defect the next audit found. Two
    copies would have to be corrected in step, which is exactly what this
    project's history says does not happen.

    **Compare the gap against the LARGER of the two magnitudes.** Against the
    fine value alone, a leaking cavity passes: coarse reads 1.4e-15 and fine
    0.3057, a 14-order disagreement about whether the part hangs upright, and
    the band misses zero only by float noise. The fine value cannot see that
    the coarse one is noise; the larger magnitude can.

    **A floor, and both grids under it means converged.** For the separation
    that is a real answer rather than a failure to measure: a uniform part with
    no enclosed cavity has its centre of buoyancy exactly on its centre of
    mass, because they are the same integral, so it IS neutrally oriented. An
    earlier version compared the two float residues and called a sphere
    unconverged while calling a box converged, 1e-17 apart.

    A sign flip fails automatically: opposite signs put the gap at or above the
    scale, which no fraction of the scale admits.
    """

    def gap(attribute):
        return abs(float(getattr(fine, attribute))
                   - float(getattr(coarse, attribute)))

    def signed_converged(attribute, floor):
        a = float(getattr(coarse, attribute))
        b = float(getattr(fine, attribute))
        scale = max(abs(a), abs(b))
        if scale <= floor:
            return True
        return abs(b - a) <= MASS_CONVERGED_CHANGE * scale

    volume_gap = gap("displaced_mm3")
    return _BuoyancyConvergence(
        volume_gap=volume_gap,
        volume_converged=volume_gap <= MASS_CONVERGED_CHANGE * abs(fine.displaced_mm3),
        net_gap=gap("net_downward_force_n"),
        # Newtons. Nothing here is structurally zero -- a part weighing exactly
        # its own displacement is a coincidence, not an identity -- so the floor
        # only guards an exact 0.0 against 0.0.
        net_converged=signed_converged("net_downward_force_n", 1e-15),
        separation_gap=gap("separation_mm"),
        # Millimetres. Float noise, NOT a physical tolerance: measured
        # separations in this project run 0.003 to 0.45 mm, all far above it.
        separation_converged=signed_converged("separation_mm", 1e-9),
        moment_gap=gap("righting_moment_n_mm_per_rad"),
        settled=bool(fine.contained),
        limit_gap=gap("ballast_depth_limit_mm"),
        limit_converged=signed_converged("ballast_depth_limit_mm", 1e-9),
    )


def _comfortable_margin(coarse, fine) -> float:
    """A separation both grids reach with a ballast no heavier than the part.

    THE OBVIOUS SUGGESTION IS THE POLE, AND IT IS USELESS. `upright_mass` is
    `M * shortfall / (limit - shortfall)`, which diverges as the target
    approaches `separation + limit`. Offering "ask for a margin under the
    reachable separation" therefore offers a number that is reachable only with
    unbounded ballast -- measured, a target 0.005mm inside the bound wanted
    99,919 g on a part weighing 27.79 g.

    Setting the ballast equal to the part's own mass gives
    `shortfall = limit/2`, so `separation + limit/2` is reachable with a
    doubling of mass. That is a real suggestion rather than an asymptote.

    ROUNDED DOWN, not to nearest. The previous version printed the bound with
    `:+.4g`, which rounds either way: on the same fixture the true bound was
    19.645052 and the printed one +19.65, so a target of 19.6499 was legal
    under the printed advice, INFEASIBLE on the coarse grid, and regenerated
    the identical note. A bound offered as a safe choice must round toward
    safety.
    """
    reachable = min(float(coarse.separation_mm) + float(coarse.ballast_depth_limit_mm) / 2.0,
                    float(fine.separation_mm) + float(fine.ballast_depth_limit_mm) / 2.0)
    # Floor to the precision the note prints at, so the printed number is
    # itself under the bound rather than a rounding of it.
    step = 10.0 ** (math.floor(math.log10(abs(reachable))) - 3) if reachable else 1e-4
    return math.floor(reachable / step) * step


def _neutral_scale(report, fine) -> float:
    """How much a newton of net force is worth in the reported neutral mass.

    1.0 for the zero-volume reading, and `1/(1 - rho_water/rho_ballast)` when a
    ballast density was supplied -- the same factor the value itself carries,
    so the uncertainty is quoted on the value's scale rather than on the
    zero-volume one.
    """
    if report.density_kg_m3 is None:
        return 1.0
    return 1.0 / (1.0 - float(fine.water_density_kg_m3) / float(report.density_kg_m3))


async def _run_ballast_trim(websocket, record, params: dict, request_id) -> None:
    """What to add or remove so the part hangs level and upright.

    `buoyancy` answers "does it sink, and which way up does it hang". This
    answers what follows, which `PRODUCT.md:110` names when it lists ballast
    among the typed rigid inclusions.

    **Closed form over the same measurement.** It runs the same two-grid pair
    on the same parameters and inherits `_buoyancy_convergence`, the rule the
    buoyancy readout uses. It does NOT gate on the same terms, and #211 exists
    because this sentence said it did: the upright quantity adds its own
    two-grid mass gap, and reads `limit_converged` -- a term the rule computes
    but `_run_buoyancy` never consults, since no quantity it reports depends on
    the depth limit. So `certifiable` here can be False where the buoyancy
    readout's is True.
    Measured on a dense 20x20x30 box at [32,48] with a 14mm target: buoyancy
    certifies, and this does not, on a 21.3% disagreement about the mass.
    That last clause is load-bearing: an earlier version parsed
    `water_density_kg_m3` with `or` where the buoyancy handler uses `is None`,
    so a requested 0.0 was silently replaced by fresh water here and refused
    there, and the two kinds disagreed about the same part.

    **Neutral trim is two numbers.** `net / g` assumes the mass has no volume.
    Removing material that leaves a FLOODED void takes its displacement too, so
    the mass that must go is larger by `1 / (1 - rho_water/rho_solid)` -- about
    11x for a silicone in fresh water. Which applies depends on whether the
    cavity floods, a design fact this cannot see, so both are reported.

    **Every mass is a POINT mass**, which makes the upright figure a lower
    bound: a real insert drags the centre of buoyancy down as well as the
    centre of mass. Place a `RigidInclusion` of kind `ballast` and re-run
    `buoyancy` to measure the real thing.
    """
    from ..buoyancy import (DEFAULT_UPRIGHT_MARGIN_MM, FRESH_WATER_KG_M3,
                            GRAVITY_M_S2, AttitudeQuantity, AttitudeState,
                            attitude_disagreement, attitude_state,
                            attitude_verdict, buoyancy, trim)
    from ..report import TIER_ENVELOPES, Quantity

    resolutions = params.get("resolutions") or MASS_RESOLUTIONS
    try:
        coarse_res, fine_res = (int(r) for r in resolutions)
    except (TypeError, ValueError):
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "`resolutions` must be two integers, coarse then fine."})
        return
    if coarse_res < 8 or fine_res <= coarse_res:
        await websocket.send_json({
            "type": "error", "request_id": request_id,
            "message": "`resolutions` must be at least 8 and increasing."})
        return

    # THE SECOND MIRROR OF #295, and the comment this replaces was the family's
    # own post-mortem: it said `_run_buoyancy` "made this mistake first; this
    # handler copied the surrounding shape and reproduced it four lines away."
    # It was right, and the copying did not stop there -- `cavity_load` made a
    # third version of it 30 hours and 54 commits later -- measured, not
    # "a year of commits" as this comment first said. That is why the parser
    # is now in one place rather than carefully repeated in five.
    #
    # Like `_run_buoyancy`, this route never read `water`, so a request for sea
    # water by name returned fresh water and `water="brine"` was accepted.
    try:
        density = _water_params(params)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return
    target = float(params.get("target_separation_mm", DEFAULT_UPRIGHT_MARGIN_MM))
    ballast_density = params.get("ballast_density_kg_m3")
    solid_density = params.get("solid_density_kg_m3")
    for label, value in (("ballast_density_kg_m3", ballast_density),
                         ("solid_density_kg_m3", solid_density)):
        if value is not None and float(value) <= 0.0:
            await websocket.send_json({
                "type": "error", "request_id": request_id,
                "message": f"`{label}` must be positive."})
            return

    flooded = bool(params.get("cavities_flooded", False))
    up = tuple(params.get("up") or (0.0, 0.0, 1.0))
    bounds = params.get("bounds")
    if bounds is not None:
        bounds = (tuple(bounds[0]), tuple(bounds[1]))

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 0, "total": 2})

    def run():
        field = record.document.compile()
        common = dict(bounds=bounds, water_density_kg_m3=density, up=up,
                      cavities_flooded=flooded)
        return (buoyancy(field, resolution=coarse_res, **common),
                buoyancy(field, resolution=fine_res, **common))

    try:
        (coarse, fine), solver_notes = await _run_in_worker(
            _capturing_solver_notes, run)
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    await websocket.send_json({"type": "analysis_progress", "request_id": request_id,
                               "done": 2, "total": 2})

    try:
        report = trim(fine, target_separation_mm=target,
                      density_kg_m3=(None if ballast_density is None
                                     else float(ballast_density)),
                      solid_density_kg_m3=(None if solid_density is None
                                           else float(solid_density)))
    except ValueError as exc:
        await websocket.send_json({
            "type": "error", "request_id": request_id, "message": str(exc)})
        return

    # The SAME arguments on the coarse grid, so the upright mass has a two-grid
    # gap of its own. `trim` raises only out of `mass_for`, which depends on the
    # caller's densities and on `water_density_kg_m3` -- and both grids were
    # given that from one `common` dict -- so this raises if and only if the
    # call above did. No new error path, and no solver: `trim` is closed form.
    coarse_report = trim(coarse, target_separation_mm=target,
                         density_kg_m3=(None if ballast_density is None
                                        else float(ballast_density)),
                         solid_density_kg_m3=(None if solid_density is None
                                              else float(solid_density)))

    convergence = _buoyancy_convergence(coarse, fine)
    reading = "flooded" if fine.cavities_flooded else "sealed"
    basis = (f"closed form over the buoyancy readout at {fine_res} cells against "
             f"{coarse_res}; cavities taken as {reading}; water at "
             f"{fine.water_density_kg_m3:g} kg/m^3, a datasheet value")
    trusted = bool(convergence.settled and convergence.net_converged
                   and not fine.wall_unresolved)

    notes = list(solver_notes)
    flooded_hint = (
        f"Removing material that leaves a FLOODED void instead needs "
        f"{report.neutral_mass_g_flooded:+,.2f} g, because the displacement "
        f"goes with the material."
        if report.neutral_mass_g_flooded is not None else
        "Pass `solid_density_kg_m3` for the flooded-removal figure, which is "
        "larger and is the one that bites when a cavity floods.")
    built = [Quantity(
        name="ballast for neutral buoyancy",
        value=float(report.neutral_mass_g),
        unit="g",
        basis=basis,
        trustworthy=trusted,
        # Scaled the same way the VALUE is. `net_gap` is newtons; dividing by g
        # and multiplying by 1000 gives grams, but only on the zero-volume
        # scale. When a ballast density is supplied the value carries the
        # `1/(1 - rho_water/rho_ballast)` factor -- about 11x for a silicone --
        # and an unscaled band would understate the uncertainty by exactly that
        # much, which is the reassuring direction.
        uncertainty=abs(_neutral_scale(report, fine) * convergence.net_gap
                        / GRAVITY_M_S2 * 1000.0))]

    # GATED ON ITS OWN GAP, not on the separation's.
    #
    # This quantity is `M * shortfall / (limit - shortfall)`, and `limit` is the
    # depth to the deepest solid point -- which `_buoyancy_convergence` does not
    # test at all. It was gated on `separation_converged`, which is worse than
    # untested: `signed_converged` returns True whenever both grids read under
    # its 1e-9 floor, and on any uniform part the separation IS a structural
    # zero. So the gate passed because the separation was noise, never because
    # the ballast figure had settled, and it could not fail on precisely the
    # parts whose mass is most grid-sensitive.
    #
    # Measured on a dense 20x20x30 box at [32,48]: the depth limit moves 1.06%,
    # and because `limit - shortfall` shrinks as the target approaches the
    # limit, the mass moves 1.7% at a 5mm target, 3.4% at 10mm, 21.3% at 14mm
    # and 49x at 14.58mm -- all shipped trustworthy with no band.
    # ONE STATE, read four times instead of two booleans re-derived four ways.
    # The value, the mark, the band and the prose below all come from these.
    fine_state = attitude_state(report)
    coarse_state = attitude_state(coarse_report)
    # The case AND the quantity it is about, chosen together so this function
    # cannot pair them wrongly -- which it did three times (#205, #209, #214).
    disagreement = attitude_disagreement(coarse_report, report, coarse, fine)
    upright_gap = None
    branches_agree = fine_state is coarse_state
    if not branches_agree:
        upright_trust = False
        # Not every disagreement is bandless. When the grids straddle the
        # TARGET -- one says already upright, the other says a ballast is
        # needed -- they agree the answer is near zero and the feasible grid's
        # own mass IS the band. When they straddle the depth LIMIT they
        # disagree about whether any mass works at all, and no finite number
        # spans that, so none is invented.
        straddling_target = {fine_state, coarse_state} == {
            AttitudeState.ALREADY, AttitudeState.FEASIBLE}
        if straddling_target:
            feasible_report = (report if fine_state is AttitudeState.FEASIBLE
                               else coarse_report)
            upright_gap = abs(float(feasible_report.upright_mass_g))
    elif fine_state is AttitudeState.FEASIBLE:
        upright_gap = abs(float(report.upright_mass_g)
                          - float(coarse_report.upright_mass_g))
        scale = max(abs(float(report.upright_mass_g)),
                    abs(float(coarse_report.upright_mass_g)))
        # The floor is not decoration. At a target the part already meets, both
        # grids return a structural zero -- measured 8.78e-16 g against
        # 9.54e-18 g, a 98.9% RELATIVE gap -- and a bare relative gate would
        # stamp untrustworthy on every part needing no ballast. Max-scale for
        # the reason `_buoyancy_convergence` gives: the fine value alone cannot
        # see that the coarse one is noise.
        converged = (scale <= 1e-9
                     or upright_gap <= MASS_CONVERGED_CHANGE * scale)
        upright_trust = bool(convergence.settled and converged
                             and convergence.limit_converged
                             and not fine.wall_unresolved)
    else:
        # ALREADY or INFEASIBLE on both grids. 0.0 is a real answer in the
        # first case -- none is needed -- and the ABSENCE of one in the second,
        # where the note says no mass works. Only the first is marked, because
        # the mark is what the UI and the exported report key on per quantity;
        # the note cannot carry that distinction (#207).
        upright_trust = bool(fine_state is AttitudeState.ALREADY
                             and convergence.settled
                             and convergence.separation_converged
                             and not fine.wall_unresolved)

    # `Quantity` refuses a non-finite value and types the field `float`, so
    # there is no "no answer" to report here: 0.0 stands in for it, and the
    # mark and the band are what separate the three states.
    upright_value = (float(report.upright_mass_g)
                     if fine_state is AttitudeState.FEASIBLE and branches_agree
                     else 0.0)
    built.append(Quantity(
        name="ballast to hang upright",
        value=upright_value,
        unit="g",
        basis=basis,
        trustworthy=upright_trust,
        uncertainty=upright_gap))

    notes.append(
        f"Neutral trim: {report.neutral_mass_g:+,.2f} g, POSITIVE means ADD and "
        f"negative means REMOVE. "
        + (f"Assumes ballast at {report.density_kg_m3:,.0f} kg/m^3. "
           if report.density_kg_m3 is not None else
           "Assumes a mass of negligible volume, which is right for dense "
           "ballast and for removing material that leaves a SEALED pocket. ")
        + flooded_hint)

    if disagreement is not None:
        # RENDERED FROM THE DESCRIPTOR, not chosen here. The numbers are the
        # ones `attitude_disagreement` paired with this case; #214 shipped
        # because this block picked them itself and picked the depth limits for
        # a case bracketed by `separation + limit`. On a part with a real
        # righting arm those differ by the separation, and the advice built on
        # the wrong pair sent users to targets that were infeasible on both
        # grids.
        if disagreement.quantity is AttitudeQuantity.SEPARATION:
            low, high = disagreement.readings
            notes.append(
                f"Attitude: UNDETERMINED, and the disagreement is about the "
                f"TARGET rather than the part. The two grids put the centre of "
                f"buoyancy {low:+.4g}mm and {high:+.4g}mm above the centre of "
                f"mass, and the {disagreement.target_mm:g}mm asked for falls "
                f"between them, so one grid says the part is already there and "
                f"the other asks for a little ballast. The coarser grid: "
                f"{attitude_verdict(coarse_report)}. The finer: "
                f"{attitude_verdict(report)}. Both agree the answer is near "
                f"zero; the part sits within a grid step of the target.")
        elif disagreement.quantity is AttitudeQuantity.REACHABLE:
            low, high = disagreement.readings
            # A ballast RAISES THE SEPARATION. It cannot move the centre of
            # buoyancy -- a point mass has no volume -- it lowers the centre of
            # mass, and `reachable_separation_mm` is the separation that
            # results, not a position. The first version of this sentence said
            # "lift the centre of buoyancy to at most +19.65mm", which on this
            # fixture scans as a point just under the lid, since the centre of
            # buoyancy sits near 0 and the box top is +20.
            notes.append(
                f"Attitude: UNDETERMINED. A ballast can raise the SEPARATION "
                f"to at most {low:+.4g}mm on the coarse grid and {high:+.4g}mm "
                f"on the fine one -- each grid's own separation plus its depth "
                f"to the deepest solid point -- and the "
                f"{disagreement.target_mm:g}mm asked for falls between those, "
                f"so whether ANY ballast reaches it is a meshing artefact "
                f"rather than a property of the part. The coarser grid: "
                f"{attitude_verdict(coarse_report)}. The finer: "
                f"{attitude_verdict(report)}. Raise the resolutions, or ask "
                f"for {_comfortable_margin(coarse, fine):+.4g}mm or less, "
                f"which both grids reach with a ballast no heavier than the "
                f"part itself.")
        else:
            (c_sep, c_reach), (f_sep, f_reach) = disagreement.readings
            notes.append(
                f"Attitude: UNDETERMINED, and the grids disagree about both "
                f"boundaries. Separations {c_sep:+.4g}mm and {f_sep:+.4g}mm; "
                f"reachable {c_reach:+.4g}mm and {f_reach:+.4g}mm; target "
                f"{disagreement.target_mm:g}mm. The coarser grid: "
                f"{attitude_verdict(coarse_report)}. The finer: "
                f"{attitude_verdict(report)}. Nothing here is settled enough "
                f"to act on.")
    elif fine_state is AttitudeState.ALREADY:
        notes.append(
            f"Attitude: already at or past the {report.target_separation_mm:g}mm "
            f"margin -- the centre of buoyancy sits {fine.separation_mm:+.4g}mm "
            "above the centre of mass, so no ballast is needed for it.")
    elif report.upright_feasible:
        notes.append(
            f"Attitude: {report.upright_mass_g:,.3f} g placed "
            f"{report.upright_depth_mm:,.3f}mm below the centre of mass, at the "
            f"deepest solid this part has along the up axis, where a given mass "
            f"does the most work. This is a LOWER BOUND: a real insert has "
            f"volume, so it drags the centre of buoyancy down too and recovers "
            f"less than a point mass would. It also moves the neutral figure "
            f"above by its own mass -- the two are coupled, not independent.")
    else:
        notes.append(
            f"Attitude: INFEASIBLE. No ballast of any mass placed inside this "
            f"part reaches a {report.target_separation_mm:g}mm margin -- the "
            f"centre of mass cannot go below the deepest solid point, which "
            f"caps the separation at {report.reachable_separation_mm:+.4g}mm "
            f"however heavy the insert. This one needs displacement added "
            f"higher up, or its mass moved, rather than ballast.")

    if fine.wall_unresolved:
        notes.append(
            "NOT certifiable: the buoyancy readout underneath found a region no "
            "cavity covers, so the displaced volume may be wrong by that "
            "region's worth, and every figure here is a difference of two "
            "forces that error moves.")

    notes.append(
        "These are POINT masses and this is the estimate that tells you what to "
        "place. Place it as a `RigidInclusion` of kind `ballast` and re-run the "
        "buoyancy analysis to measure the real thing: that path integrates the "
        "density field and sees the insert's own displacement.")

    # The SAME terms `_run_buoyancy` uses, `volume_converged` included. An
    # earlier version of this line dropped it on the reasoning that ballast
    # figures come from the net force and the separation -- but the buoyant
    # force IS the displaced volume times the water density, so a volume that
    # has not settled is a net force that has not settled, and #195 says to
    # carry `certifiable` through unchanged. Constructed pair: volume moving
    # 10% between grids with net and separation both under 2% gives buoyancy
    # certifiable False and, under the dropped term, ballast_trim True.
    # `upright_trust` is ANDed in, not `separation_converged` alone. The whole
    # point of #205 is that the separation term is vacuous on a structural zero
    # and measures a different quantity; leaving `certifiable` on it would fix
    # the per-quantity mark and leave the headline flag saying the same wrong
    # thing. Measured before this line changed: a target of 14.70mm, where the
    # two grids disagree about whether any ballast works at all, still shipped
    # certifiable True.
    certifiable = bool(convergence.settled and convergence.volume_converged
                       and convergence.net_converged
                       and convergence.separation_converged
                       and upright_trust
                       and not fine.wall_unresolved)
    _retain_report(record, "Ballast and trim", "geometry", built, notes,
                   kind="ballast_trim")
    await websocket.send_json({
        "type": "analysis",
        "request_id": request_id,
        "kind": "ballast_trim",
        "quantities": [q.to_dict() for q in built],
        "series": [],
        "overlays": [],
        "envelope": TIER_ENVELOPES["geometry"].to_dict(),
        "certifiable": certifiable,
        "notes": notes,
        # #206: this was the one kind of fifteen that omitted it, and the panel
        # does `(analysis?.retained ?? []).filter(...)`, so a ballast result on
        # screen emptied the "also still exportable" list and every other
        # report the server still held became unreachable from the UI. The
        # panel's own comment says that is what this field exists to prevent.
        "retained": list(record.reports),
    })
