"""Project-wide admission and cancellation for computational HTTP/WS jobs.

Native work cannot be interrupted safely. Cancellation suppresses publication
immediately, while the project stays busy until its worker has actually exited.
All numerical jobs use the same executor, including jobs on different projects.
"""

from __future__ import annotations

import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import uuid
import re
import copy

from fastapi import WebSocketDisconnect

from ..tree.document import Document
from .store import ProjectRecord

_WORKERS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="softcad-analysis")


async def run_in_worker(fn, *args, **kwargs):
    worker = _WORKERS.submit(contextvars.copy_context().run, partial(fn, *args, **kwargs))
    future = asyncio.wrap_future(worker)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # The concurrent Future can distinguish queued work from native work
        # already running; cancelling only an asyncio wrapper cannot do that.
        worker.cancel()
        # Shield every wait, including repeated cancellation, so an abandoned
        # asyncio Future cannot masquerade as a finished native computation.
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not future.cancelled():
            future.exception()  # retrieve a failed, cancelled job's exception
        raise


class JobBusy(ValueError):
    pass


class JobCancelled(ValueError):
    pass


class RevisionMismatch(ValueError):
    pass


def check_revision(record, expected):
    """Legacy identity omission is allowed only before a variant switch."""
    if expected is None:
        if record.requires_variant_activation:
            raise RevisionMismatch("variant requests require a design revision identity; refresh or update this client")
        return
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{32}", expected) is None:
        raise ValueError("design revision must be a 32-character lowercase hexadecimal identity")
    if expected != record.revision_id:
        raise RevisionMismatch("the design revision changed; refresh the project before retrying")


def remember_cancel(record, request_id):
    # A cancel command can beat its HTTP request to this event loop. Keep the
    # request identity so a subsequently arriving request cannot revive it.
    if isinstance(request_id, str):
        record.cancelled_requests.add(request_id)


def admit(record, kind, request_id=None, socket=None):
    """Reserve synchronously, before another request can pass admission."""
    if isinstance(request_id, str) and request_id in record.cancelled_requests:
        raise JobCancelled("this request was cancelled before it started")
    if record.active_job is not None:
        active = record.active_job
        raise JobBusy(f"a {active['kind']} is already running for this project "
                      f"({active['state']}); cancel it or wait for it to finish")
    source = record.document.to_json()
    working = ProjectRecord(record.id, record.name, Document.from_json(source))
    working.revision = record.revision
    working.revision_id = record.revision_id
    working.active_variant_id = record.active_variant_id
    working.last_solve = record.last_solve
    working.last_report = record.last_report
    working.reports = dict(record.reports)
    working.fitted_materials = dict(record.fitted_materials)
    working.material_catalog = copy.deepcopy(record.material_catalog)
    working.arm_studies = dict(record.arm_studies)
    execution = {
        "id": uuid.uuid4().hex, "request_id": request_id, "kind": kind,
        "revision": record.revision, "revision_id": record.revision_id,
        "state": "running", "cancelled": False,
        "socket": socket, "source": source, "working": working,
        "task": None, "started": False,
    }
    record.active_job = execution
    record.job_generation += 1
    return execution


def current(record, execution):
    return (record.active_job is execution and not execution["cancelled"]
            and record.revision == execution["revision"]
            and record.revision_id == execution["revision_id"]
            and record.document.to_json() == execution["source"])


def state(record):
    execution = record.active_job
    job = None if execution is None else {
        key: execution[key] for key in
        ("id", "request_id", "kind", "state", "revision", "revision_id")
    }
    return {"job": job, "generation": record.job_generation,
            "revision": record.revision, "revision_id": record.revision_id}


async def broadcast(record):
    payload = {"type": "job_state", **state(record)}
    for socket in list(record.job_connections):
        try:
            await socket.send_json(payload)
        except (WebSocketDisconnect, RuntimeError, OSError):
            record.connections.discard(socket)
            record.job_connections.discard(socket)


async def cancel(record, execution):
    if record.active_job is not execution:
        return False
    if not execution["cancelled"]:
        remember_cancel(record, execution["request_id"])
        execution["cancelled"] = True
        execution["state"] = "cancelling"
        record.job_generation += 1
        task = execution.get("task")
        # Cancelling before the coroutine first runs would skip its finally
        # block. Its entry check handles this case and releases admission.
        if execution["started"] and task is not None and not task.done():
            task.cancel()
        await broadcast(record)
    return True


async def finish(record, execution):
    if record.active_job is execution:
        record.active_job = None
        record.job_generation += 1
        await broadcast(record)
