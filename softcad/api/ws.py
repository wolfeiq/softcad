"""The live edit loop: client sends a parameter change over WebSocket, the
server applies it to the `Document` (dirty-propagation recompile handles
the rest), meshes the recompiled field at a low "live" resolution, and
streams the mesh back. `commit: false` messages (mid-drag) skip the
undo snapshot and disk save; `commit: true` (drag release) persists.
"""

from __future__ import annotations

import json

from fastapi import WebSocket, WebSocketDisconnect

from ..mesh.marching_cubes import marching_cubes
from ..tree.nodes import NODE_TYPES
from .store import ProjectRecord, store

LIVE_RESOLUTION = (48, 48, 48)


async def handle_ws(websocket: WebSocket, project_id: str) -> None:
    await websocket.accept()
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        await websocket.send_json({"type": "error", "message": f"unknown project {project_id!r}"})
        await websocket.close()
        return

    await _send_document(websocket, record)
    await _send_mesh(websocket, record)

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "invalid JSON"})
                continue
            await _handle_message(websocket, record, msg)
    except WebSocketDisconnect:
        pass


async def _handle_message(websocket: WebSocket, record: ProjectRecord, msg: dict) -> None:
    mtype = msg.get("type")
    try:
        if mtype == "add_node":
            node_cls = NODE_TYPES[msg["node_type"]]
            inputs = [record.document.get_node(i) for i in msg.get("input_ids", [])]
            node = node_cls(name=msg.get("name"), params=msg.get("params", {}), inputs=inputs)
            record.document.add(node, set_root=msg.get("set_root", True))
            record.snapshot()
            store.save(record.id)
            await _send_document(websocket, record)
            await _send_mesh(websocket, record)

        elif mtype == "set_root":
            record.document.set_root(msg["node_id"])
            record.snapshot()
            store.save(record.id)
            await _send_mesh(websocket, record)

        elif mtype == "set_param":
            record.document.set_param(msg["node_id"], msg["key"], msg["value"])
            if msg.get("commit", True):
                record.snapshot()
                store.save(record.id)
            await _send_mesh(websocket, record)

        elif mtype == "undo":
            if record.undo():
                await _send_document(websocket, record)
                await _send_mesh(websocket, record)

        elif mtype == "redo":
            if record.redo():
                await _send_document(websocket, record)
                await _send_mesh(websocket, record)

        elif mtype == "request_mesh":
            await _send_mesh(websocket, record)

        else:
            await websocket.send_json({"type": "error", "message": f"unknown message type {mtype!r}"})

    except Exception as exc:  # a bad message or an unmeshable field shouldn't kill the socket
        await websocket.send_json({"type": "error", "message": str(exc)})


async def _send_document(websocket: WebSocket, record: ProjectRecord) -> None:
    payload = {"type": "document", "name": record.name, **json.loads(record.document.to_json())}
    await websocket.send_text(json.dumps(payload))


async def _send_mesh(websocket: WebSocket, record: ProjectRecord) -> None:
    if record.document.is_empty:
        await websocket.send_json({"type": "mesh", "vertices": [], "faces": []})
        return
    field = record.document.compile()
    try:
        mesh = marching_cubes(field, resolution=LIVE_RESOLUTION)
    except ValueError:
        await websocket.send_json({"type": "mesh", "vertices": [], "faces": []})
        return
    await websocket.send_json(
        {
            "type": "mesh",
            "vertices": mesh.vertices.reshape(-1).round(5).tolist(),
            "faces": mesh.faces.reshape(-1).tolist(),
        }
    )
