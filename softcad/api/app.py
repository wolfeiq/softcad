"""FastAPI app: REST project CRUD + the WebSocket live-edit loop.

Run: python -m uvicorn softcad.api.app:app --reload --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .export import router as export_router
from .routes import describe_router, envelopes_router, materials_router, router
from .ws import handle_ws
from .store import ProjectLoadError
from .batches import router as batches_router

app = FastAPI(title="softcad API")


@app.exception_handler(ProjectLoadError)
async def unavailable_project(request, exc):
    return JSONResponse(status_code=409, content={"detail": str(exc), "recovery_url": exc.recovery_url})

# M1 dev convenience: the Vite dev server runs on a different port. Tighten
# this before any real deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Job-ID", "X-Project-Revision", "X-Design-Revision", "X-Material-Catalog-Revision", "X-Undercut-Fraction",
                    "X-Moldable", "X-Inserts-Seated", "X-Seats-Reachable",
                    "X-Shrinkage-Kind", "X-Linear-Shrinkage", "X-Scale-Factor"],
)

app.include_router(router)
app.include_router(materials_router)
app.include_router(envelopes_router)
app.include_router(describe_router)
app.include_router(export_router)
app.include_router(batches_router)


@app.websocket("/ws/{project_id}")
async def ws_endpoint(websocket: WebSocket, project_id: str):
    await handle_ws(websocket, project_id)


@app.get("/health")
def health():
    return {"status": "ok"}
