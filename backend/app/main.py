from __future__ import annotations

import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .camera import router as camera_router

app = FastAPI(title="Camera Feeds", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(camera_router)

_update_pending = False
_update_pending_time = 0


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "camera-feeds"}


@app.post("/api/notify_update")
def notify_update() -> dict:
    global _update_pending, _update_pending_time
    _update_pending = True
    _update_pending_time = time.time()
    return {"status": "ok", "message": "Update notification sent"}


@app.get("/api/update_status")
def update_status() -> dict:
    if _update_pending and (time.time() - _update_pending_time) > 60:
        return {"update_pending": False}
    return {"update_pending": _update_pending}

