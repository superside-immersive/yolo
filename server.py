"""
server.py — FastAPI + MJPEG stream + WebSocket + upload de video.

Arrancar:
    python server.py
Luego abrir:
    http://localhost:8000
"""

import os
import shutil
import asyncio
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from tracker import Tracker, RTSP_URL

# ── Contador de clientes activos ─────────────────────────────────
active_clients = 0

def client_connected():
    global active_clients
    active_clients += 1
    if active_clients == 1:
        tracker.start_stream()

def client_disconnected():
    global active_clients
    active_clients = max(0, active_clients - 1)
    if active_clients == 0:
        tracker.stop()
        print("[server] Sin clientes — tracker pausado.")


@asynccontextmanager
async def lifespan(app):
    yield  # El tracker arranca solo cuando el primer cliente se conecta
    tracker.stop()


# ── App y tracker global ────────────────────────────────────────────
tracker = Tracker()
app     = FastAPI(title="Tracking Audiencia", lifespan=lifespan)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

UPLOADS_DIR = Path(__file__).parent / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)


# ── Página principal ─────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    html_file = STATIC_DIR / "index.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text("utf-8"))
    return HTMLResponse("<h1>index.html no encontrado en static/</h1>", status_code=500)


# ── MJPEG stream ─────────────────────────────────────────────────────────────
def _mjpeg_generator():
    client_connected()
    boundary = b"--frame\r\n"
    header   = b"Content-Type: image/jpeg\r\n\r\n"
    try:
        while True:
            jpeg = tracker.buffer.wait_for_frame(timeout=2.0)
            if jpeg is None:
                continue
            yield boundary + header + jpeg + b"\r\n"
    finally:
        client_disconnected()


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ── Stats (polling fallback) ─────────────────────────────────────────────────
@app.get("/stats")
def stats():
    return JSONResponse(tracker.get_stats())


# ── Upload de video ──────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    ext  = Path(file.filename).suffix or ".mp4"
    dest = UPLOADS_DIR / f"video{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    tracker.set_source(str(dest), f"Video: {file.filename}")
    return JSONResponse({"ok": True, "path": str(dest), "name": file.filename})


# ── WebSocket de control ─────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    # Manda stats periódicas (10 Hz) mientras el cliente esté conectado
    async def push_stats():
        while True:
            try:
                await ws.send_json({"type": "stats", **tracker.get_stats()})
                await asyncio.sleep(0.1)
            except Exception:
                break

    asyncio.create_task(push_stats())

    try:
        while True:
            data = await ws.receive_json()
            action = data.get("action")

            if action == "set_source":
                source = data.get("source")
                label  = data.get("label", source)
                tracker.set_source(source, label)
                await ws.send_json({"type": "ack", "action": action, "ok": True})

            elif action == "start_stream":
                tracker.start_stream()
                await ws.send_json({"type": "ack", "action": action, "ok": True})

            elif action == "add_point":
                tracker.add_calibration_point(
                    x=data["x"], y=data["y"],
                    frame_w=data.get("fw", 1280), frame_h=data.get("fh", 720),
                    display_w=data.get("dw", 1280), display_h=data.get("dh", 720),
                )
                await ws.send_json({"type": "ack", "action": action, "ok": True,
                                    "points": tracker.get_zone_points()})

            elif action == "undo_point":
                tracker.undo_last_point()
                await ws.send_json({"type": "ack", "action": action, "ok": True,
                                    "points": tracker.get_zone_points()})

            elif action == "confirm_zone":
                ok = tracker.confirm_zone()
                await ws.send_json({"type": "ack", "action": action, "ok": ok,
                                    "msg": "Zona confirmada" if ok else "Necesitás al menos 3 puntos"})

            elif action == "set_conf":
                tracker.set_conf(float(data.get("conf", 0.35)))
                await ws.send_json({"type": "ack", "action": action, "ok": True})

            elif action == "set_model":
                tracker.set_model(
                    model_name=data.get("model", "yolo11m.pt"),
                    imgsz=int(data.get("imgsz", 640)),
                    half=bool(data.get("half", True)),
                )
                await ws.send_json({"type": "ack", "action": action, "ok": True})

            elif action == "reset_zone":
                tracker.reset_zone()
                await ws.send_json({"type": "ack", "action": action, "ok": True})

            elif action == "get_zone":
                w, h = tracker.get_frame_size()
                await ws.send_json({"type": "zone",
                                    "points": tracker.get_zone_points(),
                                    "fw": w, "fh": h})

    except WebSocketDisconnect:
        pass


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  Tracking Audiencia — Web UI")
    print("  http://localhost:8000")
    print("=" * 52)
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False, log_level="warning")
