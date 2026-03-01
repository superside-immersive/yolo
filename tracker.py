"""
tracker.py — Motor de inferencia con thread dedicado.

La clase Tracker corre YOLO en su propio hilo. El resultado de cada frame
(JPEG codificado) se guarda en un FrameBuffer thread-safe. El servidor
web lee ese buffer sin bloquear nunca el hilo de inferencia.
"""

import json
import os
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

# ── Constantes ──────────────────────────────────────────────────────────────
MODEL_PATH  = "yolo11m.pt"   # YOLO11 medium — mejor balance velocidad/precisión para 30-50 FPS
ZONA_FILE   = "zona_coords.json"
MAX_PUNTOS  = 40
RTSP_URL    = "rtsp://mpalenque:madariaga1@192.168.0.96:554/stream1"
DEFAULT_CONF    = 0.35
DEFAULT_TRACKER = "bytetrack.yaml"
DEFAULT_IMGSZ   = 640          # resolución de inferencia (menor = más rápido)
DEFAULT_HALF    = True         # fp16 — MPS del M4 Pro lo soporta

# Colores BGR
COL_ZONA   = (255, 120,   0)
COL_BOX    = (  0, 220,   0)
COL_TRAIL  = (  0, 220, 220)
COL_POINT  = (  0,  60, 255)
COL_TXT_BG = (  0,   0,   0)
COL_TXT_FG = (255, 255, 255)


# ── FrameBuffer thread-safe ─────────────────────────────────────────────────

class FrameBuffer:
    """Guarda siempre el último JPEG disponible. Sin colas: nunca bloquea YOLO."""

    def __init__(self):
        self._lock  = threading.Lock()
        self._frame = None          # bytes JPEG
        self._event = threading.Event()

    def put(self, jpeg_bytes: bytes):
        with self._lock:
            self._frame = jpeg_bytes
            self._event.set()

    def get(self) -> Optional[bytes]:
        with self._lock:
            return self._frame

    def wait_for_frame(self, timeout=2.0) -> Optional[bytes]:
        """Bloquea hasta que haya un frame nuevo, útil para el generador MJPEG."""
        self._event.wait(timeout)
        self._event.clear()
        return self.get()


# ── Helpers de dibujo ───────────────────────────────────────────────────────

def _put_text_bg(frame, text, org, scale=0.55, thick=1,
                 fg=COL_TXT_FG, bg=COL_TXT_BG):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(frame, (x - 2, y - th - 4), (x + tw + 2, y + 4), bg, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, fg, thick, cv2.LINE_AA)


# ── Tracker ─────────────────────────────────────────────────────────────────

class Tracker:
    def __init__(self):
        self.buffer = FrameBuffer()

        # Estado de fuente
        self._source     = RTSP_URL
        self._source_label = "Tapo RTSP"

        # Estado de calibración / tracking
        self._mode       = "MENU"       # "MENU" | "CALIBRANDO" | "TRACKING"
        self._zona_pts   : list                  = []
        self._zona_valida: Optional[np.ndarray] = None
        self._historial  : dict         = {}
        self._model                     = None
        self._device                    = "cpu"
        self._conf      = DEFAULT_CONF
        self._tracker   = DEFAULT_TRACKER
        self._imgsz     = DEFAULT_IMGSZ
        self._half      = DEFAULT_HALF
        self._model_name = MODEL_PATH
        self._fps       = 0.0
        self._stats      : dict         = {"personas": 0, "mode": "MENU", "source": "—",
                                           "model": MODEL_PATH, "conf": DEFAULT_CONF,
                                           "fps": 0.0, "imgsz": DEFAULT_IMGSZ}

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()

        # Intentar cargar zona guardada
        self._load_zona()

    # ── API pública (llamada desde el servidor web) ──────────────────────────

    def set_source(self, source: str, label: str = ""):
        """Cambia la fuente de video. Reinicia el hilo."""
        with self._lock:
            self._source = source
            self._source_label = label or str(source)
            self._historial = {}
        self.restart()

    def add_calibration_point(self, x: int, y: int,
                               frame_w: int, frame_h: int,
                               display_w: int, display_h: int):
        """
        Agrega un punto de calibración. El browser envía coordenadas relativas
        al <canvas> de display; las escalamos al tamaño real del frame.
        """
        if self._mode != "CALIBRANDO":
            return
        # Escalar del espacio display al espacio frame real
        rx = int(x * frame_w / display_w) if display_w else x
        ry = int(y * frame_h / display_h) if display_h else y
        with self._lock:
            self._zona_pts.append((rx, ry))

    def undo_last_point(self):
        with self._lock:
            if self._zona_pts:
                self._zona_pts.pop()

    def confirm_zone(self) -> bool:
        with self._lock:
            if len(self._zona_pts) < 3:
                return False
            self._zona_valida = np.array(self._zona_pts, dtype=np.int32)
            self._save_zona()
            self._historial = {}
            self._mode = "TRACKING"
            self._stats["mode"] = "TRACKING"
        self._ensure_model()
        # Reiniciar el thread para que YOLO resetee los IDs de tracking
        self.restart()
        return True

    def reset_zone(self):
        with self._lock:
            self._zona_pts = []
            self._zona_valida = None
            self._historial = {}
            self._mode = "CALIBRANDO"
            self._stats["mode"] = "CALIBRANDO"
        # Asegurarse de que el thread esté corriendo (para ver el video al calibrar)
        if self._thread is None or not self._thread.is_alive():
            self.restart()

    def start_stream(self):
        """Activa el stream sin cambiar la zona ni el modo."""
        if self._mode == "MENU":
            if self._zona_valida is not None:
                self._mode = "TRACKING"
                self._ensure_model()
            else:
                self._mode = "CALIBRANDO"
            self._stats["mode"] = self._mode
        self.restart()

    def set_conf(self, conf: float):
        """Cambia el umbral de confianza (0.0–1.0)."""
        self._conf = max(0.05, min(0.95, conf))
        with self._lock:
            self._stats["conf"] = self._conf

    def set_model(self, model_name: str, imgsz: int = 640, half: bool = True):
        """Cambia el modelo YOLO en caliente. Reinicia el hilo."""
        self._model_name = model_name
        self._imgsz      = imgsz
        self._half       = half
        self._model      = None   # forzar recarga
        with self._lock:
            self._stats["model"] = model_name
            self._stats["imgsz"] = imgsz
        self._ensure_model()
        self.restart()

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def get_zone_points(self) -> list:
        """Devuelve los puntos de calibración actuales (en coords de frame)."""
        with self._lock:
            return list(self._zona_pts)

    def get_frame_size(self) -> Tuple[int, int]:
        """Devuelve (w, h) del último frame conocido."""
        with self._lock:
            return self._last_w, self._last_h

    # ── Control del hilo ────────────────────────────────────────────────────

    def restart(self):
        self.stop()
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_flag.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4)

    # ── Hilo de inferencia ───────────────────────────────────────────────────

    _last_w: int = 1280
    _last_h: int = 720

    def _run(self):
        source = self._source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self._push_error_frame(f"No se pudo abrir: {source}")
            return

        fps_t0    = time.time()
        fps_count = 0

        while not self._stop_flag.is_set():
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, str) and os.path.isfile(source):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self._push_error_frame("Sin señal de la cámara")
                time.sleep(0.5)
                continue

            h, w = frame.shape[:2]
            with self._lock:
                self._last_w = w
                self._last_h = h
                mode = self._mode

            # ── Resize para inferencia eficiente ────────────────────────
            # Reducir frames grandes (ej: 2560x1440) antes de enviar a YOLO
            max_side = 1280
            if max(h, w) > max_side:
                scale  = max_side / max(h, w)
                frame  = cv2.resize(frame, (int(w * scale), int(h * scale)),
                                    interpolation=cv2.INTER_LINEAR)

            if mode == "CALIBRANDO":
                out = self._draw_calibration(frame)
            elif mode == "TRACKING":
                out = self._process_tracking(frame)
            else:
                out = self._draw_menu(frame)

            # ── Medir FPS ────────────────────────────────────────────────
            fps_count += 1
            elapsed = time.time() - fps_t0
            if elapsed >= 1.0:
                self._fps = round(fps_count / elapsed, 1)
                with self._lock:
                    self._stats["fps"] = self._fps
                fps_count = 0
                fps_t0    = time.time()

            _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self.buffer.put(buf.tobytes())

        cap.release()

    # ── Dibujo calibración ───────────────────────────────────────────────────

    def _draw_calibration(self, frame):
        frame = frame.copy()
        with self._lock:
            pts = list(self._zona_pts)

        for idx, p in enumerate(pts):
            cv2.circle(frame, p, 7, COL_POINT, -1)
            cv2.circle(frame, p, 9, COL_TXT_FG, 1)
            _put_text_bg(frame, str(idx + 1), (p[0] + 10, p[1] - 6))

        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(frame, [arr],
                          isClosed=(len(pts) >= 3), color=COL_ZONA, thickness=2)

        _put_text_bg(frame, f"CALIBRANDO — {len(pts)} punto(s)", (10, 28),
                     scale=0.65, fg=(0, 255, 150))
        return frame

    def _draw_menu(self, frame):
        frame = frame.copy()
        _put_text_bg(frame, "Seleccioná una fuente en el panel →",
                     (10, 28), scale=0.7, fg=(0, 255, 150))
        return frame

    # ── Tracking ─────────────────────────────────────────────────────────────

    def _process_tracking(self, frame):
        frame = frame.copy()
        n_en_zona = 0

        with self._lock:
            zona = self._zona_valida.copy() if self._zona_valida is not None else None

        if zona is not None:
            cv2.polylines(frame, [zona], isClosed=True, color=COL_ZONA, thickness=2)

        if not ULTRALYTICS_AVAILABLE or self._model is None or zona is None:
            _put_text_bg(frame, "YOLO no disponible o zona no configurada",
                         (10, 28), fg=(0, 0, 255))
            with self._lock:
                self._stats["personas"] = 0
            return frame

        try:
            results = self._model.track(
                frame,
                persist=True,
                classes=[0],
                conf=self._conf,
                tracker=self._tracker,
                imgsz=self._imgsz,
                half=self._half,
                device=self._device,
                verbose=False
            )
            r = results[0]
            boxes = getattr(r, "boxes", None)

            if boxes is not None:
                for box in boxes:
                    try:
                        coords = np.array(box.xyxy).reshape(-1)
                        x1, y1, x2, y2 = map(int, coords[:4])
                    except Exception:
                        continue

                    cx = (x1 + x2) // 2
                    by = int(y2)

                    inside = cv2.pointPolygonTest(zona, (float(cx), float(by)), False)
                    if inside < 0:
                        continue

                    n_en_zona += 1

                    try:
                        pid = int(np.array(box.id).flatten()[0])
                    except Exception:
                        pid = None

                    cv2.rectangle(frame, (x1, y1), (x2, y2), COL_BOX, 2)
                    _put_text_bg(frame, f"ID {pid}" if pid is not None else "persona",
                                 (x1, y1 - 6), fg=COL_BOX)

                    if pid is not None:
                        with self._lock:
                            self._historial.setdefault(pid, []).append((cx, by))
                            if len(self._historial[pid]) > MAX_PUNTOS:
                                self._historial[pid].pop(0)
                            trail = list(self._historial[pid])

                        if len(trail) >= 2:
                            cv2.polylines(frame, [np.array(trail, dtype=np.int32)],
                                          isClosed=False, color=COL_TRAIL, thickness=2)
                        cv2.circle(frame, trail[-1], 5, COL_TRAIL, -1)

        except Exception as e:
            _put_text_bg(frame, f"Error tracking: {e}", (10, 60), fg=(0, 0, 255))

        with self._lock:
            self._stats["personas"] = n_en_zona
            self._stats["mode"]     = "TRACKING"
            self._stats["source"]   = self._source_label

        _put_text_bg(frame, f"Personas en zona: {n_en_zona}",
                     (10, 28), scale=0.65, fg=(0, 255, 150))
        return frame

    def _push_error_frame(self, msg: str):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _put_text_bg(frame, msg, (20, 240), scale=0.7, fg=(0, 0, 255))
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.buffer.put(buf.tobytes())

    # ── Persistencia zona ────────────────────────────────────────────────────

    def _save_zona(self):
        try:
            with open(ZONA_FILE, "w") as f:
                json.dump(self._zona_pts, f)
        except Exception as e:
            print(f"[tracker] No se pudo guardar zona: {e}")

    def _load_zona(self):
        if not os.path.exists(ZONA_FILE):
            return
        try:
            with open(ZONA_FILE) as f:
                pts = json.load(f)
            if len(pts) >= 3:
                self._zona_pts   = [tuple(p) for p in pts]
                self._zona_valida = np.array(pts, dtype=np.int32)
                print(f"[tracker] Zona cargada desde '{ZONA_FILE}' ({len(pts)} puntos).")
        except Exception as e:
            print(f"[tracker] Error cargando zona: {e}")

    def _ensure_model(self):
        if self._model is None and ULTRALYTICS_AVAILABLE:
            import torch
            if torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
            print(f"[tracker] Cargando {self._model_name} en {self._device} (imgsz={self._imgsz}, half={self._half})…")
            self._model = YOLO(self._model_name)
            print("[tracker] Modelo listo.")
