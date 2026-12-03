"""Demo en tiempo real: inspección de defectos en láminas de acero (C1–C4).

Fuentes de entrada:
  banda (por defecto)  -> simula una cámara sobre la línea de producción: las
                          imágenes de PRUEBA se apilan como una lámina continua
                          que avanza `--step` píxeles por cuadro.
  carpeta de imágenes  -> --source ruta\\a\\carpeta
  video                -> --source video.mp4
  cámara web           -> --source 0

Controles (con la ventana activa):
  barra "Umbral %"   umbral de confianza ajustable en vivo
  + / -              sube / baja el umbral 5 puntos
  p                  pausa / continúa
  q o Esc            salir

Comportamiento definido (C4):
  - Sin detecciones sobre el umbral           -> "SIN DEFECTOS" (verde)
  - Solo detecciones con confianza baja        -> "REVISAR: confianza baja" (amarillo)
    (entre la mitad del umbral y el umbral)
  - Al menos una detección sobre el umbral     -> "DEFECTO DETECTADO" (rojo)
  - Cuadro vacío, corrupto o error del modelo  -> se avisa en pantalla y se sigue

Ejemplos:
  python app/demo.py
  python app/demo.py --save docs/figuras/demo_respaldo.mp4      # graba el video de respaldo
  python app/demo.py --source 0                                 # cámara web
"""
import argparse
import json
import platform
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import CLASS_COLORS, CLASS_NAMES, IMG_H, IMG_W, RAW_DIR, RESULTS_DIR, SPLIT_CSV  # noqa: E402

DEFAULT_MODEL = ROOT / "runs" / "segment" / "e1_yolo26n_seg" / "weights" / "best_openvino_model"
WIN = "Inspeccion de acero - DECLAS"
PANEL_H = 70
GREEN, YELLOW, RED, WHITE, GRAY = (60, 180, 75), (0, 200, 255), (40, 40, 220), (255, 255, 255), (150, 150, 150)


# ---------------------------------------------------------------- fuentes
def read_color(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"AVISO: no se pudo leer {path}, se omite")
    return img


def banda(paths, step):
    """Lámina continua: dos imágenes apiladas y una ventana de 256 px que avanza."""
    if not paths:
        raise SystemExit("No hay imágenes para la banda.")
    i = 0
    cur = None
    while cur is None:
        cur = read_color(paths[i % len(paths)])
        i += 1
    nxt = None
    off = 0
    while True:
        while nxt is None:
            nxt = read_color(paths[i % len(paths)])
            i += 1
        h = cur.shape[0]
        strip = np.vstack([cur, cv2.resize(nxt, (cur.shape[1], nxt.shape[0]))])
        yield strip[off:off + h]
        off += step
        if off >= h:
            off -= h
            cur, nxt = nxt, None


def carpeta(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)
    while True:
        for p in files:
            yield read_color(p)


def video(src, loop):
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente de video: {src}")
    while True:
        ok, frame = cap.read()
        if not ok:
            if loop and not str(src).isdigit():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        yield frame
    cap.release()


def make_source(args):
    if args.source == "banda":
        split = pd.read_csv(SPLIT_CSV)
        ids = split.loc[split.split == "test", "ImageId"].tolist()
        if args.solo_defectos:
            ids = split.loc[(split.split == "test") & (split.n_classes > 0), "ImageId"].tolist()
        rng = np.random.default_rng(args.seed)
        ids = list(rng.permutation(ids))
        return banda([RAW_DIR / "train_images" / i for i in ids], args.step)
    if Path(args.source).is_dir():
        return carpeta(args.source)
    return video(args.source, loop=args.loop)


# ---------------------------------------------------------------- entrada robusta
def sanitize(frame):
    """Convierte cualquier cuadro a BGR uint8 de 3 canales. None si no es usable."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.dtype != np.uint8:
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 1:
        frame = cv2.cvtColor(frame[..., 0], cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if min(frame.shape[:2]) < 16:
        return None
    return to_strip(frame)


def to_strip(frame):
    """Lleva cualquier cuadro al formato de la línea (1600x256): si es más alto que
    esa proporción (cámara web, video), recorta la franja central, como una cámara
    de línea; si es más ancho, rellena arriba y abajo."""
    h, w = frame.shape[:2]
    target = w * IMG_H / IMG_W
    if h > target + 1:
        y0 = int((h - target) / 2)
        frame = frame[y0:y0 + int(round(target))]
    elif h < target - 1:
        pad = int(round((target - h) / 2))
        frame = cv2.copyMakeBorder(frame, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    if frame.shape[:2] != (IMG_H, IMG_W):
        frame = cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return frame


# ---------------------------------------------------------------- dibujo
def draw_detections(frame, dets, thr):
    """dets: lista de (cls, conf, (x1,y1,x2,y2), polígono Nx2 o None)."""
    overlay = frame.copy()
    for c, conf, box, poly in dets:
        if conf < thr:
            continue
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(overlay, [poly.astype(np.int32)], CLASS_COLORS[c])
    out = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    for c, conf, box, poly in dets:
        if conf < thr:
            continue
        x1, y1, x2, y2 = (int(v) for v in box)
        color = CLASS_COLORS[c]
        if poly is not None and len(poly) >= 3:
            cv2.polylines(out, [poly.astype(np.int32)], True, color, 1)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES[c]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 - 4 if y1 - th - 6 > 0 else y1 + th + 4
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 4, ty + 3), color, -1)
        cv2.putText(out, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def panel(width, fps, infer_ms, thr, dets, estado, color, aviso=""):
    p = np.full((PANEL_H, width, 3), 30, np.uint8)
    cv2.rectangle(p, (0, 0), (360, PANEL_H), color, -1)
    cv2.putText(p, estado, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    fps_color = GREEN if fps >= 10 else YELLOW
    cv2.putText(p, f"FPS {fps:5.1f}", (380, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, fps_color, 2, cv2.LINE_AA)
    cv2.putText(p, f"modelo {infer_ms:5.1f} ms", (380, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    cv2.putText(p, f"Umbral {thr:.2f}", (600, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
    cv2.putText(p, "[+/-] umbral  [p] pausa  [q] salir", (600, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1,
                cv2.LINE_AA)
    x = 930
    for c in range(len(CLASS_NAMES)):
        n = sum(1 for d in dets if d[0] == c and d[1] >= thr)
        cv2.rectangle(p, (x, 14), (x + 16, 30), CLASS_COLORS[c], -1)
        cv2.putText(p, f"{CLASS_NAMES[c]}: {n}", (x + 22, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        x += 165
    if aviso:
        cv2.putText(p, aviso, (930, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1, cv2.LINE_AA)
    return p


# ---------------------------------------------------------------- modelo
def run_model(model, frame, floor, retina):
    r = model.predict(frame, imgsz=(IMG_H, IMG_W), conf=floor, device="cpu",
                      retina_masks=retina, verbose=False)[0]
    dets = []
    if r.boxes is None or len(r.boxes) == 0:
        return dets
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    boxes = r.boxes.xyxy.cpu().numpy()
    polys = r.masks.xy if r.masks is not None else [None] * len(cls)
    for c, s, b, poly in zip(cls, conf, boxes, polys):
        dets.append((int(c), float(s), b, None if poly is None or len(poly) == 0 else np.asarray(poly)))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--source", default="banda", help="banda | carpeta | video.mp4 | 0 (cámara)")
    ap.add_argument("--step", type=int, default=64, help="píxeles que avanza la banda por cuadro")
    ap.add_argument("--solo-defectos", action="store_true", help="banda solo con imágenes que tienen defectos")
    ap.add_argument("--conf", type=float, default=0.20, help="umbral inicial")
    ap.add_argument("--retina", action="store_true", help="máscaras a resolución completa (más lento)")
    ap.add_argument("--scale", type=float, default=1.0, help="escala de la ventana (ej. 0.8)")
    ap.add_argument("--save", default=None, help="grabar el resultado en un .mp4 (video de respaldo)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-show", action="store_true", help="sin ventana (para pruebas)")
    ap.add_argument("--loop", action="store_true", help="repetir el video al terminar")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ultralytics import YOLO
    print(f"Cargando modelo: {args.model}")
    model = YOLO(args.model, task="segment")
    source = make_source(args)

    state = {"thr": float(np.clip(args.conf, 0.05, 0.95))}
    if not args.no_show:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar("Umbral %", WIN, int(state["thr"] * 100), 95,
                           lambda v: state.update(thr=max(v, 5) / 100))

    writer = None
    frame_times = deque(maxlen=30)
    all_frame_ms, all_infer_ms = [], []
    paused, last_out, n = False, None, 0
    t_prev = time.perf_counter()
    aviso = ""

    # calentamiento: los primeros cuadros siempre son más lentos
    dummy = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    for _ in range(3):
        run_model(model, dummy, 0.5, args.retina)

    try:
        for raw in source:
            if paused:
                out = last_out
            else:
                frame = sanitize(raw)
                dets, infer_ms = [], 0.0
                if frame is None:
                    aviso = "Cuadro vacio o invalido: se omite"
                    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)
                else:
                    try:
                        t0 = time.perf_counter()
                        dets = run_model(model, frame, max(0.05, state["thr"] / 2), args.retina)
                        infer_ms = (time.perf_counter() - t0) * 1000
                        aviso = ""
                    except Exception as e:  # el sistema no se cae: avisa y sigue
                        aviso = f"Error del modelo: {type(e).__name__}"
                        print(f"AVISO: {e}")
                thr = state["thr"]
                altos = [d for d in dets if d[1] >= thr]
                bajos = [d for d in dets if d[1] < thr]
                if altos:
                    clases = sorted({CLASS_NAMES[d[0]] for d in altos})
                    estado, color = "DEFECTO DETECTADO", RED
                    if not aviso:
                        aviso = "Clases: " + ", ".join(c.replace("defecto_", "") for c in clases)
                elif bajos:
                    estado, color = "REVISAR: conf. baja", YELLOW
                else:
                    estado, color = "SIN DEFECTOS", GREEN

                vis = draw_detections(frame, dets, thr)
                now = time.perf_counter()
                frame_times.append(now - t_prev)
                t_prev = now
                fps = len(frame_times) / sum(frame_times) if frame_times else 0.0
                out = np.vstack([panel(vis.shape[1], fps, infer_ms, thr, dets, estado, color, aviso), vis])
                last_out = out
                n += 1
                if n > 5:
                    all_frame_ms.append(frame_times[-1] * 1000)
                    all_infer_ms.append(infer_ms)

            if args.save and not paused:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
                writer.write(out)

            if not args.no_show:
                show = out if args.scale == 1.0 else cv2.resize(out, None, fx=args.scale, fy=args.scale)
                cv2.imshow(WIN, show)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    paused = not paused
                    t_prev = time.perf_counter()
                elif key in (ord("+"), ord("=")):
                    state["thr"] = min(0.95, state["thr"] + 0.05)
                    cv2.setTrackbarPos("Umbral %", WIN, int(state["thr"] * 100))
                elif key == ord("-"):
                    state["thr"] = max(0.05, state["thr"] - 0.05)
                    cv2.setTrackbarPos("Umbral %", WIN, int(state["thr"] * 100))
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if all_frame_ms:
        f, m = np.array(all_frame_ms), np.array(all_infer_ms)
        res = {"cuadros": int(len(f)), "fps_medio": round(1000 / f.mean(), 1),
               "ms_cuadro_media": round(float(f.mean()), 1), "ms_cuadro_p95": round(float(np.percentile(f, 95)), 1),
               "ms_modelo_media": round(float(m.mean()), 1), "modelo": args.model, "fuente": args.source,
               "retina_masks": args.retina, "procesador": platform.processor(), "sistema": platform.platform()}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "demo_rendimiento.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\nCuadros: {res['cuadros']} · FPS medio: {res['fps_medio']} · "
              f"ms/cuadro: {res['ms_cuadro_media']} (p95 {res['ms_cuadro_p95']}) · modelo: {res['ms_modelo_media']} ms")
        print(f"Guardado en {RESULTS_DIR / 'demo_rendimiento.json'}")
    if args.save:
        print(f"Video guardado en {args.save}")


if __name__ == "__main__":
    main()
