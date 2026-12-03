"""Experimento 4 (E4): exportar un modelo YOLO y medir la latencia antes y después
(indicadores C2 y C5).

Exporta best.pt a formatos optimizados para CPU y mide, en ESTA computadora y con
las mismas condiciones que evaluate.py (imagen completa 1600x256, máscaras a
resolución completa), cuántos milisegundos tarda cada uno por imagen.

Formatos:
  pytorch   -> el modelo original (referencia "antes")
  onnx      -> ONNX Runtime, FP32
  openvino  -> OpenVINO, FP32 (suele ser el más rápido en CPU, también en AMD)
  openvino_int8 -> OpenVINO cuantizado a 8 bits (opcional, --int8; usa tiles de val
                   para calibrar, así que requiere data/yolo/ en la laptop)

Uso:
  python src/export_benchmark.py --weights runs/segment/e1_yolo26n_seg/weights/best.pt --name e1_yolo26n_seg
  python src/export_benchmark.py --weights runs/segment/e2_yolo26s_seg/weights/best.pt --name e2_yolo26s_seg

Resultados: eval/results/latencia_<name>.json y una tabla en
docs/robustez_y_despliegue.md (se agrega una sección por modelo).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import IMG_H, IMG_W, RAW_DIR, RESULTS_DIR, ROOT, SEED, SPLIT_CSV, YOLO_DIR
from utils import set_seed


def size_mb(path: Path) -> float:
    path = Path(path)
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6
    return path.stat().st_size / 1e6


def benchmark(weights, images, warmup=5):
    from ultralytics import YOLO
    model = YOLO(str(weights), task="segment")
    times = []
    for k, img in enumerate(images):
        t0 = time.perf_counter()
        model.predict(img, imgsz=(IMG_H, IMG_W), conf=0.05, device="cpu",
                      retina_masks=True, verbose=False)
        if k >= warmup:
            times.append(time.perf_counter() - t0)
    t = np.array(times) * 1000
    return {"ms_media": round(float(t.mean()), 1), "ms_p95": round(float(np.percentile(t, 95)), 1),
            "fps": round(1000 / float(t.mean()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=100, help="imágenes de val para medir")
    ap.add_argument("--int8", action="store_true", help="agrega OpenVINO INT8 (más lento de exportar)")
    args = ap.parse_args()
    set_seed(SEED)
    from ultralytics import YOLO
    import ultralytics

    split = pd.read_csv(SPLIT_CSV)
    ids = split.loc[split.split == "val", "ImageId"].tolist()[:args.n + 5]
    images = [cv2.imread(str(RAW_DIR / "train_images" / i)) for i in ids]

    weights = Path(args.weights)
    variantes = [("pytorch", weights)]
    export_kw = dict(imgsz=(IMG_H, IMG_W), batch=1, dynamic=False, device="cpu")
    print("Exportando a ONNX...")
    variantes.append(("onnx", Path(YOLO(str(weights)).export(format="onnx", simplify=True, **export_kw))))
    print("Exportando a OpenVINO FP32...")
    variantes.append(("openvino", Path(YOLO(str(weights)).export(format="openvino", **export_kw))))
    if args.int8:
        print("Exportando a OpenVINO INT8 (calibración con tiles de val)...")
        variantes.append(("openvino_int8", Path(YOLO(str(weights)).export(
            format="openvino", int8=True, data=str(YOLO_DIR / "dataset.yaml"), **export_kw))))

    filas = []
    for nombre, ruta in variantes:
        print(f"Midiendo {nombre} sobre {args.n} imágenes...")
        r = benchmark(ruta, images)
        filas.append({"formato": nombre, "ruta": str(ruta), "tamano_MB": round(size_mb(ruta), 1), **r})
        print(f"  {r['ms_media']} ms/imagen ({r['fps']} FPS)")

    base = filas[0]["ms_media"]
    for f in filas:
        f["aceleracion"] = round(base / f["ms_media"], 2)
        f["cumple_10fps"] = f["ms_media"] <= 100

    meta = {"modelo": args.name, "imagenes": args.n, "entrada": f"{IMG_W}x{IMG_H}",
            "procesador": platform.processor(), "sistema": platform.platform(),
            "ultralytics": ultralytics.__version__, "resultados": filas}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"latencia_{args.name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    tabla = ["| Formato | Tamaño (MB) | ms/imagen (media) | ms p95 | FPS | Aceleración | ¿≥ 10 FPS? |",
             "|---|---|---|---|---|---|---|"]
    for f in filas:
        tabla.append(f"| {f['formato']} | {f['tamano_MB']} | {f['ms_media']} | {f['ms_p95']} | "
                     f"{f['fps']} | {f['aceleracion']}× | {'Sí' if f['cumple_10fps'] else 'No'} |")
    seccion = (f"\n## Latencia: {args.name}\n\n"
               f"CPU: {platform.processor() or 'ver README'} · {platform.platform()} · "
               f"{args.n} imágenes de val de {IMG_W}×{IMG_H}, máscaras a resolución completa.\n\n"
               + "\n".join(tabla) + "\n")
    doc = ROOT / "docs" / "robustez_y_despliegue.md"
    if not doc.exists():
        doc.write_text("# Robustez y despliegue\n", encoding="utf-8")
    doc.write_text(doc.read_text(encoding="utf-8") + seccion, encoding="utf-8")
    print("\n" + "\n".join(tabla))
    print(f"\nGuardado en {RESULTS_DIR / f'latencia_{args.name}.json'} y {doc}")


if __name__ == "__main__":
    main()
