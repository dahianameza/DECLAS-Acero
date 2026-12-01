"""Evaluación del Experimento 3 (U-Net) con las MISMAS métricas de imagen completa
que evaluate.py usa para YOLO, para poder compararlos en una sola tabla:

  - Clasificación por imagen: F1 macro, reporte por clase, matrices de confusión.
  - Segmentación: Dice estilo Kaggle, Dice en imágenes positivas, IoU por clase.
  - Latencia en el dispositivo actual (FPS).
  - Errores agrupados por tipo + figuras (D3).

No reporta mAP: U-Net hace segmentación semántica (una máscara por clase, sin
instancias ni confianza por objeto), así que el mAP no aplica.

Cómo decide: la cabeza de clasificación da una probabilidad por clase; si es
menor que el umbral de esa clase, la máscara de esa clase se vacía. Los umbrales
se eligen en validación (igual que con YOLO) y se reutilizan en test.

  python src/evaluate_unet.py --weights runs/unet/e3_unet_r34/best.pt --split val
  python src/evaluate_unet.py --weights runs/unet/e3_unet_r34/best.pt --split test
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score

from config import CLASS_NAMES, FIG_DIR, NUM_CLASSES, RAW_DIR, RESULTS_DIR, SEED, SPLIT_CSV
from evaluate import plot_confusions, tune_thresholds
from unet_common import build_model, read_gray, to_tensor
from utils import build_masks, group_annotations, load_annotations, overlay_masks, set_seed


@torch.inference_mode()
def predict(model, gray):
    """Devuelve (máscaras binarias (4,H,W) sin filtrar, probabilidades por clase (4,))."""
    mask_logits, cls_logits = model(to_tensor(gray)[None])
    masks = (torch.sigmoid(mask_logits)[0] > 0.5).numpy()
    probs = torch.sigmoid(cls_logits)[0].numpy()
    return masks, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--name", default="e3_unet_r34")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-error-figs", type=int, default=12)
    args = ap.parse_args()
    set_seed(SEED)

    ck = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = build_model(ck["encoder"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.name}_{args.split}"

    split_df = pd.read_csv(SPLIT_CSV)
    image_ids = split_df.loc[split_df.split == args.split, "ImageId"].tolist()[:args.limit]
    ann_by_image = group_annotations(load_annotations(RAW_DIR / "train.csv"))
    y_true = split_df.set_index("ImageId").loc[image_ids, [f"has_c{c}" for c in range(1, 5)]].to_numpy()

    # Una pasada: por imagen y clase se guardan solo conteos (no las máscaras)
    n = len(image_ids)
    inter = np.zeros((n, NUM_CLASSES))
    g_sum = np.zeros((n, NUM_CLASSES))
    p_sum = np.zeros((n, NUM_CLASSES))
    scores = np.zeros((n, NUM_CLASSES))
    times = []
    print(f"== Predicción sobre {n} imágenes completas 1600x256 (CPU) ==")
    for i, img_id in enumerate(image_ids):
        gray = read_gray(img_id)
        t0 = time.perf_counter()
        masks, probs = predict(model, gray)
        if i >= 5:
            times.append(time.perf_counter() - t0)
        gt = build_masks(ann_by_image, img_id).astype(bool)
        inter[i] = np.logical_and(gt, masks).sum((1, 2))
        g_sum[i] = gt.sum((1, 2))
        p_sum[i] = masks.sum((1, 2))
        scores[i] = probs
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n}", flush=True)
    sec = float(np.mean(times)) if times else float("nan")

    # Umbrales por clase: se eligen en val y se reutilizan en test
    thr_path = RESULTS_DIR / f"thresholds_{args.name}.json"
    if args.split == "val":
        thr = tune_thresholds(y_true, scores)
        thr_path.write_text(json.dumps(dict(zip(CLASS_NAMES, thr)), indent=2))
        print(f"Umbrales elegidos en validación: {thr} -> {thr_path}")
    else:
        if not thr_path.exists():
            raise SystemExit("Primero corre --split val para elegir umbrales (no se ajustan en test).")
        thr = list(json.loads(thr_path.read_text()).values())
    y_pred = (scores >= np.array(thr)).astype(int)

    # Si la cabeza dice "no está", la máscara de esa clase queda vacía
    keep = y_pred.astype(bool)
    inter_k, p_k = inter * keep, p_sum * keep
    den = g_sum + p_k
    dice = np.where(den == 0, 1.0, 2 * inter_k / np.maximum(den, 1))

    results = {"experimento": args.name, "modelo": f"U-Net {ck['encoder']} + cabeza de clasificación",
               "split": args.split, "pesos": args.weights, "dispositivo": "cpu",
               "mejor_epoca": ck.get("epoch"), "parametros_M": round(n_params / 1e6, 2),
               "tamano_MB": round(os.path.getsize(args.weights) / 1e6, 1),
               "latencia_ms_por_imagen": round(1000 * sec, 1),
               "fps": round(1 / sec, 1) if sec > 0 else None,
               "umbrales": dict(zip(CLASS_NAMES, thr))}
    results["clasificacion"] = {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "reporte": classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                         output_dict=True, zero_division=0),
        "acc_binaria_defecto": float((y_true.any(1) == y_pred.any(1)).mean()),
    }
    seg = {"dice_kaggle": float(dice.mean()), "por_clase": {}}
    for c in range(NUM_CLASSES):
        pos = y_true[:, c] == 1
        union = (g_sum[:, c] + p_k[:, c] - inter_k[:, c]).sum()
        seg["por_clase"][CLASS_NAMES[c]] = {
            "dice_kaggle": float(dice[:, c].mean()),
            "dice_en_positivas": float(dice[pos, c].mean()) if pos.any() else None,
            "iou_global": float(inter_k[:, c].sum() / union) if union else None,
            "imagenes_positivas": int(pos.sum())}
    results["segmentacion"] = seg
    plot_confusions(y_true, y_pred, FIG_DIR / f"{tag}_confusion.png",
                    f"{args.name} · {args.split} · F1 macro = {results['clasificacion']['f1_macro']:.3f}")

    # Errores (mismas reglas que evaluate.py)
    errors = []
    for i, img_id in enumerate(image_ids):
        for c in range(NUM_CLASSES):
            if y_true[i, c] and not y_pred[i, c]:
                errors.append((img_id, "falso_negativo", CLASS_NAMES[c], scores[i, c], dice[i, c]))
            elif y_pred[i, c] and not y_true[i, c]:
                errors.append((img_id, "falso_positivo", CLASS_NAMES[c], scores[i, c], dice[i, c]))
            elif y_true[i, c] and y_pred[i, c] and dice[i, c] < 0.3:
                errors.append((img_id, "mala_localizacion", CLASS_NAMES[c], scores[i, c], dice[i, c]))
    err_df = pd.DataFrame(errors, columns=["ImageId", "tipo", "clase", "score", "dice"])
    err_df.to_csv(RESULTS_DIR / f"{tag}_errores.csv", index=False)
    results["errores_por_tipo"] = {f"{k[0]}|{k[1]}": int(v)
                                   for k, v in err_df.groupby(["tipo", "clase"]).size().items()}

    err_dir = FIG_DIR / f"{tag}_errores"
    err_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for tipo, g in err_df.groupby("tipo"):
        for row in g.iloc[rng.permutation(len(g))[:max(1, args.n_error_figs // 3)]].itertuples():
            gray = read_gray(row.ImageId)
            masks, probs = predict(model, gray)
            masks = masks & (probs >= np.array(thr))[:, None, None]
            top = overlay_masks(gray, build_masks(ann_by_image, row.ImageId))
            bot = overlay_masks(gray, masks.astype(np.uint8))
            cv2.putText(top, f"REAL  {row.ImageId}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(bot, f"PRED  {tipo} {row.clase} prob={row.score:.2f}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(str(err_dir / f"{tipo}_{row.clase}_{row.ImageId}"), np.vstack([top, bot]))

    out = RESULTS_DIR / f"{tag}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    print("\n== Resumen ==")
    print(f"F1 macro (imagen): {results['clasificacion']['f1_macro']:.3f}")
    print(f"Dice Kaggle: {seg['dice_kaggle']:.3f}")
    for c, v in seg["por_clase"].items():
        print(f"  {c}: dice_pos={v['dice_en_positivas']} iou={v['iou_global']}")
    print(f"Latencia: {results['latencia_ms_por_imagen']} ms/imagen ({results['fps']} FPS) en CPU")
    print(f"Parámetros: {results['parametros_M']} M · tamaño: {results['tamano_MB']} MB")
    print(f"Resultados -> {out}")


if __name__ == "__main__":
    main()