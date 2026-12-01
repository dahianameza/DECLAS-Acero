"""U-Net ResNet34 + cabeza de clasificación, imagen completa.

Usa EXACTAMENTE las mismas particiones (data/splits/split.csv) que YOLO, para que
la comparación sea justa. No necesita los tiles de make_yolo_dataset.py.

Ejemplos:
  # Prueba rápida (verifica que todo corre, ~2 min en GPU)
  python src/train_unet.py --epochs 1 --limit-train 200 --limit-val 100 --name e3_smoke

  # Entrenamiento completo (pensado para GPU de Kaggle)
  python src/train_unet.py

  # Reanudar si se interrumpió
  python src/train_unet.py --resume

Control de sobreajuste (D2): early stopping sobre el Dice de validación,
weight decay, dropout en la cabeza de clasificación y aumentos de datos.
Guarda: runs/unet/<name>/{best.pt, last.pt, history.csv, curvas.png, experiment.json}
"""
import argparse
import json
import platform
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import CLASS_NAMES, NUM_CLASSES, RAW_DIR, RUNS_DIR, SEED, SPLIT_CSV  # noqa: E402
from unet_common import SteelDataset, build_model, total_loss  # noqa: E402
from utils import group_annotations, load_annotations, set_seed  # noqa: E402


@torch.no_grad()
def validate(model, loader, device, use_amp):
    """Pérdida de validación, Dice por clase en imágenes positivas y F1 de la cabeza."""
    model.eval()
    loss_sum, n_batches = 0.0, 0
    dice_sum = np.zeros(NUM_CLASSES)
    dice_n = np.zeros(NUM_CLASSES)
    tp = np.zeros(NUM_CLASSES)
    fp = np.zeros(NUM_CLASSES)
    fn = np.zeros(NUM_CLASSES)
    for x, y, labels in loader:
        x, y, labels = x.to(device), y.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            mask_logits, cls_logits = model(x)
        loss_sum += total_loss(mask_logits, y, cls_logits, labels).item()
        n_batches += 1
        pred = torch.sigmoid(mask_logits.float()) > 0.5
        gt = y > 0.5
        inter = (pred & gt).sum((2, 3)).float()
        den = (pred.sum((2, 3)) + gt.sum((2, 3))).float()
        pos = gt.flatten(2).any(2)                                     # (B, C) clase presente
        dice = torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den))
        dice_sum += (dice * pos).sum(0).cpu().numpy()
        dice_n += pos.sum(0).cpu().numpy()
        cls_pred = torch.sigmoid(cls_logits.float()) > 0.5
        lab = labels > 0.5
        tp += (cls_pred & lab).sum(0).cpu().numpy()
        fp += (cls_pred & ~lab).sum(0).cpu().numpy()
        fn += (~cls_pred & lab).sum(0).cpu().numpy()
    dice_pos = np.divide(dice_sum, dice_n, out=np.zeros(NUM_CLASSES), where=dice_n > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(NUM_CLASSES), where=(2 * tp + fp + fn) > 0)
    return loss_sum / max(n_batches, 1), dice_pos, f1


def plot_history(hist: pd.DataFrame, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="entrenamiento")
    ax[0].plot(hist.epoch, hist.val_loss, label="validación")
    ax[0].set_title("Pérdida")
    ax[0].set_xlabel("Época")
    ax[0].legend()
    for c in range(NUM_CLASSES):
        ax[1].plot(hist.epoch, hist[f"dice_pos_c{c + 1}"], label=CLASS_NAMES[c])
    ax[1].plot(hist.epoch, hist.score, "k--", label="promedio (criterio)")
    ax[1].set_title("Dice en imágenes positivas (validación)")
    ax[1].set_xlabel("Época")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e3_unet_r34")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7, help="early stopping (épocas sin mejorar)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-train", type=int, default=None, help="solo para pruebas rápidas")
    ap.add_argument("--limit-val", type=int, default=None, help="solo para pruebas rápidas")
    ap.add_argument("--resume", action="store_true", help="continuar desde last.pt")
    args = ap.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"Dispositivo: {device} | torch {torch.__version__}")

    split = pd.read_csv(SPLIT_CSV)
    ann = group_annotations(load_annotations(RAW_DIR / "train.csv"))
    train_ids = split.loc[split.split == "train", "ImageId"].tolist()[:args.limit_train]
    val_ids = split.loc[split.split == "val", "ImageId"].tolist()[:args.limit_val]
    print(f"train: {len(train_ids)} imágenes | val: {len(val_ids)} imágenes")

    g = torch.Generator()
    g.manual_seed(SEED)
    train_dl = DataLoader(SteelDataset(train_ids, ann, augment=True), batch_size=args.batch,
                          shuffle=True, num_workers=args.workers, pin_memory=use_amp,
                          drop_last=True, generator=g, persistent_workers=args.workers > 0)
    val_dl = DataLoader(SteelDataset(val_ids, ann), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=use_amp)

    run_dir = RUNS_DIR / "unet" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.encoder, pretrained=not args.resume).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start, best, bad, history, elapsed = 1, -1.0, 0, [], 0.0
    if args.resume:
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, bad, history, elapsed = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"], ck["elapsed"]
        print(f"Reanudando desde la época {start}")

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, n = 0.0, 0
        for k, (x, y, labels) in enumerate(train_dl, 1):
            x, y, labels = x.to(device, non_blocking=True), y.to(device, non_blocking=True), labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                mask_logits, cls_logits = model(x)
            loss = total_loss(mask_logits, y, cls_logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            n += 1
            if k % 200 == 0:
                print(f"  época {epoch} · lote {k}/{len(train_dl)} · pérdida {run_loss / n:.4f}", flush=True)
        sched.step()

        val_loss, dice_pos, f1 = validate(model, val_dl, device, use_amp)
        score = float(dice_pos.mean())
        elapsed += time.time() - t0
        row = {"epoch": epoch, "time_s": round(elapsed, 1), "train_loss": run_loss / max(n, 1),
               "val_loss": val_loss, "score": score, "lr": opt.param_groups[0]["lr"],
               **{f"dice_pos_c{c + 1}": float(dice_pos[c]) for c in range(NUM_CLASSES)},
               **{f"f1_cls_c{c + 1}": float(f1[c]) for c in range(NUM_CLASSES)}}
        history.append(row)

        improved = score > best
        if improved:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "encoder": args.encoder, "epoch": epoch,
                        "score": score}, run_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad,
                    "history": history, "elapsed": elapsed}, run_dir / "last.pt")
        hist = pd.DataFrame(history)
        hist.to_csv(run_dir / "history.csv", index=False)
        plot_history(hist, run_dir / "curvas.png")
        print(f"Época {epoch}/{args.epochs} · train {row['train_loss']:.4f} · val {val_loss:.4f} · "
              f"Dice pos {np.round(dice_pos, 3)} · promedio {score:.4f}{'  ← mejor' if improved else ''} "
              f"· {time.time() - t0:.0f}s", flush=True)
        if bad >= args.patience:
            print(f"Early stopping: {args.patience} épocas sin mejorar.")
            break

    meta = {**vars(args), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if use_amp else None,
            "seed": SEED, "best_score": best,
            "best_epoch": int(pd.DataFrame(history).sort_values("score").epoch.iloc[-1]),
            "epochs_run": len(history), "train_minutes": round(elapsed / 60, 1),
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "torch": torch.__version__, "python": platform.python_version()}
    (run_dir / "experiment.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nListo. Mejor Dice promedio en val: {best:.4f} (época {meta['best_epoch']}) -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()