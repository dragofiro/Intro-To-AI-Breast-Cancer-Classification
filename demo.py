import argparse
import os
from pathlib import Path
import random
import tkinter as tk
from tkinter import ttk

import keras
import numpy as np
from PIL import Image, ImageTk

IMG_SIZE = (224, 224)
VIEW_SIZE = (336, 336)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_DATA_DIR = Path("BreaKHis_v1/histology_slides/breast")

SUBTYPE_NAMES = [
    "adenosis",
    "ductal_carcinoma",
    "fibroadenoma",
    "lobular_carcinoma",
    "mucinous_carcinoma",
    "papillary_carcinoma",
    "phyllodes_tumor",
    "tubular_adenoma",
]


class SpatialStatsLayer(keras.layers.Layer):
    def call(self, x):
        avg_pool = keras.ops.mean(x, axis=-1, keepdims=True)
        max_pool = keras.ops.max(x, axis=-1, keepdims=True)
        return keras.ops.concatenate([avg_pool, max_pool], axis=-1)


class HeatmapSparsityLoss(keras.layers.Layer):
    def __init__(self, weight=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.weight = weight

    def call(self, heatmap):
        if self.weight > 0:
            loss = keras.ops.mean(keras.ops.cast(heatmap, "float32")) * self.weight
            self.add_loss(loss)
        return heatmap

    def get_config(self):
        cfg = super().get_config()
        cfg["weight"] = self.weight
        return cfg


def parse_breakhis_path(path: Path) -> dict | None:
    """Extract tumor_class, subtype, and patient_id from BreaKHis SOB/... layout."""
    parts = list(path.parts)
    if "SOB" in parts:
        idx = parts.index("SOB")
        if idx >= 1 and idx + 2 < len(parts):
            tumor_class = parts[idx - 1].lower()
            subtype = parts[idx + 1]
            patient_id = parts[idx + 2]
            if tumor_class in {"benign", "malignant"}:
                return {
                    "filepath": path,
                    "tumor_class": tumor_class,
                    "subtype": subtype,
                    "patient_id": patient_id,
                }

    # Fallback if a subset folder only includes benign/malignant in parent names
    lower_parts = {p.lower() for p in parts[:-1]}
    if "malignant" in lower_parts:
        return {
            "filepath": path,
            "tumor_class": "malignant",
            "subtype": path.parent.name,
            "patient_id": "unknown",
        }
    if "benign" in lower_parts:
        return {
            "filepath": path,
            "tumor_class": "benign",
            "subtype": path.parent.name,
            "patient_id": "unknown",
        }
    return None


def collect_breakhis_images(img_dir: Path, shuffle: bool = False, seed: int = 42) -> list[dict]:
    items = []
    for root, _, files in os.walk(img_dir):
        for fname in sorted(files):
            p = Path(root) / fname
            if p.suffix.lower() in IMAGE_EXTS:
                meta = parse_breakhis_path(p)
                if meta is not None:
                    items.append(meta)
    items.sort(key=lambda d: str(d["filepath"]))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)
    return items


def load_keras_models(model_paths: list[Path]) -> list[tuple[str, keras.Model]]:
    custom_objs = {
        "SpatialStatsLayer": SpatialStatsLayer,
        "HeatmapSparsityLoss": HeatmapSparsityLoss,
    }
    loaded = []
    for mp in model_paths:
        if not mp.exists():
            raise FileNotFoundError(f"Model file not found: {mp}")
        model = keras.saving.load_model(mp, custom_objects=custom_objs, compile=False)
        loaded.append((mp.name, model))
    return loaded


def preprocess_scan(img_path: Path) -> tuple[Image.Image, np.ndarray]:
    with Image.open(img_path) as img:
        rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    return rgb, np.expand_dims(arr, axis=0)


def evaluate_model_on_scan(
    model: keras.Model,
    batch: np.ndarray,
    true_tumor_class: str,
    true_subtype: str,
    threshold: float = 0.5,
) -> tuple[str, bool | None]:
    """Return (summary_text, is_correct_or_none) for any supported model output shape."""
    raw_out = model(batch, training=False)

    # Multi-head output dict like {"malignant": ..., "subtype": ...}
    if isinstance(raw_out, dict):
        details = []
        is_correct = None

        if "malignant" in raw_out:
            p_mal = float(np.asarray(raw_out["malignant"]).reshape(-1)[0])
            pred_bin = "malignant" if p_mal >= threshold else "benign"
            conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)
            is_correct = pred_bin == true_tumor_class
            details.append(f"{pred_bin.upper()} ({conf * 100:.1f}%, p_mal={p_mal:.2f})")

        if "subtype" in raw_out:
            sub_probs = np.asarray(raw_out["subtype"]).reshape(-1)
            sub_idx = int(np.argmax(sub_probs))
            sub_name = SUBTYPE_NAMES[sub_idx] if sub_idx < len(SUBTYPE_NAMES) else f"subtype_{sub_idx}"
            details.append(f"subtype: {sub_name} ({sub_probs[sub_idx] * 100:.1f}%)")

        return " | ".join(details) if details else "Unknown dict output", is_correct

    arr = np.asarray(raw_out).reshape(-1)

    # Binary sigmoid output
    if arr.size == 1:
        p_mal = float(arr[0])
        pred_bin = "malignant" if p_mal >= threshold else "benign"
        conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)
        is_correct = pred_bin == true_tumor_class
        return f"{pred_bin.upper()} ({conf * 100:.1f}%, p_mal={p_mal:.2f})", is_correct

    # Softmax output (either 2 binary classes or 8 BreaKHis subtypes)
    pred_idx = int(np.argmax(arr))
    conf = float(arr[pred_idx]) * 100.0
    if arr.size == 2:
        pred_bin = "benign" if pred_idx == 0 else "malignant"
        return f"{pred_bin.upper()} ({conf:.1f}%)", pred_bin == true_tumor_class

    pred_sub = SUBTYPE_NAMES[pred_idx] if pred_idx < len(SUBTYPE_NAMES) else f"class_{pred_idx}"
    # If ground truth subtype matches known subtypes, check subtype match; otherwise check malignant vs benign
    if true_subtype in SUBTYPE_NAMES:
        return f"{pred_sub} ({conf:.1f}%)", pred_sub == true_subtype
    return f"{pred_sub} ({conf:.1f}%)", None


class BreakHisDemoApp:
    def __init__(
        self,
        root: tk.Tk,
        models: list[tuple[str, keras.Model]],
        items: list[dict],
        threshold: float = 0.5,
    ):
        self.root = root
        self.root.title("BreaKHis Classifier Demo")
        self.models = models
        self.items = items
        self.threshold = threshold
        self.idx = 0
        self.photo = None

        # Header
        top_frame = ttk.Frame(root, padding=(12, 10, 12, 4))
        top_frame.pack(fill=tk.X)
        ttk.Label(
            top_frame,
            text=f"Loaded Classifiers: {len(self.models)}",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side=tk.LEFT)
        self.progress_var = tk.StringVar()
        ttk.Label(top_frame, textvariable=self.progress_var).pack(side=tk.RIGHT)

        # Scan image + metadata
        content_frame = ttk.Frame(root, padding=12)
        content_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(content_frame)
        left_frame.pack(side=tk.LEFT, padx=(0, 14))

        self.img_label = ttk.Label(left_frame)
        self.img_label.pack()

        self.meta_var = tk.StringVar()
        ttk.Label(
            left_frame,
            textvariable=self.meta_var,
            font=("TkDefaultFont", 9),
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(8, 0))

        # Model decisions list
        right_frame = ttk.LabelFrame(content_frame, text="Classifier Decisions", padding=10)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.model_rows: list[tuple[tk.StringVar, tk.Label]] = []
        for model_name, _ in self.models:
            row = ttk.Frame(right_frame)
            row.pack(fill=tk.X, pady=4)

            ttk.Label(
                row, text=f"{model_name}:", font=("TkDefaultFont", 10, "bold"), width=28
            ).pack(side=tk.LEFT, anchor=tk.N)

            pred_var = tk.StringVar()
            ttk.Label(row, textvariable=pred_var, font=("TkDefaultFont", 10)).pack(
                side=tk.LEFT, padx=(4, 10)
            )

            status_lbl = tk.Label(row, text="", font=("TkDefaultFont", 10, "bold"))
            status_lbl.pack(side=tk.RIGHT)

            self.model_rows.append((pred_var, status_lbl))

        # Navigation buttons
        btn_frame = ttk.Frame(root, padding=(12, 4, 12, 12))
        btn_frame.pack(fill=tk.X)

        self.next_btn = ttk.Button(btn_frame, text="Next Image →", command=self.next_image)
        self.next_btn.pack(side=tk.RIGHT)

        self.prev_btn = ttk.Button(btn_frame, text="← Previous", command=self.prev_image)
        self.prev_btn.pack(side=tk.RIGHT, padx=(0, 8))

        self.show_current()

    def show_current(self):
        if not self.items:
            self.progress_var.set("0 / 0")
            self.meta_var.set("No BreaKHis images found.")
            return

        item = self.items[self.idx]
        img_path = item["filepath"]
        true_class = item["tumor_class"]
        true_subtype = item["subtype"]
        patient_id = item["patient_id"]

        display_img, batch = preprocess_scan(img_path)
        view_img = display_img.resize(VIEW_SIZE, Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(view_img)
        self.img_label.configure(image=self.photo)

        self.progress_var.set(f"Scan {self.idx + 1} / {len(self.items)}")
        self.meta_var.set(
            f"Ground Truth: {true_class.upper()} ({true_subtype})\n"
            f"Patient ID: {patient_id}\n"
            f"File: {img_path.name}"
        )

        for (_, model), (pred_var, status_lbl) in zip(self.models, self.model_rows):
            summary, is_correct = evaluate_model_on_scan(
                model, batch, true_class, true_subtype, threshold=self.threshold
            )
            pred_var.set(summary)
            if is_correct is True:
                status_lbl.configure(text="CORRECT", fg="green")
            elif is_correct is False:
                status_lbl.configure(text="INCORRECT", fg="red")
            else:
                status_lbl.configure(text="N/A", fg="gray")

    def next_image(self):
        if self.items:
            self.idx = (self.idx + 1) % len(self.items)
            self.show_current()

    def prev_image(self):
        if self.items:
            self.idx = (self.idx - 1) % len(self.items)
            self.show_current()


def main():
    parser = argparse.ArgumentParser(description="Interactive GUI demo for BreaKHis .keras classifiers")
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        required=True,
        help="One or more .keras model files to evaluate on each scan",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to BreaKHis breast histology directory",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for binary malignant predictions",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle scan order for browsing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --shuffle is set",
    )
    args = parser.parse_args()

    items = collect_breakhis_images(args.images, shuffle=args.shuffle, seed=args.seed)
    models = load_keras_models(args.models)

    root = tk.Tk()
    BreakHisDemoApp(root, models, items, threshold=args.threshold)
    root.mainloop()


if __name__ == "__main__":
    main()