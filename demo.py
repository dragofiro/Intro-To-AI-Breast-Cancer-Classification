import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import tempfile
import tkinter as tk
from tkinter import ttk
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf

try:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass

IMG_SIZE = (224, 224)
VIEW_SIZE = (336, 336)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

OUTPUTS_DIR = Path("outputs")
DEFAULT_DATA_DIR = Path("BreaKHis_v1/histology_slides/breast")
DEFAULT_THRESHOLD_FILE = OUTPUTS_DIR / "threshold.json"
DEFAULT_MIN_MODELS = [
    OUTPUTS_DIR / "fold4_best.keras",
    OUTPUTS_DIR / "fold4_best_hm.keras",
]
ALL_FOLD_MODELS = [
    OUTPUTS_DIR / f"fold{fold}_{suffix}.keras"
    for fold in range(5)
    for suffix in ("best", "best_hm")
]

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

MALIGNANT_SUBTYPES = {
    "ductal_carcinoma",
    "lobular_carcinoma",
    "mucinous_carcinoma",
    "papillary_carcinoma",
}


class SpatialStatsLayer(keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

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


def build_base_model(num_classes: int = 8) -> keras.Model:
    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="input_layer")
    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(*IMG_SIZE, 3),
        name="efficientnetb0",
    )
    x = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="base_classifier")


def build_heatmap_model(num_classes: int = 8) -> keras.Model:
    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="input_layer")
    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(*IMG_SIZE, 3),
        name="efficientnetb0",
    )
    feat = base(inputs, training=False)
    stats = SpatialStatsLayer(name="spatial_stats")(feat)
    hm = keras.layers.Conv2D(1, 1, activation="sigmoid", padding="same", name="heatmap_conv")(stats)
    hm = HeatmapSparsityLoss(name="heatmap_sparsity")(hm)
    pooled = keras.layers.GlobalAveragePooling2D()(feat * hm)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(pooled)
    return keras.Model(inputs, outputs, name="heatmap_classifier")


def extract_weights_to_temp(keras_path: Path, tmp_dir: Path) -> Path:
    if not keras_path.exists():
        raise FileNotFoundError(f"Model file not found: {keras_path}")
    target = tmp_dir / f"{keras_path.stem}_{abs(hash(str(keras_path.resolve())))}.weights.h5"
    if not target.exists():
        with zipfile.ZipFile(keras_path, "r") as zf:
            if "model.weights.h5" not in zf.namelist():
                raise KeyError(f"'model.weights.h5' not found inside {keras_path}")
            with zf.open("model.weights.h5") as src, open(target, "wb") as dst:
                dst.write(src.read())
    return target


def load_fast_runners(model_paths: list[Path]) -> tuple[list[tuple[str, object]], tempfile.TemporaryDirectory]:
    """Extract weights in parallel, build graphs, and compile @tf.function forward passes."""
    tmp_ctx = tempfile.TemporaryDirectory()
    tmp_dir = Path(tmp_ctx.name)

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(model_paths)))) as pool:
        weight_files = list(pool.map(lambda p: extract_weights_to_temp(p, tmp_dir), model_paths))

    dummy = tf.zeros((1, *IMG_SIZE, 3), dtype=tf.float32)
    runners = []
    for mp, wf in zip(model_paths, weight_files):
        is_hm = "_hm" in mp.stem.lower()
        model = build_heatmap_model() if is_hm else build_base_model()
        model.load_weights(wf, skip_mismatch=True)

        @tf.function(input_signature=[tf.TensorSpec(shape=(1, *IMG_SIZE, 3), dtype=tf.float32)])
        def infer_fn(x, m=model):
            return m(x, training=False)

        _ = infer_fn(dummy)
        runners.append((mp.name, infer_fn))

    return runners, tmp_ctx


def load_default_threshold(threshold_path: Path, fallback: float = 0.5) -> float:
    if threshold_path.exists():
        try:
            data = json.loads(threshold_path.read_text(encoding="utf-8"))
            for key in ("threshold", "best_threshold", "optimal_threshold"):
                if key in data and isinstance(data[key], (int, float)):
                    return float(data[key])
        except Exception:
            pass
    return fallback


def parse_breakhis_path(path: Path) -> dict | None:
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
    if not img_dir.exists():
        return items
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


def preprocess_scan(img_path: Path) -> tuple[Image.Image, tf.Tensor]:
    with Image.open(img_path) as img:
        rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)[None, ...]
    return rgb, tf.convert_to_tensor(arr, dtype=tf.float32)


def evaluate_runner_on_scan(
    runner,
    batch: tf.Tensor,
    true_tumor_class: str,
    threshold: float = 0.5,
) -> tuple[str, bool]:
    """Always resolve a model's output into a clear MALIGNANT vs BENIGN decision."""
    raw_out = runner(batch)

    if isinstance(raw_out, dict):
        details = []
        pred_bin = None

        if "malignant" in raw_out:
            p_mal = float(raw_out["malignant"].numpy().reshape(-1)[0])
            pred_bin = "malignant" if p_mal >= threshold else "benign"
            conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)
            details.append(f"{pred_bin.upper()} ({conf * 100:.1f}%, p_mal={p_mal:.2f})")

        if "subtype" in raw_out:
            sub_probs = raw_out["subtype"].numpy().reshape(-1)
            sub_idx = int(np.argmax(sub_probs))
            sub_name = SUBTYPE_NAMES[sub_idx] if sub_idx < len(SUBTYPE_NAMES) else f"subtype_{sub_idx}"
            if pred_bin is None:
                p_mal = float(
                    sum(
                        sub_probs[i]
                        for i, name in enumerate(SUBTYPE_NAMES[: len(sub_probs)])
                        if name in MALIGNANT_SUBTYPES
                    )
                )
                pred_bin = "malignant" if p_mal >= threshold else "benign"
                conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)
                details.append(f"{pred_bin.upper()} ({conf * 100:.1f}%, p_mal={p_mal:.2f})")
            details.append(f"subtype: {sub_name} ({sub_probs[sub_idx] * 100:.1f}%)")

        if pred_bin is None:
            return "Unknown dict output", False
        return " | ".join(details), pred_bin == true_tumor_class

    arr = raw_out.numpy().reshape(-1)

    # Single sigmoid probability p(malignant)
    if arr.size == 1:
        p_mal = float(arr[0])
        pred_bin = "malignant" if p_mal >= threshold else "benign"
        conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)
        return f"{pred_bin.upper()} ({conf * 100:.1f}%, p_mal={p_mal:.2f})", pred_bin == true_tumor_class

    # 2-class softmax [p(benign), p(malignant)]
    if arr.size == 2:
        p_mal = float(arr[1])
        pred_bin = "malignant" if p_mal >= threshold else "benign"
        conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)
        return f"{pred_bin.upper()} ({conf * 100:.1f}%, p_mal={p_mal:.2f})", pred_bin == true_tumor_class

    # 8-class subtype softmax -> aggregate malignant subtype probabilities + top subtype
    p_mal = float(
        sum(
            arr[i]
            for i, name in enumerate(SUBTYPE_NAMES[: len(arr)])
            if name in MALIGNANT_SUBTYPES
        )
    )
    pred_bin = "malignant" if p_mal >= threshold else "benign"
    bin_conf = p_mal if pred_bin == "malignant" else (1.0 - p_mal)

    sub_idx = int(np.argmax(arr))
    pred_sub = SUBTYPE_NAMES[sub_idx] if sub_idx < len(SUBTYPE_NAMES) else f"class_{sub_idx}"
    sub_conf = float(arr[sub_idx]) * 100.0

    summary = (
        f"{pred_bin.upper()} ({bin_conf * 100:.1f}%, p_mal={p_mal:.2f}) | "
        f"subtype: {pred_sub} ({sub_conf:.1f}%)"
    )
    return summary, pred_bin == true_tumor_class


class BreakHisDemoApp:
    def __init__(
        self,
        root: tk.Tk,
        runners: list[tuple[str, object]],
        tmp_ctx: tempfile.TemporaryDirectory,
        items: list[dict],
        threshold: float = 0.5,
    ):
        self.root = root
        self.root.title("BreaKHis Classifier Demo")
        self.runners = runners
        self._tmp_ctx = tmp_ctx
        self.items = items
        self.threshold = threshold
        self.idx = 0
        self.photo = None

        top_frame = ttk.Frame(root, padding=(12, 10, 12, 4))
        top_frame.pack(fill=tk.X)
        ttk.Label(
            top_frame,
            text=f"Loaded Classifiers: {len(self.runners)}  |  Threshold: {self.threshold:.2f}",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side=tk.LEFT)
        self.progress_var = tk.StringVar()
        ttk.Label(top_frame, textvariable=self.progress_var).pack(side=tk.RIGHT)

        content_frame = ttk.Frame(root, padding=12)
        content_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(content_frame)
        left_frame.pack(side=tk.LEFT, padx=(0, 14), anchor=tk.N)

        self.img_label = ttk.Label(left_frame)
        self.img_label.pack()

        self.meta_var = tk.StringVar()
        ttk.Label(
            left_frame,
            textvariable=self.meta_var,
            font=("TkDefaultFont", 9),
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(8, 0))

        right_frame = ttk.LabelFrame(
            content_frame, text="Classifier Decisions (Malignant vs. Benign)", padding=10
        )
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.model_rows: list[tuple[tk.StringVar, tk.Label]] = []
        for model_name, _ in self.runners:
            row = ttk.Frame(right_frame)
            row.pack(fill=tk.X, pady=4)

            ttk.Label(
                row, text=f"{model_name}:", font=("TkDefaultFont", 10, "bold"), width=24
            ).pack(side=tk.LEFT, anchor=tk.N)

            pred_var = tk.StringVar()
            ttk.Label(row, textvariable=pred_var, font=("TkDefaultFont", 10)).pack(
                side=tk.LEFT, padx=(4, 12)
            )

            status_lbl = tk.Label(row, text="", font=("TkDefaultFont", 10, "bold"))
            status_lbl.pack(side=tk.RIGHT)

            self.model_rows.append((pred_var, status_lbl))

        btn_frame = ttk.Frame(root, padding=(12, 4, 12, 12))
        btn_frame.pack(fill=tk.X)

        self.next_btn = ttk.Button(btn_frame, text="Next Image →", command=self.next_image)
        self.next_btn.pack(side=tk.RIGHT)

        self.prev_btn = ttk.Button(btn_frame, text="← Previous", command=self.prev_image)
        self.prev_btn.pack(side=tk.RIGHT, padx=(0, 8))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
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

        for (_, runner), (pred_var, status_lbl) in zip(self.runners, self.model_rows):
            summary, is_correct = evaluate_runner_on_scan(
                runner, batch, true_class, threshold=self.threshold
            )
            pred_var.set(summary)
            if is_correct:
                status_lbl.configure(text="CORRECT", fg="green")
            else:
                status_lbl.configure(text="INCORRECT", fg="red")

    def next_image(self):
        if self.items:
            self.idx = (self.idx + 1) % len(self.items)
            self.show_current()

    def prev_image(self):
        if self.items:
            self.idx = (self.idx - 1) % len(self.items)
            self.show_current()

    def on_close(self):
        self._tmp_ctx.cleanup()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Interactive GUI demo for BreaKHis .keras classifiers")
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=None,
        help="One or more .keras model files (defaults to fold4_best.keras and fold4_best_hm.keras)",
    )
    parser.add_argument(
        "--all-folds",
        action="store_true",
        help="Evaluate all 10 fold checkpoints (fold0_best .. fold4_best_hm) simultaneously",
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
        default=None,
        help="Probability cutoff for malignant predictions (defaults to outputs/threshold.json or 0.5)",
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

    if args.models:
        model_paths = args.models
    elif args.all_folds:
        model_paths = ALL_FOLD_MODELS
    else:
        model_paths = DEFAULT_MIN_MODELS

    threshold = (
        args.threshold
        if args.threshold is not None
        else load_default_threshold(DEFAULT_THRESHOLD_FILE, fallback=0.5)
    )

    items = collect_breakhis_images(args.images, shuffle=args.shuffle, seed=args.seed)
    runners, tmp_ctx = load_fast_runners(model_paths)

    root = tk.Tk()
    BreakHisDemoApp(root, runners, tmp_ctx, items, threshold=threshold)
    root.mainloop()


if __name__ == "__main__":
    main()