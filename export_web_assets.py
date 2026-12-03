# export_web_assets.py
import os
import shutil
import subprocess
import keras
import pandas as pd

MODEL_PATH = "./outputs/fold0_best.keras"   # Swap to any fold0..4 or breakhis_*_classifier.keras
OOF_CSV = "./outputs/oof_predictions.csv"
PATIENT_CSV = "./outputs/patient_predictions.csv"
BREAKHIS_ROOT = "./BreaKHis_v1/histology_slides/breast"

WEB_DIR = "./web-deployer"
PUBLIC_MODEL_DIR = f"{WEB_DIR}/public/model"
PUBLIC_DATA_DIR = f"{WEB_DIR}/public/data"
PUBLIC_IMAGES_DIR = f"{WEB_DIR}/public/images"
TMP_SAVED_MODEL = "./tmp_saved_model"

os.makedirs(PUBLIC_MODEL_DIR, exist_ok=True)
os.makedirs(PUBLIC_DATA_DIR, exist_ok=True)
os.makedirs(PUBLIC_IMAGES_DIR, exist_ok=True)

# 1. Convert Keras model -> SavedModel -> TensorFlow.js GraphModel
model = keras.models.load_model(MODEL_PATH)
model.export(TMP_SAVED_MODEL)
subprocess.run(
    [
        "tensorflowjs_converter",
        "--input_format=tf_saved_model",
        "--output_format=tf_graph_model",
        TMP_SAVED_MODEL,
        PUBLIC_MODEL_DIR,
    ],
    check=True,
)
shutil.rmtree(TMP_SAVED_MODEL)

# 2. Copy CSVs into public/data/
shutil.copy2(OOF_CSV, f"{PUBLIC_DATA_DIR}/oof_predictions.csv")
shutil.copy2(PATIENT_CSV, f"{PUBLIC_DATA_DIR}/patient_predictions.csv")

# 3. Copy referenced BreaKHis images into public/images/ preserving relative paths
oof_df = pd.read_csv(OOF_CSV)
path_col = next(
    (c for c in ["image_path", "filepath", "file_path", "path", "filename"] if c in oof_df.columns),
    None,
)

if path_col:
    for raw_path in oof_df[path_col].dropna().unique():
        rel = str(raw_path).replace("\\", "/").lstrip("./")
        # Handle paths with or without leading BreaKHis_v1/histology_slides/breast/
        prefix = "BreaKHis_v1/histology_slides/breast/"
        rel_clean = rel[len(prefix):] if rel.startswith(prefix) else rel
        src_file = os.path.join(BREAKHIS_ROOT, rel_clean)
        if os.path.isfile(src_file):
            dst_file = os.path.join(PUBLIC_IMAGES_DIR, rel_clean)
            os.makedirs(os.path.dirname(dst_file), exist_ok=True)
            shutil.copy2(src_file, dst_file)

print("Web assets exported to ./web-deployer/public/")