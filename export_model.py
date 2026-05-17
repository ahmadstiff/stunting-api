"""
Export Best Model dari Proyek Skripsi Stunting
Mengambil model Random Forest (performa terbaik) dan menyimpannya
beserta metadata yang dibutuhkan oleh API.
"""

import sys
import json
import shutil
import joblib
import numpy as np
from pathlib import Path

# Path ke proyek skripsi
SKRIPSI_ROOT = Path(__file__).parent.parent / "stunting"
sys.path.insert(0, str(SKRIPSI_ROOT))

OUTPUT_DIR = Path(__file__).parent / "models"
OUTPUT_DIR.mkdir(exist_ok=True)


def export_from_existing():
    """Salin model yang sudah ada dari proyek skripsi."""
    src = SKRIPSI_ROOT / "models" / "random_forest.joblib"
    dst = OUTPUT_DIR / "best_model_random_forest.joblib"

    if not src.exists():
        print(f"ERROR: Model tidak ditemukan di {src}")
        print("Jalankan pipeline skripsi terlebih dahulu: cd ../stunting && python main.py")
        return False

    shutil.copy2(src, dst)
    print(f"Model disalin: {src} -> {dst}")
    return True


def export_fresh():
    """Train ulang model Random Forest dan simpan."""
    from src.preprocessing import DataPreprocessor
    from src.config import RAW_DATA_FILE, RF_PARAMS

    from sklearn.ensemble import RandomForestClassifier

    print("Menjalankan preprocessing pipeline...")
    preprocessor = DataPreprocessor()
    data = preprocessor.full_pipeline(RAW_DATA_FILE)

    X_train = data["X_train"]
    y_train = data["y_train"]

    print("\nTraining Random Forest...")
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)

    dst = OUTPUT_DIR / "best_model_random_forest.joblib"
    joblib.dump(model, dst)
    print(f"Model disimpan ke: {dst}")
    return True


def save_metadata():
    """Simpan metadata model (fitur, encoding, kelas)."""
    metadata = {
        "model_name": "Random Forest",
        "model_file": "best_model_random_forest.joblib",
        "task": "Binary Classification - Stunting Detection",
        "features": [
            {
                "name": "Jenis Kelamin",
                "api_field": "jenis_kelamin",
                "type": "categorical",
                "encoding": {"laki-laki": 0, "perempuan": 1},
                "description": "Jenis kelamin balita",
            },
            {
                "name": "Umur (bulan)",
                "api_field": "umur_bulan",
                "type": "numerical",
                "description": "Usia balita dalam bulan (0-60)",
            },
            {
                "name": "Tinggi Badan (cm)",
                "api_field": "tinggi_badan_cm",
                "type": "numerical",
                "description": "Tinggi badan balita dalam cm",
            },
        ],
        "feature_order": ["Jenis Kelamin", "Umur (bulan)", "Tinggi Badan (cm)"],
        "classes": {
            "0": "Tidak Stunting",
            "1": "Stunting",
        },
        "metrics": {
            "accuracy": 0.9972,
            "f1_score": 0.9972,
            "roc_auc": 0.9999,
        },
    }

    dst = OUTPUT_DIR / "model_metadata.json"
    with open(dst, "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Metadata disimpan ke: {dst}")


def verify_model_is_binary(model_path):
    """Cek apakah model yang sudah ada adalah binary classifier."""
    try:
        model = joblib.load(model_path)
        n_classes = len(model.classes_)
        if n_classes == 2 and set(model.classes_) == {0, 1}:
            return True
        print(f"  Model lama bukan binary (classes={list(model.classes_)}), perlu train ulang.")
        return False
    except Exception:
        return False


def main():
    print("=" * 60)
    print("  EXPORT MODEL TERBAIK (Random Forest)")
    print("=" * 60)

    dst = OUTPUT_DIR / "best_model_random_forest.joblib"
    src = SKRIPSI_ROOT / "models" / "random_forest.joblib"

    # Coba salin dari proyek skripsi, tapi verifikasi dulu binary
    success = False
    if src.exists():
        print(f"\nMengecek model yang ada di {src}...")
        if verify_model_is_binary(src):
            if export_from_existing():
                success = True
                print("Model binary berhasil disalin dari proyek skripsi.")

    if not success:
        print("\nTraining ulang model binary dari dataset...")
        if not export_fresh():
            print("GAGAL mengekspor model.")
            sys.exit(1)
        success = True

    save_metadata()

    # Verifikasi model bisa di-load
    print("\nVerifikasi model...")
    model = joblib.load(dst)
    print(f"  Classes: {list(model.classes_)}")
    test_input = np.array([[0, 24, 80.0]])  # laki-laki, 24 bulan, 80cm
    pred = model.predict(test_input)
    proba = model.predict_proba(test_input)
    class_names = {0: "Tidak Stunting", 1: "Stunting"}
    print(f"  Test prediksi: {class_names[pred[0]]} (confidence: {proba[0].max():.4f})")
    print("\n✅ Export selesai!")


if __name__ == "__main__":
    main()
