"""
Predictor Module
Memuat model ML dan menyediakan fungsi prediksi stunting.
"""

import re
import json
import joblib
import numpy as np
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"

# Singleton model & metadata
_model = None
_metadata = None


def load_model():
    """Load model dan metadata saat startup."""
    global _model, _metadata

    model_path = MODELS_DIR / "best_model_random_forest.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}\n"
            "Jalankan: python export_model.py"
        )

    _model = joblib.load(model_path)

    if meta_path.exists():
        with open(meta_path) as f:
            _metadata = json.load(f)
    else:
        # Default metadata
        _metadata = {
            "classes": {"0": "Tidak Stunting", "1": "Stunting"},
            "features": [],
        }

    return _model, _metadata


def get_model():
    if _model is None:
        load_model()
    return _model


def get_metadata():
    if _metadata is None:
        load_model()
    return _metadata


# -- Encoding maps --
GENDER_MAP = {"laki-laki": 0, "laki laki": 0, "male": 0, "l": 0, "perempuan": 1, "female": 1, "p": 1}
CLASS_NAMES = {0: "Tidak Stunting", 1: "Stunting"}


def predict_structured(jenis_kelamin: int, umur_bulan: float, tinggi_badan_cm: float) -> dict:
    """
    Prediksi dari input terstruktur.
    jenis_kelamin: 0 = laki-laki, 1 = perempuan
    umur_bulan: usia dalam bulan
    tinggi_badan_cm: tinggi badan dalam cm
    """
    model = get_model()
    features = np.array([[jenis_kelamin, umur_bulan, tinggi_badan_cm]])

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    return {
        "prediction": prediction,
        "status": CLASS_NAMES[prediction],
        "confidence": round(float(probabilities[prediction]), 4),
        "probabilities": {
            "tidak_stunting": round(float(probabilities[0]), 4),
            "stunting": round(float(probabilities[1]), 4),
        },
        "input": {
            "jenis_kelamin": "laki-laki" if jenis_kelamin == 0 else "perempuan",
            "umur_bulan": umur_bulan,
            "tinggi_badan_cm": tinggi_badan_cm,
        },
    }


def parse_prompt(prompt: str) -> dict | None:
    """
    Ekstrak fitur dari prompt bahasa natural.

    Contoh prompt yang didukung:
      - "Anak laki-laki usia 24 bulan, tinggi 80 cm"
      - "Perempuan, 12 bulan, 70cm"
      - "Balita perempuan umur 36 bulan tinggi badan 85.5 cm"
      - "male, 24 months, height 80cm"
    """
    text = prompt.lower().strip()

    # -- Deteksi jenis kelamin --
    jenis_kelamin = None
    gender_patterns = [
        (r"\b(laki[\s-]?laki|male|pria|cowok)\b", 0),
        (r"\b(perempuan|female|wanita|cewek)\b", 1),
    ]
    for pattern, value in gender_patterns:
        if re.search(pattern, text):
            jenis_kelamin = value
            break

    # -- Deteksi umur (bulan) --
    umur = None
    umur_patterns = [
        r"(?:usia|umur|age)\s*[:\s]?\s*(\d+(?:\.\d+)?)\s*(?:bulan|bln|months?|mo)",
        r"(\d+(?:\.\d+)?)\s*(?:bulan|bln|months?|mo)",
    ]
    for pattern in umur_patterns:
        match = re.search(pattern, text)
        if match:
            umur = float(match.group(1))
            break

    # -- Deteksi tinggi badan (cm) --
    tinggi = None
    tinggi_patterns = [
        r"(?:tinggi|tinggi\s*badan|height|tb)\s*[:\s]?\s*(\d+(?:\.\d+)?)\s*(?:cm|centimeter)?",
        r"(\d+(?:\.\d+)?)\s*cm",
    ]
    for pattern in tinggi_patterns:
        match = re.search(pattern, text)
        if match:
            tinggi = float(match.group(1))
            break

    # -- Deteksi berat badan (untuk info, tidak dipakai model) --
    berat = None
    berat_patterns = [
        r"(?:berat|berat\s*badan|weight|bb)\s*[:\s]?\s*(\d+(?:\.\d+)?)\s*(?:kg|kilogram)?",
        r"(\d+(?:\.\d+)?)\s*kg",
    ]
    for pattern in berat_patterns:
        match = re.search(pattern, text)
        if match:
            berat = float(match.group(1))
            break

    # Cek apakah semua fitur yang diperlukan berhasil diekstrak
    missing = []
    if jenis_kelamin is None:
        missing.append("jenis_kelamin (laki-laki/perempuan)")
    if umur is None:
        missing.append("umur_bulan (usia dalam bulan)")
    if tinggi is None:
        missing.append("tinggi_badan_cm (tinggi badan dalam cm)")

    if missing:
        return {"error": True, "missing_fields": missing, "parsed": {
            "jenis_kelamin": jenis_kelamin,
            "umur_bulan": umur,
            "tinggi_badan_cm": tinggi,
            "berat_badan_kg": berat,
        }}

    return {
        "error": False,
        "jenis_kelamin": jenis_kelamin,
        "umur_bulan": umur,
        "tinggi_badan_cm": tinggi,
        "berat_badan_kg": berat,  # info tambahan
    }
