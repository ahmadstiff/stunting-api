"""
Stunting Prediction API
FastAPI server untuk prediksi status stunting balita
menggunakan model Random Forest.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.predictor import (
    load_model,
    get_metadata,
    predict_structured,
    parse_prompt,
)

logging.basicConfig(level=logging.INFO)


# -- Pydantic Schemas --

class PredictRequest(BaseModel):
    """Input terstruktur untuk prediksi."""
    jenis_kelamin: int = Field(
        ..., ge=0, le=1,
        description="0 = laki-laki, 1 = perempuan"
    )
    umur_bulan: float = Field(
        ..., ge=0, le=60,
        description="Usia balita dalam bulan (0-60)"
    )
    tinggi_badan_cm: float = Field(
        ..., gt=0,
        description="Tinggi badan balita dalam cm"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "jenis_kelamin": 0,
                    "umur_bulan": 24,
                    "tinggi_badan_cm": 80.0,
                }
            ]
        }
    }


class PromptRequest(BaseModel):
    """Input prompt bahasa natural."""
    prompt: str = Field(
        ..., min_length=5,
        description="Deskripsi balita dalam bahasa natural"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"prompt": "Anak laki-laki usia 24 bulan, tinggi 80 cm"},
                {"prompt": "Balita perempuan umur 12 bulan tinggi badan 70cm"},
            ]
        }
    }


class PredictResponse(BaseModel):
    prediction: int
    status: str
    confidence: float
    probabilities: dict
    input: dict


class PromptPredictResponse(BaseModel):
    prediction: int
    status: str
    confidence: float
    probabilities: dict
    input: dict
    parsed_from_prompt: dict


# -- App Lifecycle --

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model saat startup."""
    load_model()
    logging.info("Model loaded successfully")

    yield


# -- FastAPI App --

app = FastAPI(
    title="Stunting Prediction API",
    description=(
        "API untuk prediksi status stunting balita menggunakan "
        "model Random Forest (Accuracy: 99.72%, F1: 99.72%)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS - izinkan semua origin untuk development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -- Endpoints --

@app.get("/health")
async def health_check():
    """Cek status API dan model."""
    metadata = get_metadata()
    return {
        "status": "healthy",
        "model": metadata.get("model_name", "Random Forest"),
        "metrics": metadata.get("metrics", {}),
    }


@app.get("/info")
async def model_info():
    """Informasi detail tentang model dan fitur yang digunakan."""
    return get_metadata()


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Prediksi status stunting dari input terstruktur.

    - **jenis_kelamin**: 0 = laki-laki, 1 = perempuan
    - **umur_bulan**: Usia balita dalam bulan (0-60)
    - **tinggi_badan_cm**: Tinggi badan balita dalam cm
    """
    try:
        result = predict_structured(
            jenis_kelamin=request.jenis_kelamin,
            umur_bulan=request.umur_bulan,
            tinggi_badan_cm=request.tinggi_badan_cm,
        )

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/prompt", response_model=PromptPredictResponse)
async def predict_from_prompt(request: PromptRequest):
    """
    Prediksi dari prompt bahasa natural.

    Contoh prompt:
    - "Anak laki-laki usia 24 bulan, tinggi 80 cm"
    - "Perempuan, 12 bulan, 70cm"
    - "Balita perempuan umur 36 bulan tinggi badan 85.5 cm"
    """
    parsed = parse_prompt(request.prompt)

    if parsed is None:
        raise HTTPException(
            status_code=422,
            detail="Tidak dapat mengekstrak informasi dari prompt.",
        )

    if parsed.get("error"):
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Beberapa informasi tidak ditemukan dalam prompt.",
                "missing_fields": parsed["missing_fields"],
                "parsed_so_far": parsed["parsed"],
                "hint": (
                    "Pastikan prompt mengandung: jenis kelamin (laki-laki/perempuan), "
                    "umur (dalam bulan), dan tinggi badan (dalam cm). "
                    "Contoh: 'Anak laki-laki usia 24 bulan, tinggi 80 cm'"
                ),
            },
        )

    try:
        result = predict_structured(
            jenis_kelamin=parsed["jenis_kelamin"],
            umur_bulan=parsed["umur_bulan"],
            tinggi_badan_cm=parsed["tinggi_badan_cm"],
        )

        return {
            **result,
            "parsed_from_prompt": {
                "jenis_kelamin": parsed["jenis_kelamin"],
                "umur_bulan": parsed["umur_bulan"],
                "tinggi_badan_cm": parsed["tinggi_badan_cm"],
                "berat_badan_kg": parsed.get("berat_badan_kg"),
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


# -- Entry point --

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
