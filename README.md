# Stunting Prediction API

API backend Web2 untuk prediksi status stunting balita menggunakan model **Random Forest** (Accuracy: 99.72%, F1: 99.72%) yang diekspor dari proyek skripsi.

## Struktur Proyek

```text
stunting-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI server
│   └── predictor.py     # Model loading & prediction logic
├── models/
│   ├── best_model_random_forest.joblib   # Model ML
│   └── model_metadata.json               # Metadata model
├── export_model.py        # Script export model dari proyek skripsi
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Setup Environment

```bash
cd stunting-api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Export Model

Pastikan proyek skripsi (`../stunting/`) sudah pernah dijalankan dan memiliki `models/random_forest.joblib`.

```bash
python export_model.py
```

### 3. Jalankan API Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

API tersedia di: http://localhost:8000

Dokumentasi Swagger: http://localhost:8000/docs

## Test API

**Health check:**

```bash
curl http://localhost:8000/health
```

**Prediksi terstruktur:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"jenis_kelamin": 0, "umur_bulan": 24, "tinggi_badan_cm": 80}'
```

**Prediksi dari prompt:**

```bash
curl -X POST http://localhost:8000/predict/prompt \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Anak laki-laki usia 24 bulan, tinggi 80 cm"}'
```

## API Endpoints

| Method | Path | Deskripsi |
|--------|------|-----------|
| `GET` | `/health` | Status API & model |
| `GET` | `/info` | Detail metadata model |
| `POST` | `/predict` | Prediksi dari input terstruktur |
| `POST` | `/predict/prompt` | Prediksi dari prompt bahasa natural |
| `GET` | `/docs` | Swagger UI documentation |

## Input `/predict`

```json
{
  "jenis_kelamin": 0,
  "umur_bulan": 24,
  "tinggi_badan_cm": 80
}
```

Keterangan:

- `jenis_kelamin`: `0` = laki-laki, `1` = perempuan.
- `umur_bulan`: usia balita dalam bulan, rentang `0-60`.
- `tinggi_badan_cm`: tinggi badan balita dalam cm.

## Input `/predict/prompt`

```json
{
  "prompt": "Anak perempuan usia 24 bulan, berat 10kg, tinggi 80cm"
}
```

## Response

```json
{
  "prediction": 0,
  "status": "Tidak Stunting",
  "confidence": 0.99,
  "probabilities": {
    "tidak_stunting": 0.99,
    "stunting": 0.01
  },
  "input": {
    "jenis_kelamin": "laki-laki",
    "umur_bulan": 24,
    "tinggi_badan_cm": 80
  }
}
```

## Tech Stack

- **ML Model**: Random Forest (scikit-learn)
- **API Framework**: FastAPI + Uvicorn
- **Runtime**: Python
