"""FastAPI-сервис: загружает готовый Pipeline из model.pkl и отдаёт предсказания цены."""
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.environ.get("MODEL_DIR", "/models")) / "model.pkl"

FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights", "neighbourhood_cleansed", "property_type", "room_type",
]


class Listing(BaseModel):
    latitude: float = Field(..., examples=[51.5141])
    longitude: float = Field(..., examples=[-0.1768])
    accommodates: int = Field(..., ge=1, examples=[4])
    bathrooms: Optional[float] = Field(None, examples=[1.0])
    bedrooms: Optional[float] = Field(None, examples=[2.0])
    beds: Optional[float] = Field(None, examples=[2.0])
    minimum_nights: Optional[float] = Field(None, examples=[2.0])
    neighbourhood_cleansed: str = Field(..., examples=["Westminster"])
    property_type: str = Field(..., examples=["Entire rental unit"])
    room_type: str = Field(..., examples=["Entire home/apt"])


class PredictRequest(BaseModel):
    listings: List[Listing] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    predictions: List[float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # модель только загружается из volume, обучения нет
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(title="London listing price API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    rows = [item.model_dump() for item in request.listings]
    frame = pd.DataFrame(rows, columns=FEATURES)
    try:
        preds = app.state.model.predict(frame)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {exc}")
    return PredictResponse(predictions=[round(float(p), 2) for p in preds])
