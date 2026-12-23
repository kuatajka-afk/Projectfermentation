"""Мини-сервер для предсказания. Запуск локально: uvicorn app:app --reload
Проверка в браузере: http://127.0.0.1:8000/docs"""
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Ethanol titer predictor (S. cerevisiae)")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

model = joblib.load("model.joblib")
cols = joblib.load("columns.joblib")


class Inputs(BaseModel):
    strain: Literal["S288C", "CEN.PK113-7D", "EC1118", "Ethanol Red"]
    temperature_c: float = Field(ge=20, le=42)
    ph_initial: float = Field(ge=3, le=7)
    glucose_initial_g_l: float = Field(ge=20, le=250)
    fermentation_time_h: float = Field(ge=12, le=96)
    inoculum_gdw_l: float = Field(ge=0.05, le=2)
    agitation_rpm: float = Field(ge=0, le=250)
    yan_mg_l: float = Field(ge=50, le=600)


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(x: Inputs):
    row = pd.DataFrame([x.model_dump()])
    row = pd.get_dummies(row, columns=["strain"])
    row = row.reindex(columns=cols, fill_value=0).astype(float)
    p = float(model.predict(row)[0])
    p = max(0.0, min(p, 0.511 * x.glucose_initial_g_l))  # физический предел
    return {"ethanol_titer_g_l": round(p, 2)}
