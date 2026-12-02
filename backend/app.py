from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field


# Localizar el modelo respecto a este archivo
BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = (
    BASE_DIR
    / "respaldo_proyecto_academico"
    / "modelos_academicos.joblib"
)

paquete = joblib.load(RUTA_MODELO)

modelos = paquete["modelos"]
variables = paquete["variables"]
umbral_nota = paquete["umbral_nota"]


app = FastAPI(
    title="Predicción del rendimiento académico",
    version="1.0.0"
)

# Permitir consultas desde la web durante el desarrollo local
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "https://prediccion-rendimiento-frontend.vercel.app"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


class ConsultaEstudiante(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asignatura: Literal["Matemáticas", "Portugués"]
    G1: int = Field(ge=0, le=20)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=3)
    schoolsup: Literal["yes", "no"]
    famsup: Literal["yes", "no"]
    higher: Literal["yes", "no"]
    internet: Literal["yes", "no"]


@app.get("/")
def comprobar_servicio():
    return {
        "estado": "ok",
        "asignaturas": list(modelos.keys())
    }


@app.post("/api/predecir")
def predecir(consulta: ConsultaEstudiante):
    datos = consulta.model_dump(exclude={"asignatura"})
    entrada = pd.DataFrame([datos])[variables]

    modelos_asignatura = modelos[consulta.asignatura]

    nota = float(
        modelos_asignatura["nota"].predict(entrada)[0]
    )

    riesgo = int(
        modelos_asignatura["riesgo"].predict(entrada)[0]
    )

    return {
        "asignatura": consulta.asignatura,
        "nota_estimada": round(nota, 2),
        "alerta_bajo_rendimiento": bool(riesgo),
        "umbral_nota": umbral_nota,
        "nota_fuera_de_escala": not (0 <= nota <= 20)
    }