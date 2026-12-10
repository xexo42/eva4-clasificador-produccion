import json
import time
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from app import app

DIR_BASE = Path(__file__).resolve().parent
cliente = TestClient(app)

# Umbrales justificados con las mediciones de línea base
ACC_MIN = 0.9467        # 96.67% base - 2.00 pp de tolerancia
LAT_P95_MAX_MS = 20.0   # Criterio de velocidad (<= 20 ms en 1 hilo)
TAM_MAX_KB = 210.12     # 50% de TFLite float32 (420.24 KB)

CASOS_FIJOS = json.loads((DIR_BASE / "casos_test_fijos.json").read_text(encoding="utf-8"))

def pedir(texto: str):
    return cliente.post("/clasificar", json={"texto": texto})

def test_salud():
    resp = cliente.get("/salud")
    assert resp.status_code == 200
    assert resp.json()["estado"] == "ok"

def test_formato_respuesta():
    resp = pedir("excelente producto, llegó al tiro")
    assert resp.status_code == 200
    data = resp.json()
    assert data["clase"] in ("bueno", "malo", "neutro")
    assert set(data["probabilidades"].keys()) == {"bueno", "malo", "neutro"}
    assert abs(sum(data["probabilidades"].values()) - 1.0) < 1e-2

def test_entradas_invalidas_rechazadas():
    assert pedir("").status_code == 422
    assert pedir("   ").status_code == 422
    assert cliente.post("/clasificar", json={}).status_code == 422

def test_accuracy_subconjunto_xtest():
    aciertos = [
        pedir(item["texto"]).json()["clase"] == item["clase"]
        for item in CASOS_FIJOS
    ]
    accuracy = float(np.mean(aciertos))
    assert accuracy >= ACC_MIN, f"Regresión de calidad: {accuracy:.2%} < {ACC_MIN:.2%}"

def test_latencia_p95():
    for _ in range(15):
        pedir("producto regular")
    tiempos = []
    for _ in range(150):
        t0 = time.perf_counter()
        pedir("el computador cumple para tareas básicas")
        tiempos.append((time.perf_counter() - t0) * 1000.0)
    p95 = float(np.percentile(tiempos, 95))
    assert p95 <= LAT_P95_MAX_MS, f"Latencia p95 excedida: {p95:.3f} ms > {LAT_P95_MAX_MS} ms"

def test_tamano_modelo():
    tam_kb = (DIR_BASE / "modelo_dr.tflite").stat().st_size / 1024.0
    assert tam_kb <= TAM_MAX_KB, f"Tamaño excedido: {tam_kb:.2f} KB > {TAM_MAX_KB:.2f} KB"