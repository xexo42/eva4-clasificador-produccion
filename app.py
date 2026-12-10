import json
import re
from pathlib import Path
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

DIR_BASE = Path(__file__).resolve().parent
CLASES = ["bueno", "malo", "neutro"]
LARGO = 20

# Cargar vocabulario exportado sin depender de TextVectorization
vocab = json.loads((DIR_BASE / "vocabulario.json").read_text(encoding="utf-8"))
indice = {palabra: i for i, palabra in enumerate(vocab)}
PUNT = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")

def vectorizar(texto: str) -> np.ndarray:
    palabras = PUNT.sub("", texto.lower()).split()
    ids = [indice.get(p, 1) for p in palabras][:LARGO]
    return np.array([ids + [0] * (LARGO - len(ids))], dtype=np.int32)

# Cargar modelo TFLite cuantificado (Dynamic Range) en 1 hilo de CPU
modelo_bytes = (DIR_BASE / "modelo_dr.tflite").read_bytes()
interprete = Interpreter(model_content=modelo_bytes, num_threads=1)
interprete.allocate_tensors()
i_in = interprete.get_input_details()[0]["index"]
i_out = interprete.get_output_details()[0]["index"]

app = FastAPI(
    title="API Clasificador de Comentarios - Tienda Online",
    version="1.0.0"
)

class Comentario(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    texto: str = Field(min_length=1, max_length=1000, description="Comentario del cliente")

@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": "modelo_dr.tflite"}

@app.post("/clasificar")
def clasificar(c: Comentario):
    entrada = vectorizar(c.texto)
    interprete.set_tensor(i_in, entrada)
    interprete.invoke()
    probs = interprete.get_tensor(i_out)[0]
    idx = int(np.argmax(probs))
    return {
        "clase": CLASES[idx],
        "probabilidades": {k: round(float(v), 4) for k, v in zip(CLASES, probs)}
    }