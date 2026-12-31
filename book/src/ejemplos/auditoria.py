"""Ejecutar desde la raíz del repositorio con Python 3."""
import json
from pathlib import Path


def leer(modelo):
    ruta = Path("results") / modelo / "evolucion_bpb.json"
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    pesos = datos["pesos"]
    assert pesos == {"es": .4, "ca": .2, "gl": .2, "eu": .2}
    assert datos["completo"]
    notas = {}
    for fila in datos["cortes"]:
        valor = sum(p * float(fila[idioma]) for idioma, p in pesos.items())
        assert abs(valor - float(fila["ponderado"])) < 1e-10
        assert fila["corte"] not in notas
        notas[fila["corte"]] = valor
    return datos["examen_version"], notas


v8, r8 = leer("r8")
v9, r9 = leer("r9")
assert v8 == v9
assert r8.keys() == r9.keys() == {"ck_010", "ck_025", "ck_050", "ck_075", "ck_100"}
for corte in sorted(r8):
    delta = (r9[corte] - r8[corte])*1000
    print(corte, f"{r8[corte]:.4f}", f"{r9[corte]:.4f}", f"{delta:+.2f}")
