"""Genera golfo/colab_r7.ipynb incrustando el código de golfo/ con %%writefile (copia exacta).

  python golfo/hacer_cuaderno_r7.py golfo
"""
import json
import sys
from pathlib import Path

GOLFO = Path(sys.argv[1])
OUT = GOLFO / "colab_r7.ipynb"
NOMBRE = "r7_s101"
FILAS = 1_900_000  # debe coincidir con el valor por defecto de --filas en train_r7.py


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md(f"""
# Parámetro minigolfo: R7

**R7** = mezcla de expertos estrecha (14 capas × 320, atención Q=256 / KV=128 con GQA 4/2, 32 expertos top-2 de 416
más uno compartido de 448: **20,7 M activos / 217 M totales**) con:
- las piezas ganadoras de R6: rama n-grama causal (1), convolución causal + value residual + U-Net + lag2 (6) y
  xIELU + z-loss + calibración de logits (7);
- memoria léxica de 6 tablas hash de tamaño primo (bigramas crudos/canónicos, trigramas, 4-gramas, salto), signo ±1,
  inyectada en la entrada y en cada capa (PLE 32);
- copia causal, máscara por documento, XSA, puerta por cabeza, value embeddings y backout;
- Muon (Newton-Schulz 5 en el tronco y 3 en los expertos), lote 96, bajada 1-sqrt en el 40 % final hasta 0,01,
  media móvil de los pesos y balanceo del MoE (sesgo sin pérdida + Switch 0,005).

Datos: **las 1.900.000 primeras filas, una vez y en orden** (shards 0–3), contexto 1.000. El límite es el cómputo
(README oficial; issue #17). FLOPs: 2,36 × 10¹⁷ por 6·N_activos·D y **2,93 × 10¹⁷ contando operaciones**.

Orden:
1. Comprobar la GPU (y `grouped_mm`)
2. Preparar: Drive, repo oficial, librerías
3. Escribir el código (copia exacta del local)
4. Prueba corta para medir velocidad, memoria y coste
5. Entrenamiento completo en segundo plano (y 5b para reanudar)
6. Seguimiento
7. Evaluación oficial de los cinco cortes

Resultados en Drive: `MyDrive/parametro-mini-golfo/resultados/{NOMBRE}/` (unos 8 GB entre cortes y `resume.pt`).
"""),
    md("## 1. GPU"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!free -g | head -2
import torch, sys, torch.nn.functional as F
print(torch.__version__, torch.version.cuda, sys.version.split()[0])
assert torch.cuda.is_available(), 'No hay GPU: Entorno de ejecución → Cambiar tipo → GPU L4 o A100'
print('bf16:', torch.cuda.is_bf16_supported(), '· capacidad', torch.cuda.get_device_capability())
gm = getattr(F, 'grouped_mm', None) or getattr(torch, '_grouped_mm', None)
print('grouped_mm:', 'sí' if gm is not None else 'NO (el MoE irá por un bucle por experto, mucho más lento)')
assert torch.cuda.get_device_capability() >= (8, 0), 'grouped_mm necesita una GPU sm80+ (L4 o A100)'
"""),
    md("## 2. Preparar\nMonta Drive (la **misma cuenta** que tiene las unidades), clona el repo oficial y fija las versiones "
       "de `transformers` y `lm_eval` que pide la organización."),
    code("""
!pip -q install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5'
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess
os.makedirs('/content/drive/MyDrive/parametro-mini-golfo/resultados', exist_ok=True)
os.makedirs('/content/pmg/golfo/r7', exist_ok=True)
if not os.path.exists('/content/pmg/repo-oficial'):
    subprocess.run('git clone -q https://github.com/cervanteslabs/parametro-golfo.git /content/pmg/repo-oficial',
                   shell=True, check=True)
if not os.path.exists('/content/pmg/resultados'):
    os.symlink('/content/drive/MyDrive/parametro-mini-golfo/resultados', '/content/pmg/resultados')
import transformers
print('transformers', transformers.__version__)
print(sorted(os.listdir('/content/pmg')))
"""),
    md("## 3. Código\nCopia exacta de los ficheros locales. Ejecuta las tres celdas."),
]

for name in ("data.py", "r7/modeling_r7.py", "r7/train_r7.py"):
    src = (GOLFO / name).read_text()
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": f"%%writefile /content/pmg/golfo/{name}\n{src}".splitlines(keepends=True)})

cells += [
    md("## 4. Prueba corta\n~100 pasos (0,5 % del plan, unos 5–8 minutos con la compilación y la descarga del shard 0). Mide "
       "velocidad y memoria y estima horas y unidades. Si da *out of memory*, baja `MICRO` a 8."),
    code(f"""
MICRO = 16
!cd /content/pmg && python golfo/r7/train_r7.py --nombre prueba_r7_gpu --frac 0.005 --micro {{MICRO}} --val-filas 500 2>&1 | grep -v -i warn | tail -4
import json, statistics
run = '/content/pmg/resultados/prueba_r7_gpu'
r = json.load(open(f'{{run}}/resumen.json'))
tps = statistics.median(l['tokens_por_s'] for l in map(json.loads, open(f'{{run}}/log.jsonl')) if l['paso'] >= 25 and 'corte' not in l)
h = {FILAS} * 1000 / tps / 3600 * 1.04  # +4 % de evaluaciones y guardado
print(f"velocidad ~{{tps:,}} tok/s · VRAM máx {{r['vram_max_gb']}} GB · ~{{h:.1f}} h · ~{{h * 2.73:.0f}} unidades a 2,73 u/h (L4)")
"""),
    md("## 5. Entrenamiento completo\nEn segundo plano: la celda termina enseguida y el proceso sigue mientras el entorno esté vivo. "
       "Deja la pestaña abierta.\n\nLa primera vez descarga los shards 1–3 (unos minutos). Guarda `ck_010` … `ck_100` (con la "
       "media móvil de los pesos) y `resume.pt` en Drive en cada corte.\n\n**Si Colab dice que se ha desconectado, ejecuta "
       "primero la 6**: si el proceso sigue vivo, no hay que hacer nada. Si no lo está, ejecuta 1, 2 y 3 y después la **5b**."),
    code(f"""
import subprocess, os
NOMBRE = '{NOMBRE}'
MICRO = 16
assert not os.path.exists(f'/content/pmg/resultados/{{NOMBRE}}/resume.pt'), 'Ya hay un entrenamiento con ese nombre: usa la 5b'
assert subprocess.run(['pgrep', '-f', f'nombre {{NOMBRE}}'], capture_output=True).returncode != 0, 'Ya está entrenando'
cmd = (f'cd /content/pmg && nohup python golfo/r7/train_r7.py --nombre {{NOMBRE}} --micro {{MICRO}} '
       f'> /content/pmg/resultados/{{NOMBRE}}.log 2>&1 &')
subprocess.run(cmd, shell=True, check=True)
print('lanzado:', cmd)
"""),
    md("### 5b. Reanudar (solo si el proceso ya no está vivo)\nSigue desde el último corte guardado. `MICRO` puede cambiar; el resto "
       "de argumentos tiene que ser el mismo (se comprueba)."),
    code(f"""
import subprocess
NOMBRE = '{NOMBRE}'
MICRO = 16
assert subprocess.run(['pgrep', '-f', f'nombre {{NOMBRE}}'], capture_output=True).returncode != 0, \\
    'El entrenamiento sigue vivo: no hace falta reanudar'
cmd = (f'cd /content/pmg && nohup python golfo/r7/train_r7.py --nombre {{NOMBRE}} --micro {{MICRO}} --reanudar '
       f'>> /content/pmg/resultados/{{NOMBRE}}.log 2>&1 &')
subprocess.run(cmd, shell=True, check=True)
print('reanudado:', cmd)
"""),
    md("## 6. Seguimiento\nRepite esta celda cuando quieras. Los cortes caen en los pasos 1.979, 4.947, 9.895, 14.843 y 19.791 "
       "y traen el BPB de validación interna. `carga_max` cerca de 1–2 = expertos equilibrados."),
    code(f"""
NOMBRE = '{NOMBRE}'
!nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
!pgrep -af "nombre {{NOMBRE}}" | grep -v pgrep || echo "proceso no activo"
!grep -v -i warn /content/pmg/resultados/{{NOMBRE}}.log | tail -3 | cut -c1-220
!grep corte /content/pmg/resultados/{{NOMBRE}}/log.jsonl | cut -c1-260
"""),
    md(f"## 7. Evaluación oficial (al terminar)\nExamen BPB v1.2 con lm-eval sobre los cinco cortes, con el script oficial y "
       f"`trust_remote_code=True` (cada corte lleva `modeling_r7.py`). Deja `tabla_bpb.md` en `resultados/eval-{NOMBRE}/`."),
    code(f"""
!git -C /content/pmg/repo-oficial pull -q
!cd /content/pmg/repo-oficial && python evals/bpb_heldout/tools/evaluar_ejecucion.py ../resultados/{NOMBRE} --salida ../resultados/eval-{NOMBRE} --model-args-extra trust_remote_code=True 2>&1 | grep -v -i warn | tail -12
!cat /content/pmg/resultados/eval-{NOMBRE}/tabla_bpb.md
"""),
]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print(OUT, len(cells), "celdas")
