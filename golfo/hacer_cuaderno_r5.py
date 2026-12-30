"""Genera golfo/colab_r5.ipynb incrustando el código de golfo/ con %%writefile (copia exacta)."""
import json
import sys
from pathlib import Path

GOLFO = Path(sys.argv[1])
OUT = GOLFO / "colab_r5.ipynb"
NOMBRE = "r5_s101"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md(f"""
# Parámetro minigolfo: R5

**R5** = Transformer de 98 M (12 capas, ancho 768, MLP ReLU² 2.176) con:
- copia causal (puntero) sobre los tokens ya leídos del documento;
- memoria de pares hash, smear del token anterior, XSA y puerta por cabeza;
- máscara por documento en la atención (como en el examen);
- Muon (lr 0,010), lote de 25 filas, bajada lineal en el 45 % final y media móvil de pesos (EMA) en los cortes.

Dentro de las reglas: **las 500.000 primeras filas, una vez y en orden**, contexto 1.000, 20.000 pasos.
FLOPs: 2,94 × 10¹⁷ por 6·N·D y 2,97 × 10¹⁷ contando operaciones (presupuesto 3 × 10¹⁷).

Orden:
1. Comprobar la GPU
2. Preparar: Drive, repo oficial (tokenizador y examen), librerías
3. Escribir el código (copia exacta del local)
4. Prueba corta para medir velocidad y memoria
5. Entrenamiento completo en segundo plano (y 5b para reanudar)
6. Seguimiento (se puede repetir)
7. Evaluación oficial de los cinco cortes

Resultados en Drive: `MyDrive/parametro-mini-golfo/resultados/{NOMBRE}/`.
"""),
    md("## 1. GPU"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch, sys
print(torch.__version__, torch.version.cuda, sys.version.split()[0])
assert torch.cuda.is_available(), 'No hay GPU: Entorno de ejecución → Cambiar tipo → GPU L4 o A100'
print('bf16:', torch.cuda.is_bf16_supported())
"""),
    md("## 2. Preparar\nMonta Drive (elige la **misma cuenta** que tiene las unidades), clona el repo oficial y "
       "fija las versiones de `transformers` y `lm_eval` que pide la organización."),
    code("""
!pip -q install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5'
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess
os.makedirs('/content/drive/MyDrive/parametro-mini-golfo/resultados', exist_ok=True)
os.makedirs('/content/pmg/golfo/r5', exist_ok=True)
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

for name in ("data.py", "r5/modeling_r5.py", "r5/train_r5.py"):
    src = (GOLFO / name).read_text()
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": f"%%writefile /content/pmg/golfo/{name}\n{src}".splitlines(keepends=True)})

cells += [
    md("## 4. Prueba corta\n200 pasos (1 % del plan, unos 5 minutos con la compilación). Mide velocidad y memoria y estima "
       "el coste. Si da *out of memory*, pon `MICRO = 5`."),
    code("""
MICRO = 25
!cd /content/pmg && python golfo/r5/train_r5.py --nombre prueba_r5_gpu --frac 0.01 --micro {MICRO} --val-filas 500 2>&1 | grep -v -i warn | tail -4
import json, statistics
run = '/content/pmg/resultados/prueba_r5_gpu'
r = json.load(open(f'{run}/resumen.json'))
tps = statistics.median(l['tokens_por_s'] for l in map(json.loads, open(f'{run}/log.jsonl')) if l['paso'] >= 50 and 'corte' not in l)
h = 500e6 / tps / 3600 * 1.04  # +4 % de evaluaciones y guardado
print(f"velocidad ~{tps:,} tok/s · VRAM máx {r['vram_max_gb']} GB · ~{h:.1f} h · ~{h * 2.73:.0f} unidades a 2,73 u/h (L4)")
"""),
    md("## 5. Entrenamiento completo\nEn segundo plano: la celda termina enseguida y el proceso sigue mientras el entorno esté vivo. "
       "Deja la pestaña abierta.\n\nGuarda `ck_010` … `ck_100` (con la media móvil de los pesos, listos para el leaderboard) y "
       "`resume.pt` en Drive en cada corte.\n\n**Si Colab dice que se ha desconectado, ejecuta primero la 6**: si el proceso "
       "sigue vivo, no hay que hacer nada. Si no lo está, ejecuta 1, 2 y 3 y después la **5b**."),
    code(f"""
import subprocess, os
NOMBRE = '{NOMBRE}'
MICRO = 25
assert not os.path.exists(f'/content/pmg/resultados/{{NOMBRE}}/resume.pt'), 'Ya hay un entrenamiento con ese nombre: usa la 5b'
assert subprocess.run(['pgrep', '-f', f'nombre {{NOMBRE}}'], capture_output=True).returncode != 0, 'Ya está entrenando'
cmd = (f'cd /content/pmg && nohup python golfo/r5/train_r5.py --nombre {{NOMBRE}} --micro {{MICRO}} '
       f'> /content/pmg/resultados/{{NOMBRE}}.log 2>&1 &')
subprocess.run(cmd, shell=True, check=True)
print('lanzado:', cmd)
"""),
    md("### 5b. Reanudar (solo si el proceso ya no está vivo)\nSigue desde el último corte guardado."),
    code(f"""
import subprocess
NOMBRE = '{NOMBRE}'
MICRO = 25
assert subprocess.run(['pgrep', '-f', f'nombre {{NOMBRE}}'], capture_output=True).returncode != 0, \\
    'El entrenamiento sigue vivo: no hace falta reanudar'
cmd = (f'cd /content/pmg && nohup python golfo/r5/train_r5.py --nombre {{NOMBRE}} --micro {{MICRO}} --reanudar '
       f'>> /content/pmg/resultados/{{NOMBRE}}.log 2>&1 &')
subprocess.run(cmd, shell=True, check=True)
print('reanudado:', cmd)
"""),
    md("## 6. Seguimiento\nRepite esta celda cuando quieras. Los cortes caen en los pasos 2.000, 5.000, 10.000, 15.000 y 20.000 "
       "y traen el BPB de validación interna."),
    code(f"""
NOMBRE = '{NOMBRE}'
!nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
!pgrep -af "nombre {{NOMBRE}}" | grep -v pgrep || echo "proceso no activo"
!grep -v -i warn /content/pmg/resultados/{{NOMBRE}}.log | tail -3 | cut -c1-200
!grep corte /content/pmg/resultados/{{NOMBRE}}/log.jsonl | cut -c1-230
"""),
    md(f"## 7. Evaluación oficial (al terminar)\nExamen BPB v1.2 con lm-eval sobre los cinco cortes, con el script oficial. "
       f"R5 trae su propio código (`modeling_r5.py` en cada carpeta), así que se evalúa con `trust_remote_code=True`. "
       f"Deja `tabla_bpb.md` en `resultados/eval-{NOMBRE}/`."),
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
