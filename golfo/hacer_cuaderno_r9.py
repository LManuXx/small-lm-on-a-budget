"""Genera golfo/colab_r9.ipynb incrustando el código de golfo/ con %%writefile (copia exacta).

  python golfo/hacer_cuaderno_r9.py golfo
"""
import json
import sys
from pathlib import Path

GOLFO = Path(sys.argv[1])
OUT = GOLFO / "colab_r9.ipynb"
NOMBRE = "r9_s101"
FILAS = 750_000  # filas leídas (1,5 épocas de las 500.000 primeras)
ARGS = ("--filas 750000 --d 448 --capas 16 --attn 384 --expertos 32 --puertas --ssmax --canon-utf8 "
        "--ngram-aprendido --ngram-extra 3 --lex-tablas 8 --lex-dropout 0.1 --mosaico --ademamix 5 --ademamix-denso")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md(f"""
# Parámetro minigolfo: R9

**R9** = R8 (la receta del envío `r8_s101`) con tres cambios:
- **tronco más ancho**: 16 capas × 448, atención Q=384 / KV=128 (GQA 6/2), 32 expertos top-2 de 1.088 más el
  compartido de 448: **53 M activos / 633 M totales**, 2,954 × 10¹⁷ FLOPs contados;
- **Memory Mosaics** (`--mosaico`): en cada capa, la última cabeza KV usa la clave del token anterior
  (inducción en una capa; −8,6 mBPB en la ablación al 3 %);
- **AdEMAMix solo en embeddings y matrices densas** (`--ademamix 5 --ademamix-denso`); tablas hash, escalares
  y enrutador siguen con AdamW.

Datos: igual que R8, **las 500.000 primeras filas, en orden, 1,5 veces** (750.000 leídas, 249.952 repetidas).

Argumentos: `{ARGS}`

Orden: 1 GPU · 2 Preparar · 3 Código · 4 Prueba corta · 5 Entrenamiento (5b reanudar) · 6 Seguimiento · 7 Evaluación.

Resultados en Drive: `MyDrive/parametro-mini-golfo/resultados/{NOMBRE}/`.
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
os.makedirs('/content/pmg/golfo/r8', exist_ok=True)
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

for name in ("data.py", "r8/modeling_r8.py", "r8/train_r8.py"):
    src = (GOLFO / name).read_text()
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": f"%%writefile /content/pmg/golfo/{name}\n{src}".splitlines(keepends=True)})

cells += [
    md("## 4. Prueba corta\n~100 pasos (1,3 % del plan, unos 5–8 minutos con la compilación y la descarga del shard 0). Mide "
       "velocidad y memoria y estima horas y unidades. Si da *out of memory*, baja `MICRO` a 8. Con A100 puedes probar 32 o 48 (tiene que dividir 96)."),
    code(f"""
MICRO = 16
!cd /content/pmg && python golfo/r8/train_r8.py --nombre prueba_r9_gpu {ARGS} --frac 0.013 --micro {{MICRO}} --val-filas 500 2>&1 | grep -v -i warn | tail -4
import json, statistics
run = '/content/pmg/resultados/prueba_r9_gpu'
r = json.load(open(f'{{run}}/resumen.json'))
tps = statistics.median(l['tokens_por_s'] for l in map(json.loads, open(f'{{run}}/log.jsonl')) if l['paso'] >= 25 and 'corte' not in l)
h = {FILAS} * 1000 / tps / 3600 * 1.04  # +4 % de evaluaciones y guardado
print(f"velocidad ~{{tps:,}} tok/s · VRAM máx {{r['vram_max_gb']}} GB · ~{{h:.1f}} h · ~{{h * 13.1:.0f}} unidades en A100 (~13,1 u/h) o ~{{h * 2.73:.0f}} en L4")
"""),
    md("## 5. Entrenamiento completo\nEn segundo plano: la celda termina enseguida y el proceso sigue mientras el entorno esté vivo. "
       "Deja la pestaña abierta.\n\nGuarda `ck_010` … `ck_100` (con la "
       "media móvil de los pesos) y `resume.pt` en Drive en cada corte.\n\n**Si Colab dice que se ha desconectado, ejecuta "
       "primero la 6**: si el proceso sigue vivo, no hay que hacer nada. Si no lo está, ejecuta 1, 2 y 3 y después la **5b**."),
    code(f"""
import subprocess, os
NOMBRE = '{NOMBRE}'
MICRO = 16
assert not os.path.exists(f'/content/pmg/resultados/{{NOMBRE}}/resume.pt'), 'Ya hay un entrenamiento con ese nombre: usa la 5b'
assert subprocess.run(['pgrep', '-f', f'nombre {{NOMBRE}}'], capture_output=True).returncode != 0, 'Ya está entrenando'
cmd = (f'cd /content/pmg && nohup python golfo/r8/train_r8.py --nombre {{NOMBRE}} {ARGS} --micro {{MICRO}} '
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
cmd = (f'cd /content/pmg && nohup python golfo/r8/train_r8.py --nombre {{NOMBRE}} {ARGS} --micro {{MICRO}} --reanudar '
       f'>> /content/pmg/resultados/{{NOMBRE}}.log 2>&1 &')
subprocess.run(cmd, shell=True, check=True)
print('reanudado:', cmd)
"""),
    md("## 6. Seguimiento\nRepite esta celda cuando quieras. 7.812 pasos; los cortes (10, 25, 50, 75 y 100 %) traen el BPB de "
       "validación interna (`bpb_ponderado`). `carga_max` cerca de 1–2 = expertos equilibrados.\n\n"
       "**Control frente a R8** (misma validación interna y mismos tokens en cada corte):\n\n"
       "| Corte | R8 | R9 bien | Abortar |\n|---|---|---|---|\n"
       "| ck_010 | 1,2419 | — | — |\n| ck_025 | 1,0951 | ≤ 1,085 | > 1,0951 |\n| ck_050 | 1,0373 | ≤ 1,025 | > 1,0373 |\n\n"
       "Si `perdida` sale `nan` o se dispara, para y avisa."),
    code(f"""
NOMBRE = '{NOMBRE}'
!nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
!pgrep -af "nombre {{NOMBRE}}" | grep -v pgrep || echo "proceso no activo"
!grep -v -i warn /content/pmg/resultados/{{NOMBRE}}.log | tail -3 | cut -c1-220
!grep corte /content/pmg/resultados/{{NOMBRE}}/log.jsonl | cut -c1-260
"""),
    md(f"## 7. Evaluación oficial (al terminar)\nExamen BPB v1.2 con lm-eval sobre los cinco cortes, con el script oficial y "
       f"`trust_remote_code=True` (cada corte lleva `modeling_r8.py`). Deja `tabla_bpb.md` en `resultados/eval-{NOMBRE}/`."),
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
