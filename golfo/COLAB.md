# Cómo entrenamos en Colab

Guía práctica de cómo trabajamos con Colab, con lo aprendido en R4 y R5. *Última actualización: 30-12-2026.*

## Cuenta y GPU

- Usamos **Colab Pro en la segunda cuenta de Google** (`authuser=1` en la URL). La primera cuenta no tiene las unidades.
- **GPU:** la **L4** (22,5 GB, ~2,73 unidades/h) es la que solemos conseguir y basta para R5. Una A100 también sirve y va más rápida. La **T4 no**, porque le falta memoria y bf16.
- **Coste de R5 en L4:** ~42.700 tok/s, ~15 GB de VRAM, **3,3 h y ~9 unidades** por entrenamiento completo. El examen oficial de los cinco cortes añade unos 10 minutos.
- **Saldo:** ~172 unidades el 29-12-2026, antes del examen de R5. Lo muestra el panel *Recursos*.
- **Para lo que no necesita GPU** (subir pesos a Hugging Face, empaquetar resultados) usa un entorno **solo CPU** (*Entorno de ejecución → Cambiar tipo*).

## Dónde queda cada cosa

| Ruta en Colab | Qué es | ¿Sobrevive a una desconexión? |
|---|---|---|
| `/content/pmg/golfo/` | Nuestro código (escrito con `%%writefile` o subido) | No |
| `/content/pmg/repo-oficial/` | Clon del repo oficial (tokenizador, examen y herramientas) | No |
| `/content/pmg/resultados` → `MyDrive/parametro-mini-golfo/resultados` | Enlace a **Drive**: cortes, `resume.pt`, logs y evaluaciones | **Sí** |

Todo lo valioso se escribe en Drive. Si Colab recicla la máquina, solo hay que reinstalar, volver a escribir el código y reanudar.

## Cuaderno

**R7:** [`colab_r7.ipynb`](colab_r7.ipynb), generado por [`hacer_cuaderno_r7.py`](hacer_cuaderno_r7.py) con las mismas secciones. Usa `r7_s101`, `MICRO = 16` (32–48 en A100/H100) y descarga los shards 0–3 (1,9 M filas). Detalles en [`r7/README.md`](r7/README.md).


El cuaderno de R5 es [`colab_r5.ipynb`](colab_r5.ipynb). Lo genera [`hacer_cuaderno_r5.py`](hacer_cuaderno_r5.py) (`python golfo/hacer_cuaderno_r5.py golfo`), que incrusta los `.py` locales byte a byte. Tras cambiar el código, vuelve a generarlo. Sus secciones:

| Sección | Qué hace | Cuándo |
|---|---|---|
| 1 | Comprueba la GPU y bf16 | Siempre |
| 2 | `pip install` (lm-eval 0.4.13, transformers<5, datasets<4.5), monta Drive, clona el repo oficial y enlaza `resultados` | Siempre, al conectar una máquina nueva |
| 3 | Tres `%%writefile`: `data.py`, `r5/modeling_r5.py`, `r5/train_r5.py` | Siempre, al conectar una máquina nueva |
| 4 | Prueba corta (`--frac 0.01`) que estima velocidad, VRAM, horas y unidades | Solo la primera vez en una GPU nueva |
| 5 | Lanza el entrenamiento en segundo plano (`nohup … &`). No arranca si ya hay `resume.pt` o un proceso vivo | Una vez por run |
| 5b | Reanuda desde el último corte (`--reanudar`). No arranca si el proceso sigue vivo | Tras una desconexión |
| 6 | Seguimiento: GPU, proceso, últimas líneas del log y cortes | Cuando quieras |
| 7 | Examen oficial de los cinco cortes con `trust_remote_code=True` | Al terminar |

### Cambiar el código sin cambiar de máquina

Para no perder una GPU que ya tienes, no abras un cuaderno nuevo. Sube el `.ipynb` desde el cuaderno abierto y escribe sus `%%writefile`:

```python
from google.colab import files
import json, os
up = files.upload()
nb = json.loads(up['colab_r5.ipynb'])
for c in nb['cells']:
    s = ''.join(c['source'])
    if c['cell_type'] == 'code' and s.startswith('%%writefile'):
        head, body = s.split('\n', 1)
        path = head.split()[1]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, 'w').write(body)
        print('escrito', path, len(body), 'bytes')
```

El tamaño que imprime está en **caracteres**, no en bytes. Para R5 son 7136, 10266 y 13636.

## Seguimiento

```python
NOMBRE = 'r5_s101'
!nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
!pgrep -af "nombre {NOMBRE}" | grep -v pgrep || echo "proceso no activo"
!grep -v -i warn /content/pmg/resultados/{NOMBRE}.log | tail -3 | cut -c1-200
!grep corte /content/pmg/resultados/{NOMBRE}/log.jsonl | cut -c1-230
```

Si no sabes en qué estado está todo, esta celda solo mira y no cambia nada. Comprueba Drive, el código, el repo y el proceso, y dice si el run está terminado (`resumen.json`):

```python
import os, subprocess, json
R = '/content/pmg/resultados'
print(subprocess.run("pgrep -af train_r5.py | grep -v pgrep", shell=True, capture_output=True, text=True).stdout.strip() or 'ningún entrenamiento vivo')
for f in ['/content/drive/MyDrive', '/content/pmg/golfo/r5/train_r5.py', '/content/pmg/repo-oficial', R]:
    print(('OK   ' if os.path.exists(f) else 'FALTA'), f)
d = f'{R}/r5_s101'
if os.path.exists(d):
    print(sorted(os.listdir(d)))
    L = [json.loads(l) for l in open(f'{d}/log.jsonl')]
    print('último paso:', L[-1].get('paso'), '· terminado:', os.path.exists(f'{d}/resumen.json'))
```

## Si se desconecta

1. **No relances nada a ciegas.** Reconecta y ejecuta la celda de seguimiento.
2. **Si el proceso sigue vivo**, solo se había caído el navegador y no hay que hacer nada.
3. **Si no hay proceso y falta `/content/pmg`**, la máquina es nueva. Ejecuta las secciones 1, 2 y 3 (o la celda de subir el `.ipynb`) y después la **5b**. Se pierde lo entrenado desde el último corte.
4. **Si el run ya estaba terminado** (`resumen.json` existe), no reanudes: pasa al examen.

Errores que ya nos han pasado:
- **Reanudar con el proceso vivo** lanza dos entrenamientos a la vez. El segundo murió por falta de memoria y no hizo daño, pero por eso 5 y 5b comprueban ahora `pgrep`.
- **Lanzar la prueba (sección 4) en una máquina recién recuperada** ocupa la GPU. Párala con el cuadrado de la celda y `!pkill -f prueba_r5_gpu`.

## Examen oficial

```python
!git -C /content/pmg/repo-oficial pull -q
!cd /content/pmg/repo-oficial && python evals/bpb_heldout/tools/evaluar_ejecucion.py ../resultados/r5_s101 --salida ../resultados/eval-r5_s101 --model-args-extra trust_remote_code=True 2>&1 | grep -v -i warn | tail -12
!cat /content/pmg/resultados/eval-r5_s101/tabla_bpb.md
```

- Los **avisos de «OOM» al principio son normales**: lm-eval está buscando el tamaño de lote.
- **«tokenizer.json no coincide con el tokenizador oficial»** (nos pasó en R4) ocurre porque un transformers ≥ 5 reescribe el tokenizador. `train_r5.py` ya copia el oficial byte a byte en cada corte. En runs antiguos, copia `repo-oficial/tokenizer/spanislm-16k-baseline/tokenizer.json` encima del de cada `ck_*`.
- Nuestra validación interna sale **~0,005–0,011 por debajo** del examen. En R5 la diferencia fue 1,0296 frente a 1,0407, sobre todo en euskera.

## Al terminar

1. Empaqueta lo necesario para el envío. La celda A de [`envio-r5/celdas_colab_envio.py`](envio/celdas_colab_envio.py) genera `r5_envio.zip` con `resumen.json`, `receta.json`, `log.jsonl`, los `config.json` y las evaluaciones.
2. **Desconecta y elimina el entorno** (*Entorno de ejecución → Desconectar y eliminar*). Cerrar la pestaña no basta para dejar de gastar unidades.
3. La subida a Hugging Face se hace con un entorno **solo CPU**. Ver [ENVIOS.md](../research/ENVIOS.md).

## Seguridad

- **No compartimos tokens** (Google, Hugging Face o GitHub) con nadie, Claude incluido. El inicio de sesión en Hugging Face lo hace el dueño de la cuenta en el recuadro de `notebook_login()`.
- Las subidas públicas (pesos, fork, PR) se hacen solo después de revisar el texto.
