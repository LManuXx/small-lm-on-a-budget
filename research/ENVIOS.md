# Cómo publicamos en el leaderboard

Proceso que seguimos para R5 (`r5-copia-docmask`), según `repo-oficial/AGENTS.md`, `CONTRIBUTING.md`, `leaderboard/README.md` y la plantilla de envío. *Última actualización: 30-12-2026.*

## Nuestros envíos

| Envío | BPB oficial | Puesto al enviar | PR de envío | PR de código | Pesos |
|---|---:|---:|---|---|---|
| `r5-copia-docmask` | **1,0407** | 4.º | [#92](https://github.com/cervanteslabs/parametro-golfo/pull/92) | [#91](https://github.com/cervanteslabs/parametro-golfo/pull/91) (commit `b6ce7c0` en [LManuXx/parametro-golfo](https://github.com/LManuXx/parametro-golfo)) | [lmanuxx/r5-minigolfo-s101](https://huggingface.co/lmanuxx/r5-minigolfo-s101) @ `d92ce9e` |

R4 (1,0374) **no se envió**: usó ~973.000 filas y las reglas permiten 500.000. Queda como referencia interna.

## Reglas que hay que cumplir

- **Cómputo ≤ 3 × 10¹⁷ FLOPs.** Un denso declara 6·N·D. Si la arquitectura no es densa (copia, tablas hash, Muon…), se documentan las operaciones en `como_se_cuentan_los_flops` y se declara el mayor de los dos recuentos.
- **Datos:** `rubenfb23/parametro-golfo-train` en la revisión `afaac338583a34e7437504a26f2bfb12f7424285`, **las primeras 500.000 filas, una vez y en orden**. No se baraja ni se repite.
- **Tokenizador oficial**, sin cambios. Cada corte lleva su `tokenizer.json` byte a byte.
- **El examen no se usa** para entrenar ni para elegir datos o hiperparámetros. Nosotros validamos con las últimas 2.000 filas del shard 3.
- **Cinco cortes** al 10, 25, 50, 75 y 100 % del cómputo (`ck_010` … `ck_100`).
- **Examen:** `lm_eval==0.4.13`, `transformers>=4.57,<5`, `prefix_token_id=1`. `max_length` sale de `max_position_embeddings`: usamos 1.000, como todos (issue #31).
- **Se puede cambiar** la arquitectura, el tamaño, el optimizador y el plan. La ponderación de la pérdida por lengua o dominio la usa el líder (Pícaro), pero el issue #31 sigue sin respuesta oficial.
- Las mejores propuestas **se repiten con tres semillas**.

## Pasos

### 1. Entrenar y examinar (Colab, GPU)
Ver [golfo/COLAB.md](../golfo/COLAB.md). El resultado es `resultados/NOMBRE/ck_*` más `eval-NOMBRE/` con un `results_*.json` por corte.

### 2. Traer los resultados al portátil
La celda A de [envio-r5/celdas_colab_envio.py](../golfo/envio/celdas_colab_envio.py) descarga `r5_envio.zip`. Descomprímelo en `envio-rN/datos/`.

Comprueba que:
- los sha256 de `receta.json` coinciden con el código que se va a publicar;
- el log no tiene pasos repetidos;
- los JSON tienen `prefix_token_id=1` y no usan `limit`.

### 3. Subir los pesos a Hugging Face (Colab, solo CPU; lo hace el dueño de la cuenta)
```python
from google.colab import drive
drive.mount('/content/drive')
from huggingface_hub import notebook_login
notebook_login()          # token de tipo Write, pegado solo en el recuadro
```
```python
from huggingface_hub import HfApi
import os
api = HfApi()
REPO = f"{api.whoami()['name']}/r5-minigolfo-s101"
run = '/content/drive/MyDrive/parametro-mini-golfo/resultados/r5_s101'
api.create_repo(REPO, repo_type='model', private=False, exist_ok=True)
info = api.upload_folder(repo_id=REPO, folder_path=run,
    allow_patterns=['ck_*/*', 'resumen.json', 'receta.json', 'log.jsonl'],   # sin resume.pt
    commit_message='R5 minigolfo s101: cortes ck_010 … ck_100')
print(REPO, info.oid)
```
Apunta el `repo` y la `revision` (40 caracteres). **No borres ni cambies el repo después**, porque los organizadores verifican con esa revisión.

### 4. Código en un commit (fork de LManuXx)
- Fork: `gh repo fork cervanteslabs/parametro-golfo` (ya existe: `LManuXx/parametro-golfo`).
- Una rama por envío, partiendo de `upstream/main`, que solo añade `experimentos/rN/`, con el código **sin tocar** y un README.
  - En R5, el enlace `experimentos/r5/repo-oficial -> ../..` hace que `data.py` encuentre el tokenizador sin cambiar ni un byte.
- Commits con la identidad `LManuXx` y el correo **noreply** de GitHub, nunca el personal.
- Se abre la **PR de código** con la plantilla general (Cambios / Comprobaciones / Material de terceros / resultados).

### 5. Carpeta del envío
```bash
cd repo-oficial
../.venv/bin/python leaderboard/preparar_envio.py --nombre NOMBRE --semana 2026-S53 \
  --run ../envio-rN/datos/rN_s101 --eval ../envio-rN/datos/eval-rN_s101 \
  --salida ../envio-rN/envio/2026-S53/NOMBRE
```
- Rellena los `RELLENAR` de `envio.json`: autores, aporta, cambios, código (enlace al commit), pesos, hiperparámetros y FLOPs.
- Comprueba hasta que salga `Envío válido. BPB ponderado …`:
```bash
../.venv/bin/python leaderboard/generar.py --comprobar ../envio-rN/envio/2026-S53/NOMBRE
```
- Haz la verificación de los organizadores. Descarga los pesos publicados, los examina y compara:
```bash
../.venv/bin/python leaderboard/verificar.py ../envio-rN/envio/2026-S53/NOMBRE --codigo-revisado --lote 8
```
  Debe decir «Las puntuaciones coinciden». En la 4060 tarda ~15 minutos.

### 6. PR de envío
- Otra rama desde `upstream/main` que **solo añade** `leaderboard/envios/SEMANA/NOMBRE/`.
- PR **no borrador** con la plantilla `.github/PULL_REQUEST_TEMPLATE/envio.md`. Título: `[SEMANA] nombre · qué cambia · X,XXXX BPB`.
- Enlaza las dos PR entre sí (`gh pr edit`).
- **Nunca** se edita `LEADERBOARD.md` ni se copian cifras a mano.
- Hay que acreditar las ideas de otros: Cauce (#37, #44, #48, Apache-2.0), parameter-golf, modded-nanogpt…

## Qué pasa después

- **Clasificación:** es automática. El workflow lee el envío de toda PR abierta (no borrador) y actualiza la tabla en minutos, como mucho en una hora. Cuenta la mejor marca de cada persona.
- **Estado «Sin verificar»:** es el de todos. Pasa a verificado cuando el equipo reproduce el resultado y lo apunta en `verificados.json`.
- **Fusión:** manual, y la reservan para cuando se decida el ganador. Es normal que la PR siga abierta.
- **Qué no hacer:** cerrar las PR, pasarlas a borrador o tocar el repo de Hugging Face. Hay que contestar si los organizadores comentan.
- **Siguiente envío:** con otro nombre y otra carpeta. Si cambia el código, otra PR de código.
