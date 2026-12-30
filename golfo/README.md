# golfo: nuestro entorno de pruebas

Código propio para iterar en el minigolfo con una sola GPU. Se ejecuta desde `parametro-mini-golfo/` con el entorno `.venv`.

> **La receta actual es [`r5/`](r5/README.md)**, la que enviamos (1,0407). El resto de esta página describe el entorno de pruebas de R0–R4, que es más antiguo. Para Colab, ver [COLAB.md](COLAB.md). El cuaderno de R5 se genera con `python golfo/hacer_cuaderno_r5.py golfo`.

| Fichero | Qué hace |
|---|---|
| `model.py` | Modelo con la forma exacta de Qwen3 (QK-norm, SwiGLU, RMSNorm, embeddings atados) y máscara por documento |
| `muon.py` | Optimizador Muon con la escala de Moonlight y weight decay |
| `data.py` | Datos en el orden oficial, validación propia y BPB por lengua |
| `train.py` | Entrenamiento por fracción del presupuesto de FLOPs (`--frac 0.1` = 10 %) |
| `export.py` | Exporta a `Qwen3ForCausalLM` de transformers y comprueba que los logits coinciden |
| `cola.py` | Cola de experimentos (barrido de lr y comparación al 10 %) |

## Reglas que respetamos

- **Presupuesto:** los pasos se calculan como `frac × 2,929e17 / (6 · N · 128.000)`, con N = todos los parámetros (embedding incluido).
- **Datos:** filas en el orden oficial y sin barajar. Un modelo más pequeño consume más filas del prefijo (pendiente de confirmar con la organización si se puede pasar de 500.000).
- **Validación:** las últimas 2.000 filas del shard 3 (filas 1.998.000–2.000.000). Ningún entrenamiento del minigolfo llega ahí, así que no se toca el examen.
- **BPB propio:** bits por byte de UTF-8 por lengua, sin contar las predicciones de `<eos>`, ponderado 0,4/0,2/0,2/0,2. Es comparable entre nuestros experimentos, no con la cifra oficial: las filas de validación empiezan a mitad de documento y son texto web/wiki, no boletines.

## Uso

```bash
python golfo/train.py --nombre prueba --frac 0.1 --microbatch 8
python golfo/export.py resultados/prueba
```

Los resultados quedan en `resultados/NOMBRE/`:

| Fichero | Contenido |
|---|---|
| `config.json` | Argumentos, parámetros, pasos, tokens, FLOPs, bytes por token y multiplicadores por lengua |
| `log.jsonl` | Pérdida y tokens/s cada 25 pasos; BPB de validación en cada corte (10, 25, 50, 75 y 100 %, campo `corte`) |
| `resumen.json` | Resultado final, segundos y VRAM máxima |
| `ck_010/` … `ck_100/` | Cada corte exportado a `Qwen3ForCausalLM` (safetensors + tokenizador oficial), como pide el leaderboard. Pasan `validar_checkpoint` de `evaluar_ejecucion.py` |
| `modelo.pt` | Pesos del último corte (para `reevaluar.py`) |
| `resume.pt` | Pesos y estado de los optimizadores del último corte, para `--reanudar` |

### Opciones principales de `train.py`

| Opción | Por defecto | Qué controla |
|---|---|---|
| `--modelo` | `qwen` | `qwen` (nuestro modelo) o `baseline` (el `model.py` oficial, para comparar) |
| `--d --capas --cabezas --mlp` | 512, 13, 8, 1408 | Forma del modelo (~50,15 M parámetros) |
| `--opt` | `muon` | `muon` (Muon para las matrices + AdamW para embedding y vectores) o `adamw` |
| `--lr` | 3e-3 | Learning rate compartido por Muon y AdamW (escala de Moonlight) |
| `--sched` | `wsd` | `wsd` (constante y bajada lineal en el último `--cooldown`) o `cosine` |
| `--floor` | 0 | Fracción del lr al final (el baseline oficial usa 0,1) |
| `--tau` | 0 | Pesos por lengua: 0 = sin ponderar, 1 = alineado con los pesos del BPB |
| `--doc-mask` | apagado | Atención solo dentro de cada documento |
| `--frac` | 0,1 | Fracción del presupuesto de FLOPs |
| `--reanudar` | apagado | Sigue desde `resume.pt` con los mismos argumentos (probado: corte al 50 % y reanudación) |

## Comprobaciones hechas

- **Exportación:** `export.py` reproduce los logits de nuestro modelo en `Qwen3ForCausalLM` con diferencia 0.
- **Máscara por documento:** un documento evaluado dentro de una fila empalmada da los mismos logits que evaluado solo (diferencia ~2e-6). Cada `<eos>` abre el documento siguiente, igual que `prefix_token_id=1` en el examen.
- **Prueba de humo:** entrenamiento, validación y exportación funcionan con los dos modelos (`--modelo qwen` y `--modelo baseline`).
- **Evaluación oficial:** `lm_eval` carga y puntúa un checkpoint exportado del baseline (prueba con `--limit 2`).

## Primera tanda de experimentos (`cola.py`, en pausa)

```bash
python golfo/cola.py > resultados/cola.log 2>&1
```

Tarda unas 3,5 horas. Se salta los experimentos que ya tengan `resumen.json`, así que se puede relanzar si se corta.

1. **Barrido de lr de Muon** sobre el modelo de 50 M, al 5 % del presupuesto: 1,5e-3, 3e-3 y 6e-3. Si el mejor cae en un extremo, añade otro valor.
2. **Comparación al 10 %** con el mejor lr:

| | Experimento | Qué mide |
|---|---|---|
| R0 | Baseline oficial (AdamW 6e-4, coseno al 10 %) | Referencia en igualdad de presupuesto |
| R1 | Baseline + Muon WSD | Lo que aporta el optimizador |
| R2 | Qwen 50 M + Muon WSD | Lo que aporta además el tamaño |
| R3 | R2 + pesos por lengua (τ = 0,5) | Lo que aporta ponderar CA, GL y EU |

El resumen queda en `resultados/comparacion_10pct.json`.

## Pendiente

- Entrenar con contexto largo: empalmar filas consecutivas del mismo flujo dentro de cada paso y hacer crecer el contexto de 512 a 4.096. La máscara por documento ya está.
- Cambiar los pesos por lengua y por fuente (wiki) durante la bajada final del lr.
- Media EMA de los pesos al final.
- Script para evaluar con `lm_eval` el modelo exportado y comparar con nuestro BPB de validación.

## Cuidado

- Hasta el 29-12-2026 los cortes intermedios solo se evaluaban si el paso era múltiplo de 25. En la tanda al 10 % solo se evaluó el final.

- Con el modelo de 50 M usa `--microbatch 8`; con 16 se queda sin memoria.
- Nuestro BPB de validación **no se compara con el 1,1688 oficial**. Sirve solo para comparar nuestros experimentos entre sí.
- Pasar del 10 % al 100 % puede cambiar el lr óptimo (suele bajar). Hay que confirmarlo antes del entrenamiento completo.
