# R8 y R9

MoE con memoria léxica bajo la regla de las **500.000 primeras filas** (1,5 vueltas, 249.952 filas repetidas declaradas). El mismo código entrena R8 y R9: R9 solo añade opciones. Es el código exacto con el que se entrenó R9 (sha256 en `receta.json`, publicado con los pesos).

| Fichero | Qué es |
|---|---|
| `modeling_r8.py` | Modelo (entrenamiento y transformers con `trust_remote_code=True`, mismo código) |
| `train_r8.py` | Entrenamiento, épocas sobre las 500.000 filas, presupuesto de FLOPs y cortes. Se niega a arrancar con más de 500.000 filas distintas |
| `comprobar_r9.py` | Causalidad, aislamiento entre documentos, suma 1, entrenamiento = transformers, MoE rápido = bucle, memoria léxica que no cruza `<eos>` |
| `../hacer_cuaderno_r9.py` | Genera `../colab_r9.ipynb` con el código incrustado |

## Recetas

| | R8 | R9 |
|---|---|---|
| Tronco | 14 capas × 320, Q=256 / KV=128 | 16 capas × 448, Q=384 / KV=128 |
| MoE | 16 expertos top-2 de 2.560 + compartido de 448 | 32 expertos top-2 de 1.088 + compartido de 448 |
| Parámetros activos / totales | 59,1 M / 490,3 M | 53,2 M / 633,3 M |
| Memoria léxica | 8 tablas hash (n-gramas canónicos UTF-8, sufijos y prefijos), `lex_dropout` 0,1 | igual |
| Salida | softmax + copia + n-gramas aprendidos, puertas con señales de confianza, Scalable-Softmax | igual |
| Atención | — | Memory Mosaics (`--mosaico`) |
| Optimizador | Muon + AdamW | Muon + AdEMAMix en embeddings y matrices densas + AdamW (`--ademamix 5 --ademamix-denso`) |
| FLOPs contados | 2,966e17 | 2,954e17 |
| Examen oficial | 0,9931 | **0,9700** |

## Comandos

```bash
python golfo/r8/comprobar_r9.py
# R8
python golfo/r8/train_r8.py --nombre r8_s101 --filas 750000 --expertos 16 --puertas --ssmax --canon-utf8 \
  --ngram-aprendido --ngram-extra 3 --lex-tablas 8 --lex-dropout 0.1 --micro 48
# R9
python golfo/r8/train_r8.py --nombre r9_s101 --filas 750000 --d 448 --capas 16 --attn 384 --expertos 32 \
  --puertas --ssmax --canon-utf8 --ngram-aprendido --ngram-extra 3 --lex-tablas 8 --lex-dropout 0.1 \
  --mosaico --ademamix 5 --ademamix-denso --micro 32
```

`--micro` solo cambia la memoria. `--reanudar` sigue desde el último corte. Evaluación oficial:

```bash
cd repo-oficial && python evals/bpb_heldout/tools/evaluar_ejecucion.py ../resultados/r9_s101 \
  --salida ../resultados/eval-r9_s101 --model-args-extra trust_remote_code=True
```
