# R6 (en preparación)

R6 parte de una copia de R5 (`golfo/r5/`, que no se toca) y añade las piezas 1–8 de [ideas_mejora.md](../../research/ideas_mejora.md) §2, cada una con su flag. **Sin flags es R5**, con una corrección: en la copia de R5, la clave de la posición `j` suma el estado de `j−1`, y en el `<eos>` que abre un documento ese estado pertenece al documento anterior. Eso cruzaba `<eos>` (en `comprobar_r6.py`, cambiar el documento anterior movía hasta 3,5 nats las log-probabilidades del siguiente). En R6 esa clave se corta. Con `--copia-como-r5` se recupera R5 bit a bit. En el examen no influye, porque cada ventana contiene un solo documento.

| Pieza | Flags (`--piezas N` los activa) | Qué hace |
|---|---|---|
| 1 | `--ngram` | Continuación exacta de n-gramas 1..4 dentro del documento (pesos 1/8/64/512, sin parámetros) como tercera rama de la mezcla softmax + copia + n-grama, con su propia puerta |
| 2 | `--normuon --lote 32` | NorMuon V4: QKV ortogonalizado por trozos, normalización `v^-0,25`, momento adaptativo, tope de confianza del 2 % y *cautious WD*. Lote de 32 filas (15.625 pasos) |
| 3 | `--forma` | 16 capas × 640, GQA-5 (10 Q / 5 KV), FFN automático (el mayor que cabe: 2.496 sola y 2.560 con todas las piezas) |
| 4 | `--pares-dobles --trigramas 32768` | Pares 65.521 / 65.519 × 32 (0 colisiones conjuntas en los 16.384² bigramas, comprobado) y tabla hash de trigramas 32.768 × 32 |
| 5 | `--copia-null --copia-cabezas 2` | Columna nula en la copia (su masa vuelve a la softmax) y 2 cabezas con enrutador |
| 6 | `--conv 4 --vres --unet --lag2` | Convolución causal depthwise k=4 antes de QKV y del FFN, cortada en `<eos>`; *value residual*; saltos U-Net; embedding de hace dos tokens |
| 7 | `--act xielu --z-loss 1e-4 --calib` | xIELU, z-loss y calibración afín de los logits |
| 8 | `--bajada sqrt --cooldown 0.25` | Plan 1-sqrt WSD en el 25 % final |

`--mlp 0` elige el FFN automáticamente (hasta 2,99e17). `--solo-presupuesto` imprime el recuento sin usar la GPU.

## Presupuesto (receta completa, 500 M tokens)

`budget()` cuenta, además de lo de R5: GQA (por parámetros y por cabezas de consulta), copia por cabeza, rama n-grama (~24 operaciones por par de la ventana), xIELU, calibración, Newton-Schulz con QKV dividido y las operaciones elemento a elemento del optimizador. Se niega a arrancar si alguna de las dos cuentas pasa de 3e17.

| Piezas | FFN | Parámetros | 6·N·D | Contado |
|---|---:|---:|---:|---:|
| ninguna (= R5) | 2.176 | 97,99 M | 2,940e17 | 2,969e17 |
| 3 | 2.496 | 96,12 M | 2,884e17 | 2,968e17 |
| 4 | 2.176 | 99,06 M | 2,972e17 | 2,970e17 |
| 1–8 | 2.560 | 98,71 M | 2,961e17 | 2,963e17 |

Al compararlo con `FlopCounterMode`, la configuración base sale un 3 % más alta. Es el recálculo de QKᵀ que hace el kernel de atención en la pasada hacia atrás, que la convención de R5 y de Pícaro no cuenta.

## Comprobado

`python golfo/r6/comprobar_r6.py --colisiones` (modelos pequeños, float32). Se probaron R6 sin flags, R5 exacto, cada pieza sola y todas:
- Cambiar un token no altera ninguna salida anterior.
- Cambiar el documento anterior no altera el siguiente, salvo en R5 exacto, donde la prueba detecta la fuga.
- Las probabilidades suman 1 (±4e-7).
- La pérdida de entrenamiento (flex_attention) y las log-probabilidades de transformers coinciden (≤2e-6).
- La rama n-grama coincide con una implementación por fuerza bruta.
- Los pares dobles no tienen colisiones.

## Pendiente (necesita la GPU libre)

- R6 `--copia-como-r5` frente a R5: misma pérdida en los primeros pasos.
- 40 pasos con cada pieza y con todas, con `--micro 5`: memoria y tok/s.
- `evaluar_ejecucion.py --model-args-extra trust_remote_code=True` sobre la prueba con todas las piezas.
- `comprobar_r6.py --flops` con todas las piezas (se quedó sin memoria con el juego abierto).

## Tanda nocturna

`golfo/r6/ablaciones_noche.sh`. Ejecuta, en orden, el control, cada pieza, todas juntas y unos extras: segunda semilla, R5 exacto, NorMuon con lote 25, sqrt en el 45 % y todas con la semilla 102. Los extras se omiten si no caben en 7 h 30 min. Los logs van a `resultados/ab6_*.log`, el estado a `resultados/ab6_estado.tsv` y la tabla a `resultados/ablaciones_r6.md`. Al final ejecuta `systemctl suspend`, que funciona sin sudo en esta máquina (logind `CanSuspend = yes`).

## Créditos

Cauce (#37, #44, #48, Apache-2.0); Tramontana/Pícaro (ArthurOstapenko, #81/#82, Apache-2.0), que acredita NorMuon V4 (#67) y Brétema (#75–#78); Lexical SplineKAN (EduardGilM, #89) por la copia con 2 cabezas; xIELU (Huang y Schlag, 2025); ResFormer (*value residual*). Todo está reimplementado, no copiado.
