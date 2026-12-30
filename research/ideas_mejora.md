# Plan hacia el primer puesto (30-12-2026)

Partimos de **R5 = 1,0407** (4.º). El líder, **Pícaro, está en 1,0256**: nos faltan 0,015. Como los demás siguen mejorando, el objetivo realista es **≤ 1,020**.

Las cifras en mBPB son milésimas de BPB oficial (1 mBPB = 0,001). Como referencia, en nuestra curva duplicar los tokens baja unos 50 mBPB.

## 1. Qué hacen los tres de arriba

### Pícaro / Tramontana (ArthurOstapenko, #81 y #82): 1,0289 → 1,0256
Usan la misma base que nosotros (copia, pares, smear, XSA, puertas, máscara por documento, EMA, 500.000 filas, contexto 1.000). Las diferencias:

| Pieza | Nosotros (R5) | Ellos | Lo que midieron |
|---|---|---|---|
| Forma | 12 capas, d=768, 12 cabezas MHA, MLP 2.176 | **16 capas, d=640, GQA-5** (10 Q / 5 KV), FFN 2.560 | −1,25 mBPB en las 4 lenguas, con menos parámetros |
| Optimizador | Muon agrupado, lote 25 | **NorMuon V4** (QKV dividido, normalización `v^-0,25`, *cautious weight decay*), **lote 32** | −2,3 mBPB frente a lote 25. Menos FLOPs de Newton-Schulz, que permiten un FFN más ancho |
| Activación y extras | ReLU² | **xIELU**, **lag2** (token de hace dos posiciones), **z-loss 1e-4**, **calibración afín de logits** | −1,26 mBPB entre todos |
| Pares de tokens | Hash 65.536×64 (con colisiones) | **Doble tabla con índices coprimos** 65.521×32 + 65.519×32, **sin colisiones** | Gana sin coste de FLOPs ni parámetros |
| Salida | Softmax + copia | **3 ramas:** softmax + copia neuronal con *null-key* y rasgos de sufijo + **continuación causal exacta de n-gramas 1..4** (busca en el contexto lo que siguió a los últimos 1–4 tokens) | Sin FLOPs de matrices. Encaja con un examen tan repetitivo (BOE, DOGC, Wikipedia) |
| Bloque | x0 mix | **CanonConv** (convolución causal k=4 con corte en `<eos>`), **value residual**, **U-Net skips** | Sin ablación separada |
| Plan | Bajada lineal en el 45 % final | **1-sqrt WSD** en el 25 % final hasta el 3 % | — |
| Pérdida | Uniforme (τ 0,5 fijo no nos aportó) | **Rampa suave de 0 a 1 en el primer 55 %**: `lang_alpha=0,45`, `byte_lang_beta=0,35`, `wiki_boost=1,30`, razón máx/mín acotada a ~2,4× | **−3,3 mBPB** (Pícaro frente a Tramontana). La versión agresiva (11,5×) empeoró +29 mBPB |

**Desglose:** la arquitectura y el optimizador aportan **~12 mBPB** (1,0407 → 1,0289) y la ponderación **~3 mBPB** más.

### Lexical SplineKAN v3 (EduardGilM, #89 y #90): 1,0330
- 12 capas, d=704, con FFN de **splines cuadráticas** (KAN): −2 mBPB frente a ReLU² en su ablación 1:1.
- **Convolución causal *depthwise* k=3** antes de la atención, *value residuals* e *input skips*.
- **2 tablas de bigramas + 1 de trigramas** (131.072×96).
- **Copia causal con 2 cabezas.**
- **NorMuon con Q/K/V separados**, lote 64.
- Lo más útil del envío: el 97,7 % de su salto viene del tronco + Muon. Cada adorno aporta unos 2 mBPB.

### Cauce Expertos + SOAP (maurovidal23, #85): 1,0357
- Es la arquitectura de Cauce (#52) **cambiando solo Muon por SOAP**: −1,9 mBPB al final y −6/−7 mBPB a mitad del entrenamiento.
- **Gasta 14 PFLOPs menos** que Muon, y ese margen se puede invertir en el modelo.

### Lo que no funciona (de todos)
- MoE: aporta ≈ ruido.
- Bucles (*looped*) por sí solos.
- H-Net y MTP.
- Polar Express NS-3: +3,5 mBPB.
- Ponderación agresiva de la pérdida.
- Saltos bruscos de pesos al final.

## 2. Plan para R6

Ordenado por ganancia esperada entre coste. Cada pieza se prueba **sola, sobre R5**, en ablaciones cortas en la 4060 (600 pasos = 15 M tokens, ~20 min). Se queda si mejora más que el ruido (~2–3 mBPB en esas ablaciones).

| # | Cambio | Ganancia esperada | Coste | Riesgo |
|---|---|---|---|---|
| 1 | **Rama de continuación exacta n-grama 1..4**: buscar en el contexto del mismo documento la última vez que aparecieron los últimos k tokens y dar probabilidad a lo que siguió. Se mezcla con softmax y copia mediante la puerta | 3–6 mBPB | 1 día. Sin FLOPs de matrices, pero hay que hacer bien los índices en GPU | Medio: es lo más nuevo. Hay que reproducirlo exacto en el `modeling` de HF |
| 2 | **Optimizador: NorMuon V4 + lote 32**, o **SOAP** (ahorra FLOPs) | 2–3 mBPB | Medio día con NorMuon. SOAP requiere más trabajo | Bajo |
| 3 | **Forma 16 capas × d=640, GQA-5, FFN ~2.560** (reajustando para llenar el presupuesto) | ~1,3 mBPB | Horas | Bajo |
| 4 | **Pares con doble índice sin colisiones** (65.521 / 65.519, 2×32) + **tabla de trigramas** | 1–3 mBPB | Horas | Bajo |
| 5 | **Copia mejorada:** *null-key*, rasgos de sufijo y 2 cabezas de copia | 1–3 mBPB | Medio día | Bajo |
| 6 | **Bloque:** convolución causal corta (k=3–4, corte en `<eos>`), value residual, U-Net skips, lag2 | 1–3 mBPB | Medio día | Bajo |
| 7 | **xIELU, z-loss 1e-4 y calibración de logits** | ~1 mBPB | Horas | Bajo |
| 8 | **Plan 1-sqrt WSD** con bajada en el 25–45 % final (barrer los dos) | 0–2 mBPB | Gratis | Bajo |
| 9 | **Rampa suave de ponderación** por lengua, bytes y wiki (como Pícaro, razón ≤ 2,4×, de 0 a 1 en el primer 55 %) | ~3 mBPB | Horas | **Reglas:** el issue #31 sigue sin respuesta. Hacer el envío sin ella y otro con ella, como Tramontana y Pícaro |
| 10 | **Splines KAN** en el FFN | ~2 mBPB | 1 día | Medio: cuesta velocidad en L4 |

**Suma optimista:** 15–30 mBPB, lo que llevaría R6 a **~1,010–1,025**. Las ganancias no se suman del todo, así que el primer puesto **no está asegurado**. Por eso conviene empezar por lo que más pesa: 1, 2, 3 y 4.

## 3. Cómo hacerlo

1. **Ablaciones en local (RTX 4060, gratis).**
   - Tienen que caber en 8 GB: usar `--micro 5`.
   - Primero R5 tal cual como control y luego cada pieza sola.
   - El orden: 1 → 2 → 3 → 4 → 5 → 6/7/8.
   - Si dos piezas mejoran, se prueban juntas.
2. **Presupuesto.**
   - `budget()` tiene que contar las nuevas piezas: GQA cambia la atención; NorMuon y SOAP cambian el coste del optimizador; las convoluciones y la rama n-grama también suman.
   - Hay que declarar el máximo entre 6·N·D y lo contado.
   - El margen ahora es de 3,1e15 FLOPs.
3. **Un run completo de R6 en Colab** (L4, ~3,5 h, ~10 unidades).
   - Se examina igual que R5 ([golfo/COLAB.md](../golfo/COLAB.md)) y se envía igual ([ENVIOS.md](ENVIOS.md)).
   - Si se usa la ponderación, van dos envíos (sin ella y con ella) para aislar su efecto.
4. **Tres semillas** del mejor (≈ 30 unidades). Las reglas dicen que las mejores propuestas se repiten con tres semillas, y eso da credibilidad.
5. **Saldo:** quedan ~160 unidades. Dan para unos 12–15 runs completos, así que se puede iterar 3–4 veces sobre R6.

## 4. Lecciones de R4 y R5

- **La copia causal es la pieza clave:** sin ella, +114 mBPB en la ablación.
- **La máscara por documento ayuda** (−15 mBPB en la ablación), aunque ya la usan otros.
- Un τ fijo por lengua (0,5) no aportó nada medible. Lo que funciona es una **rampa suave y acotada** (Pícaro).
- La validación interna sale 5–11 mBPB por debajo del examen, sobre todo en euskera. Sirve para **comparar** variantes, no como cifra absoluta.
- **R4 (contexto 4.000, ~973.000 filas) no era válido.** Hay que leer las reglas antes de lanzar.
