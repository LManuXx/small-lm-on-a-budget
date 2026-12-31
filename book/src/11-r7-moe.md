# 11. R7: muchos parámetros, pocos activos

R7 cambia de estrategia: en vez de un modelo denso de 98 M que lee 500 M tokens, usa un modelo de 217 M parámetros del que cada token solo activa 20,7 M, y lee 1.900 M tokens. En la prueba corta bajó 89,6 mBPB frente al control de R5, cuatro veces más que la mejor combinación de R6. El entrenamiento completo dio **0,9584 BPB** en el examen oficial, 82 mBPB menos que R5, aunque una regla nueva lo dejó fuera de la clasificación.

### La idea: un comité de especialistas

Un MoE (*Mixture of Experts*, mezcla de expertos) sustituye el MLP de cada bloque por varios MLP pequeños, los expertos, y un enrutador que decide cuáles usa cada token. Es como un hospital: no todos los médicos ven a todos los pacientes; recepción envía a cada uno a los dos especialistas que le corresponden.

La ventaja encaja con las reglas (capítulo 7): el cómputo depende de los expertos que trabajan, pero el conocimiento se reparte entre todos. Tenemos la capacidad de un modelo grande al coste de uno pequeño.

![Enrutado del MoE de R7: experto compartido y 2 de 32 expertos](img/moe.svg)

### El MoE de R7

| Elemento | Valor en R7 | Para qué |
| --- | --- | --- |
| Expertos por capa | 32, de 416 neuronas cada uno | Especialistas pequeños: más combinaciones posibles |
| Expertos por token | 2 (*top-2*) | Solo esos dos cuestan cómputo |
| Experto compartido | 1, de 448 neuronas, que usan todos los tokens | Guarda lo común (gramática básica) y libera a los demás |
| Enrutador | Puntuación sigmoide por experto | Decide a quién va cada token |
| Equilibrio | Sesgo autoajustable (DeepSeek-V3) y una penalización auxiliar pequeña | Evita que todos los tokens vayan a los mismos expertos |
| Sin descartes | Cada token llega siempre a sus expertos (*dropless*) | No se pierde información cuando un experto está muy solicitado |

El riesgo de un MoE es el colapso: si un experto empieza un poco mejor, el enrutador le manda más tokens, mejora más y los demás se quedan sin aprender. El sesgo autoajustable lo corrige: tras cada paso, sube un poco la puntuación de los expertos poco usados y baja la de los saturados. En la prueba en Colab, el experto más cargado recibía 1,35 veces la carga media: buen reparto.

Para que sea rápido, los tokens se ordenan por experto y cada experto procesa su grupo de una vez con una operación especial de PyTorch (`grouped_mm`). Una prueba automática compara el resultado con un bucle simple experto a experto: coinciden.

### Memoria léxica: tablas de n-gramas casi gratis

La segunda gran pieza son seis tablas hash de unas 262.000 filas de 48 números cada una, 75 M de parámetros en total. Cada tabla responde a una pregunta del tipo «¿qué sé de esta combinación de tokens?»:

| Tabla | Clave |
| --- | --- |
| b2 | Token anterior y token actual, tal cual |
| c2 | Lo mismo, en forma canónica |
| c3 | Los dos anteriores y el actual, canónicos |
| c4 | Los tres anteriores y el actual, canónicos |
| s2 | El de hace dos y el actual (bigrama con salto) |
| b3 | Los dos anteriores y el actual, tal cual |

La forma canónica agrupa variantes de un mismo token: «Casa», «casa» y « casa» (con espacio delante) comparten id. Así, lo que el modelo aprende en un caso sirve para los otros.

Detalles que aprendimos de la investigación:

- **Tamaños primos:** la tabla de pares de R5 tenía 65.536 filas, justo 4 veces el vocabulario. Eso hace que muchos pares caigan siempre en la misma fila. Un tamaño primo evita algunos patrones periódicos, aunque sigue habiendo colisiones.
- **Signo ±1 por n-grama:** si dos n-gramas comparten fila, pueden recibir signos diferentes, y sus errores tienden a anularse.
- **PLE (*Per-Layer Embeddings*):** la memoria no solo entra al principio: cada capa lee su propia proyección, con una puerta.

Como buscar una fila no multiplica nada, estos 75 M de parámetros casi no gastan cómputo. Es la misma idea que usan los dos primeros del leaderboard.

### Otras piezas nuevas

- **Atención más estrecha que el tronco:** el tronco tiene ancho 320, pero la atención trabaja con 256 (4 cabezas de consulta y 2 de clave y valor). Ahorra cómputo de atención, que con 1.900 M tokens se nota.
- **Value embeddings:** dos tablas extra de vectores por token que se suman a los valores de la atención en las primeras y últimas capas. Vienen del *speedrun* modded-nanogpt.
- **Backout:** antes de la cabeza, se resta una parte aprendida del estado de la capa 9. Quita información de bajo nivel que ya no hace falta para predecir.
- **Las piezas ganadoras de R6:** rama de n-gramas (1), bloque enriquecido (6) y salida calibrada (7).
- **Entrenamiento:** Muon con 5 iteraciones en el tronco y 3 en los expertos, lote de 96 filas, tasa 0,015, bajada en raíz durante el 40 % final hasta el 1 % y EMA de 0,0025.

### El presupuesto de R7

| Partida | Valor |
| --- | --: |
| Parámetros totales | 217,5 M |
| Parámetros activos por token | 20,7 M |
| Parámetros en tablas consultadas | 84,9 M |
| Tokens de entrenamiento | 1.900 M (1,9 M filas) |
| 6·N·D | 2,362 × 10¹⁷ |
| Atención | 4,16 × 10¹⁶ |
| Optimizador | 1,38 × 10¹⁶ |
| **Total contado** | **2,935 × 10¹⁷** |

### La prueba corta

Entrenamos R7 con el mismo 3 % del cómputo que las pruebas de R6. Con ese cómputo lee 57 M tokens, casi cuatro veces más que R5 (15 M), porque cada token es mucho más barato. En la RTX 4060 tardó 22 minutos a unos 48.000 tokens por segundo.

| Comparación al final de la prueba | BPB interno | Diferencia con R7 |
| --- | --: | --: |
| Control R5 | 1,4714 | +89,6 mBPB |
| Combinación de R6 (1+6+7) | 1,4501 | +68,3 mBPB |
| **R7** | **1,3818** | referencia |

El examen oficial sobre ese mismo checkpoint de prueba dio 1,3699 (ES 1,2327, CA 1,3796, GL 1,4406, EU 1,5641). Es una nota de un entrenamiento del 3 %, no comparable con el leaderboard, pero confirma que el modelo se carga y se evalúa sin errores con el programa oficial.

### El entrenamiento completo

R7 completo se entrenó en Colab sobre una A100 de 40 GB: 19.791 pasos y 1.900 M tokens en 2 h 40 min, a unos 205.000 tokens por segundo y con 24 GB de memoria. El reparto entre expertos se mantuvo sano todo el rato: el experto más cargado nunca pasó de 2,1 veces la media.

**Resultado oficial: 0,9584 BPB.** Son 82 mBPB menos que R5 (1,0407), un 8 % mejor, y un 18 % mejor que el baseline (1,1688). Por lengua: castellano 0,8655, catalán 0,9537, gallego 1,0095 y euskera 1,0976. Ese día habría sido la tercera mejor marca por participante, pero la organización limitó los datos a las 500.000 primeras filas y R7, con 1,9 M, quedó fuera de la clasificación (capítulo 12).

| Corte | Validación interna R7 | Interna R5 | Diferencia | Examen oficial R7 |
|---|---:|---:|---:|---:|
| 10 % | 1,1074 | 1,2391 | −132 | 1,1230 |
| 25 % | 1,0362 | 1,1536 | −117 | 1,0489 |
| 50 % | 1,0050 | 1,1144 | −109 | 1,0166 |
| 75 % | 0,9735 | 1,0748 | −101 | 0,9843 |
| 100 % | 0,9478 | 1,0296 | −82 | **0,9584** |

Dos lecciones:

- **La ventaja se reduce con el entrenamiento.** El modelo grande saca más ventaja al principio. En el último tramo, el del enfriamiento del ritmo de aprendizaje, R7 bajó 26 mBPB y R5 había bajado 45. Nuestra predicción a mitad de camino (0,937 interno) fue 11 mBPB optimista justo por eso.
- **La validación interna predice bien el examen.** El examen oficial salió unos 11 mBPB por encima de la validación interna, la misma distancia que en R5. Con esa regla predijimos 0,959 a partir de la cifra interna, y salió 0,9584.

Todos los números están en [`results/r7/tabla_bpb.md`](https://github.com/LManuXx/small-lm-on-a-budget/blob/main/results/r7/tabla_bpb.md).

## Enrutar sin confundir selección y mezcla

Para seguir una decisión de R7, reduce los 32 especialistas a cuatro. Las puntuaciones tras la sigmoide son 0,8, 0,6, 0,5 y 0,1. Con dos plazas entrarían los dos primeros. Si el tercero recibe un sesgo de balanceo de 0,2, entra en lugar del segundo. En el [enrutador del proyecto](https://github.com/LManuXx/small-lm-on-a-budget/blob/main/golfo/r8/modeling_r8.py) el sesgo interviene en la selección. Los pesos de la mezcla se calculan con las puntuaciones originales.

Para los elegidos, el total es 0,8 + 0,5 = 1,3. Sus pesos normalizados valen 8/13 y 5/13. Si devuelven respectivamente (13, 0) y (0, 13), la mezcla vale (8, 5) antes de escalas adicionales y de sumar el experto compartido. El enrutador puede repartir oportunidades de entrenamiento sin sumar ese incentivo al contenido de cada respuesta.

### Medir la carga

Con 96 tokens y dos plazas se reparten 192 asignaciones. Si hay 32 expertos, la media es 6. Un experto con 15 asignaciones soporta 2,5 veces la media. Repite el cálculo por capa y por lengua. Un promedio global equilibrado podría esconder una capa en la que casi todo el euskera pasa por el mismo par.

**Experimento mental.** Si todos los expertos devuelven exactamente el mismo vector, cambiar la selección manteniendo pesos normalizados deja intacta la mezcla. Ver rutas distintas prueba que hay reparto de trabajo. Para comprobar especialización, mide además cuánto empeora la pérdida al sustituir al experto elegido por otro en ejemplos reservados.
