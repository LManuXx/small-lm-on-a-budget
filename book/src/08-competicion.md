# 8. La competición: Parámetro MiniGolfo

Parámetro MiniGolfo es una competición abierta de [CervantesLabs](https://github.com/cervanteslabs/parametro-golfo) para entrenar el mejor modelo de lenguaje pequeño en las lenguas de España con un presupuesto fijo de cómputo. Gana el BPB ponderado más bajo.

### Las reglas que importan

| Regla | Valor |
| --- | --- |
| Cómputo máximo | 3 × 10¹⁷ FLOPs por entrenamiento |
| Datos | El mismo dataset para todos, en el mismo orden. Cada ejecución usa el prefijo que necesite |
| Tokenizador | `spanislm-16k-baseline`, obligatorio |
| Contexto | 1.000 tokens al entrenar y al evaluar |
| Checkpoints | Al 10, 25, 50, 75 y 100 % del cómputo |
| Nota | BPB ponderado del último checkpoint (40 % ES, 20 % CA, 20 % GL, 20 % EU) |
| Verificación | Las mejores propuestas se repiten con tres semillas |

### Los datos

El dataset viene ya tokenizado. Cada fila tiene 1.001 tokens: los 1.000 primeros son la entrada y los 1.000 últimos, el objetivo (la misma fila desplazada un token). Los documentos van seguidos y separados por `<eos>`, así que una fila puede contener el final de un documento y el principio de otro.

En cada lengua, el 80 % del texto es web filtrada (FineWeb-2) y el 20 %, Wikipedia (FineWiki). No hay inglés ni código.

### El examen

Son 600 documentos que nadie puede usar para entrenar: boletines oficiales (BOE, DOGC, DOG y BOPV) y artículos recientes de Wikipedia. Están congelados y se comprobó que no se solapan con los datos de entrenamiento. El modelo entregado se carga con la librería estándar de Hugging Face y se evalúa con un programa común.

Como los boletines oficiales tienen frases y fórmulas que se repiten dentro del mismo documento, las técnicas que copian del propio documento rinden mucho (capítulo 9).

### Cómo se entrega

1. El código de entrenamiento y del modelo, en una PR al repositorio oficial.
2. Los pesos de los cinco checkpoints, en Hugging Face.
3. Una PR de envío con la configuración, la semilla, los FLOPs, el tiempo de GPU y el BPB de cada checkpoint.

### El leaderboard

Así estaba la cabeza de la clasificación el 30-12-2026, mañana:

| Puesto | Envío | BPB ponderado | Idea principal |
| --: | --- | --: | --- |
| 1 | [machado (#131)](https://github.com/cervanteslabs/parametro-golfo/pull/131) | 0,9393 | MoE de 48 expertos, 25,9 M activos de 330 M, memoria léxica, 1.888 M tokens |
| 2 | [engram-moe-20m (#124)](https://github.com/cervanteslabs/parametro-golfo/pull/124) | 0,9430 | MoE de 48 expertos, 19,9 M activos, memoria léxica tipo Engram, 1.953 M tokens |
| 3 | [picaro-v2 (#111)](https://github.com/cervanteslabs/parametro-golfo/pull/111) | 0,9665 | MoE de 16 expertos, 1.000 M tokens |
| 4 | [morfmore-v2-1000 (#126)](https://github.com/cervanteslabs/parametro-golfo/pull/126) | 0,9787 | Grupos de 96 expertos por profundidad, embeddings morfológicos |
| 5 | [cauce-moe16 (#108)](https://github.com/cervanteslabs/parametro-golfo/pull/108) | 1,0130 | MoE de 16 expertos |
| 13 | **r5-copia-docmask (#92), nosotros** | **1,0407** | Transformer denso de 98 M con copia, 500 M tokens |

Cuando enviamos R5 quedó 4.º. En pocos días los demás pasaron a modelos MoE con memorias léxicas y más datos, y bajamos al 13.º. R7 es nuestra respuesta: con 0,9584 BPB sería la tercera mejor marca por participante. Fuente: \[LEADERBOARD.md\](https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/LEADERBOARD.md), consultado el 30-12-2026; ninguno de estos envíos está verificado aún.
