# 8. La competición: Parámetro MiniGolfo

Parámetro MiniGolfo es una competición abierta de [CervantesLabs](https://github.com/cervanteslabs/parametro-golfo) para entrenar el mejor modelo de lenguaje pequeño en las lenguas de España con un presupuesto fijo de cómputo. Gana el BPB ponderado más bajo.

### Las reglas que importan

| Regla | Valor |
| --- | --- |
| Cómputo máximo | 3 × 10¹⁷ FLOPs por entrenamiento |
| Datos | El mismo dataset para todos, en el mismo orden. Desde el 30-12-2026, como máximo las 500.000 primeras filas (unos 500 M tokens); se pueden repetir declarándolo |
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

Así estaba la cabeza de la clasificación por participante el 31-12-2026, ya con la regla de las 500.000 filas:

| Puesto | Envío | BPB ponderado | Idea principal |
| --: | --- | --: | --- |
| 1 | [moe128-sobre-alberti-v4 (#212)](https://github.com/cervanteslabs/parametro-golfo/pull/212) | 0,9485 | alberti-v4 con 128 expertos pequeños, top-6 |
| 2 | [alberti-v4 (#193)](https://github.com/cervanteslabs/parametro-golfo/pull/193) | 0,9534 | MoE de 18 capas, memoria léxica y punteros de copia, 1,53 vueltas |
| 3 | [picaro-v3 (#170)](https://github.com/cervanteslabs/parametro-golfo/pull/170) | 0,9597 | MoE de 48 expertos, 1,5 vueltas, memoria discreta |
| 4 | [llull-v2 (#198)](https://github.com/cervanteslabs/parametro-golfo/pull/198) | 0,9632 | machado-eco a 18 capas, con Engram y dropout en las tablas |
| 5 | [telar-v1 (#235)](https://github.com/cervanteslabs/parametro-golfo/pull/235) | 0,9643 | Dos flujos residuales, MoE de 48 expertos y memoria léxica por bytes |
| 6 | **r9-moe-mosaico (#238), nosotros** | **0,9700** | MoE con memoria léxica, Memory Mosaics y AdEMAMix (capítulo 12) |

Cuando enviamos R5 quedó 4.º. En pocos días los demás pasaron a modelos MoE con memorias léxicas y más datos, y bajamos al 13.º. R7 (0,9584) habría sido el 3.º, pero el 30-12-2026 la organización limitó los datos a 500.000 filas y quedó fuera de la clasificación. R8 (0,9931) fue nuestra primera marca con la regla nueva y R9 (0,9700) la mejora. Fuente: [LEADERBOARD.md](https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/LEADERBOARD.md), consultado el 31-12-2026; ninguno de estos envíos está verificado aún.

## Construir una fila diminuta

![Una secuencia El sol sale EOS produce tres parejas desplazadas](img/fila.svg)

Escribe cuatro tarjetas y coloca una copia de la fila debajo, desplazada un lugar a la izquierda. Arriba lees «El», «sol», «sale». Abajo lees «sol», «sale», fin. La red recibe las tres primeras tarjetas a la vez. La máscara causal garantiza que la primera posición solo vea «El». La segunda podrá usar «El sol» incluso si la primera predicción fue incorrecta. Esta práctica se llama *teacher forcing*.

Durante la generación, en cambio, un error pasa a formar parte de la entrada siguiente. Para medir ese efecto puedes guardar dos continuaciones del mismo comienzo, una con prefijos reales y otra alimentada por las propias decisiones del modelo. Solo la primera sigue la trayectoria del documento de referencia en cada paso.

### Tres incógnitas distintas

| Pregunta | Herramienta | Riesgo |
|---|---|---|
| ¿Está aprendiendo? | Pérdida en los lotes de entrenamiento | Puede memorizar |
| ¿Qué variante elijo? | Validación interna reservada | Podemos adaptar nuestras decisiones a esa muestra |
| ¿Qué resultado comunico? | Evaluación final con protocolo fijado | Consultarla repetidamente la convierte en otra validación |

**Ejercicio de auditoría.** Dos filas tienen números distintos pero la primera acaba a mitad de una noticia y la segunda continúa esa noticia. ¿Basta con reservar la segunda? Para una prueba de generalización a documentos nuevos, separa por documento antes de crear ventanas o excluye los documentos que atraviesan la frontera. En una competición conserva el orden exigido y registra qué filas quedan excluidas de tu prueba interna.
