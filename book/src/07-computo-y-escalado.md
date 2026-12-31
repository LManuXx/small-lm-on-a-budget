# 7. Cómputo y escalado: el presupuesto de 3 × 10¹⁷ FLOPs

En esta competición no limita el tiempo ni el dinero, sino el número de operaciones: 3 × 10¹⁷ FLOPs por entrenamiento. Toda decisión de diseño es, en el fondo, una forma de gastar ese presupuesto.

### Qué es un FLOP

Un FLOP es una operación aritmética con decimales: una suma o una multiplicación. 3 × 10¹⁷ son 300.000 billones. Una A100 los consume en unas 3 a 4 horas con nuestro código.

### La regla 6·N·D

Entrenar un modelo cuesta, aproximadamente:

```text
FLOPs ≈ 6 · N · D
```

N es el número de parámetros y D el número de tokens de entrenamiento. El 6 sale de 2 operaciones por parámetro en el paso hacia delante y 4 en el paso hacia atrás.

La consecuencia es un dilema fijo: con el presupuesto cerrado, un modelo el doble de grande solo puede leer la mitad de texto.

| Receta | Parámetros que cuentan | Tokens | 6·N·D |
| --- | --: | --: | --: |
| Baseline oficial | 97,6 M | 500 M | 2,9 × 10¹⁷ |
| R5 | 98 M | 500 M | 2,94 × 10¹⁷ |
| R7 | 20,7 M activos | 1.900 M | 2,36 × 10¹⁷ |

### Lo que sí cuenta y lo que no

Las reglas cuentan algo más que 6·N·D: la atención, el optimizador y cualquier cálculo extra. Pero no todo parámetro cuesta igual:

- **Tablas que se consultan** (embeddings, memorias de n-gramas): buscar una fila no multiplica nada, así que apenas cuentan. Esta es la grieta que explotan las memorias léxicas (capítulo 11).
- **Expertos que no se usan:** en un MoE, cada token solo pasa por unos pocos expertos. Solo cuentan los que trabajan.
- **Atención:** crece con el contexto. En R7 son 4,2 × 10¹⁶ FLOPs, un 14 % del total.
- **Optimizador:** las iteraciones de Muon se cuentan. En R7 son 1,4 × 10¹⁶.

Nuestro programa de entrenamiento suma todas las partes y se niega a arrancar si el total supera el límite. R7 cuenta 2,935 × 10¹⁷: un 2 % de margen.

### Chinchilla: el reparto óptimo

En 2022, el estudio Chinchilla de DeepMind midió cómo repartir un presupuesto entre tamaño y datos. La regla práctica: unos 20 tokens por parámetro.

R5 leía solo 5 tokens por parámetro: era un modelo grande y poco entrenado. Las reglas de entonces limitaban los datos; al aclararse que se podían usar hasta 2 millones de filas (unos 2.000 millones de tokens), cambió el juego. Los mejores del leaderboard pasaron a modelos con menos parámetros activos que leen mucho más texto, y R7 hace lo mismo: 1.900 millones de tokens.

### Capacidad almacenada y trabajo por token

Si el cómputo depende de los parámetros que trabajan, la jugada es tener muchos parámetros guardados y usar pocos en cada token. R7 tiene 217 millones de parámetros en total, pero cada token solo activa 20,7 millones. Unos 85 millones están en tablas consultadas. Además hay expertos que esperan su turno. Todos ocupan memoria.

## Diseñar una receta empezando por el límite

![Con 20 millones de parámetros cabrían 2500 millones de tokens. Con 100 millones, 500 millones](img/coste.svg)

Despeja D en 6ND. Para N = 50 millones, el denominador es 300 millones de operaciones por token. Dividir 3 × 10¹⁷ por ese número da mil millones de tokens. Si reservas un 20 % del presupuesto para otras operaciones, quedan 800 millones. Esta reserva es una hipótesis de planificación.

<div class="laboratorio" data-lab="flops"></div>

### Por qué duplicar la ventana puede salir caro

En una cabeza causal, la primera consulta ve una posición, la segunda dos y así sucesivamente hasta T. En total hay T(T + 1)/2 pares permitidos. Al pasar de 1.000 a 2.000 posiciones pasamos de 500.500 a 2.001.000 pares por secuencia. Para leer el mismo número total de tokens necesitamos la mitad de secuencias. Por eso se cuadruplica aproximadamente el trabajo de comparar posiciones **por secuencia**, pero solo se duplica **por token**. El trabajo de las matrices del MLP por token permanece igual.

### Tres presupuestos independientes

Una tabla de un millón de filas por 48 columnas con dos bytes por elemento ocupa 96 MB decimales solo en pesos. Consultar una fila requiere leer 96 bytes de valores aunque la tabla entera quede en memoria. Si guardamos dos momentos de cuatro bytes por elemento para optimizarla añadimos 384 MB. Un diseño puede caber en FLOPs, quedarse sin memoria o tardar demasiado moviendo datos.

**Auditoría de R9.** Resta 2,393 de 2,954 en unidades de 10¹⁷. Quedan 0,561, aproximadamente el 19 % del total contado. Si hubiéramos agotado el presupuesto usando solo la aproximación habríamos excedido el límite al añadir el resto. Consulta la [receta y sus opciones](https://github.com/LManuXx/small-lm-on-a-budget/blob/main/golfo/r8/README.md) antes de extrapolar.

El estudio [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) explora modelos densos bajo distintos presupuestos. No proporciona una constante universal para decidir cuántos tokens necesita un experto que recibe una fracción variable del lote.
