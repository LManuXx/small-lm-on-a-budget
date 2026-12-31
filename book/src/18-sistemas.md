# 18. Inferencia, memoria y velocidad

Una tarjeta gráfica puede multiplicar matrices rápidamente y aun así dejarte esperando. Para diagnosticar el problema separa el tiempo dedicado a procesar la pregunta del tiempo dedicado a escribir la respuesta.

## Dos fases con perfiles distintos

Durante el **prefill** conocemos todas las posiciones de la pregunta y podemos procesarlas en paralelo con máscara causal. Durante la **decodificación** hay que elegir la próxima pieza antes de preparar la que sigue. Mide la latencia hasta el primer token y los milisegundos por token posterior. Un promedio global puede ocultar un arranque lento.

En un Transformer causal convencional, añadir un token no modifica las claves y valores anteriores. Una caché KV los conserva por capa. En cada paso calculamos la consulta nueva, leemos las claves y valores acumulados y añadimos los recién calculados. En R9 habría que conservar además la historia necesaria para el puntero, los n-gramas y las convoluciones. El cálculo siguiente estima solo KV en un servidor hipotético.

## Hacer el cálculo antes de reservar una GPU

Multiplica 2 (clave y valor) por capas, secuencias simultáneas, tokens retenidos, cabezas KV, dimensiones por cabeza y bytes por elemento. Con las dimensiones de R9, una secuencia y dos bytes por elemento obtenemos 2 × 16 × 1 × 1.000 × 2 × 64 × 2 = 8.192.000 bytes. Al dividir por 1.048.576 resultan 7,8125 MiB. Si cada una de las seis consultas tuviera su propio grupo KV, serían 23,4375 MiB.

<div class="laboratorio" data-lab="kv"></div>

[GQA, de Ainslie y colaboradores](https://arxiv.org/abs/2305.13245), estudia cómo compartir claves y valores entre grupos de consultas. El ahorro anterior es exacto para los tensores descritos. El tiempo puede mejorar menos si dominan otras operaciones. Aparte quedan los pesos, los búferes temporales y la memoria reservada por el entorno.

## Qué consigue FlashAttention

En una implementación directa se escribe una matriz de puntuaciones y después se vuelve a leer para normalizar. [FlashAttention](https://arxiv.org/abs/2205.14135) organiza las operaciones en bloques que caben en memoria rápida. Conserva por fila un máximo y las sumas necesarias para combinar bloques.

Imagina dos grupos de logits [0, 0] y [ln(2)]. El primer grupo tiene máximo cero y denominador local 2. El segundo tiene máximo ln(2) y denominador local 1. Para usar el máximo global, multiplica la primera suma por exp(0 − ln(2)) = 1/2. La suma final es 2, con pesos 1/4, 1/4 y 1/2. Al aplicar la misma corrección a los valores ponderados recuperamos la atención completa salvo redondeo. La ventaja procede de mover menos datos. El número de parejas que hay que comparar sigue creciendo cuadráticamente en atención densa.

## Práctica de medición

Fija dispositivo, precisión, longitud, lote y número de tokens producidos. Haz varias ejecuciones de calentamiento. Sincroniza la GPU al comenzar y terminar cada medición porque el lanzamiento de trabajo puede ser asíncrono. Publica mediana, percentil 95 y memoria máxima. Repite con otro lote y comprueba que las predicciones coinciden dentro de tolerancia.

**Diagnóstico.** Si duplicar el lote aumenta los tokens por segundo pero cada usuario espera más, la capacidad total ha mejorado mientras empeora la latencia individual. Elige la métrica antes de optimizar.
