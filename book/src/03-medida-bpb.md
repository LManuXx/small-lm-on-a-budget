# 3. Cómo se mide un modelo: pérdida y bits por byte

La nota de un modelo es cuánta información le falta para adivinar el texto real, medida en bits por byte (BPB). Cuanto más bajo, mejor.

### La sorpresa de un token

Si el modelo dio una probabilidad *p* al token que de verdad venía, su sorpresa es −log₂(*p*) bits:

| Probabilidad dada al token correcto | Sorpresa |
| --: | --: |
| 100 % | 0 bits |
| 50 % | 1 bit |
| 25 % | 2 bits |
| 1 % | 6,6 bits |

Un bit equivale a una pregunta de sí o no. Si el modelo acierta con un 25 %, le faltan dos preguntas de sí o no para dar con el token.

### Pérdida: la media de las sorpresas

La pérdida (*loss*) es la media de esas sorpresas sobre todos los tokens. En entrenamiento se usa el logaritmo natural, así que se mide en *nats* (1 nat = 1,44 bits), pero la idea es la misma. Este cálculo se llama entropía cruzada (*cross-entropy*). Entrenar consiste en bajar este número.

### Por qué bits por byte y no por token

La pérdida por token depende del tokenizador: un tokenizador que corta trozos más grandes tiene menos tokens, cada uno más difícil. Para comparar de forma justa se reparten los bits entre los bytes del texto:

```text
BPB = bits totales de sorpresa / bytes totales del texto
```

Ejemplo: un modelo que da un 25 % al token correcto gasta 2 bits por token. Si cada token tiene 4 bytes, son 0,5 bits por byte.

### La nota oficial: BPB ponderado

El examen tiene 600 documentos que nadie usa para entrenar, en cuatro lenguas. La nota combina las cuatro así:

```text
BPB ponderado = 0,40 · ES + 0,20 · CA + 0,20 · GL + 0,20 · EU
```

Referencias para situarse:

| Modelo | BPB ponderado |
| --- | --: |
| Baseline oficial (97,6 M parámetros, 500 M tokens) | 1,1688 |
| Nuestro R5 (enviado el 30-12-2026) | 1,0407 |
| Primero del leaderboard (30-12-2026) | 0,9393 |
| Salamandra 2B (modelo profesional, fuera de concurso) | 0,7574 |

### Validación interna frente a examen oficial

Durante el desarrollo usamos nuestra propia validación: las últimas filas del dataset, que nunca entrenamos. Es más rápida que el examen, pero no da exactamente la misma cifra. Sirve para comparar variantes entre sí; la nota que cuenta es la del examen oficial.

## Puntuar una secuencia sin perder las unidades

![La sorpresa cae rápidamente a bajas probabilidades y vale cero al llegar al cien por cien](img/bits.svg)

Imagina que los tres tokens observados tienen probabilidades 1/2, 1/4 y 1/8. Su producto es 1/64. Un logaritmo convierte esa multiplicación en suma. El signo menos permite contar en positivo los seis bits de sorpresa (1 + 2 + 3). Sumar también evita multiplicar miles de números pequeños hasta que el ordenador redondee a cero.

<div class="laboratorio" data-lab="bits"></div>

Si entre los tres tokens representan ocho bytes, obtenemos 6/8 = 0,75 BPB. La media por token son 2 bits. La **perplejidad** es 2 elevado a esa media, aquí 4. Una fuente que repartiera siempre la probabilidad por igual entre cuatro alternativas produciría esa misma sorpresa media. Nuestro ejemplo tiene probabilidades distintas y consigue el mismo valor.

### Dos promedios que contestan preguntas diferentes

Un texto breve cuesta 8 bits para 4 bytes, otro 12 bits para 12 bytes. Si eliges un documento al azar con igual probabilidad, su BPB esperado es (2 + 1)/2 = 1,5. Si eliges un byte al azar, la tasa conjunta es (8 + 12)/(4 + 12) = 1,25. El documento largo aporta tres veces más bytes. Especifica qué estás promediando antes de comparar programas.

### Qué puede esconder la cifra final

Una variante baja el BPB de castellano en 0,010 y sube el de euskera en 0,015. Mantiene las otras lenguas. El cambio oficial sería 0,4 × (−0,010) + 0,2 × 0,015 = −0,001. Mejora un mBPB aunque perjudica al euskera. Publicar las cuatro columnas permite descubrir este intercambio.

**Práctica inversa.** Si un programa devuelve 1,3863 nats por token y la muestra tiene 4 bytes por token, divide primero por ln(2) ≈ 0,6931. Obtienes unos 2 bits por token y después 0,5 BPB. Multiplicar por cuatro en el último paso daría unidades incorrectas.
