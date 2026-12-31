# 2. Tokens y tokenizador

Un modelo no lee letras ni palabras: lee tokens, que son trozos de texto de tamaño variable. El tokenizador es la pieza que corta el texto en tokens y les asigna un número.

### Por qué trozos y no palabras

- **Letras sueltas:** el texto sería muy largo y el modelo tendría que aprender a formar cada palabra desde cero.
- **Palabras completas:** haría falta un vocabulario enorme, y cualquier palabra nueva (un nombre, una errata) sería desconocida.
- **Trozos:** las palabras frecuentes son un token entero, y las raras se forman con varios trozos. Es el punto medio.

Por ejemplo, «cantaremos» podría quedar como «cant» + «aremos», y una palabra frecuente como «que» sería un solo token.

### Cómo se construye: BPE

Nuestro tokenizador usa BPE (*Byte Pair Encoding*). Empieza con los 256 bytes posibles y repite una regla: busca la pareja de piezas que más aparece junta en un texto de muestra y la fusiona en una pieza nueva. Se detiene al llegar al tamaño de vocabulario deseado.

Como parte de bytes, puede representar cualquier texto, incluidos emojis o alfabetos raros. Nunca hay palabras «desconocidas».

### El tokenizador de la competición

Todos usamos el mismo, `spanislm-16k-baseline`, con 16.384 tokens. Es obligatorio y se copia byte a byte en cada modelo entregado. Algunos tokens son especiales:

| Token | Número | Para qué sirve |
| --- | --- | --- |
| `<bos>` | 0 | Inicio de secuencia (en estos datos no aparece) |
| `<eos>` | 1 | Fin de documento. En los datos separa un documento del siguiente |

El `<eos>` es importante en nuestra historia: marca dónde termina un documento y empieza otro sin relación. Varias de nuestras mejoras consisten en no dejar que el modelo mire a través de ese límite.

### Bytes por token

Cada token equivale, de media, a unos 4 bytes de texto, pero depende de la lengua. Lo medimos en nuestros datos:

| Lengua | Bytes por token |
| --- | --: |
| Castellano | 4,16 |
| Gallego | 4,02 |
| Catalán | 3,88 |
| Euskera | 3,62 |

El euskera se corta en más trozos: es una lengua aglutinante (une muchos sufijos a cada palabra). Para separar el efecto de la morfología del de la selección de datos necesitaríamos comparar tokenizadores.

## Taller de segmentación

Llama *corpus* al conjunto de textos con el que aprendemos. Usa este corpus de juguete de cinco palabras independientes, sin espacios entre piezas de una misma palabra. Hay tres copias de «mar» y dos de «mas». Al inicio contamos cinco apariciones de la pareja m+a, tres de a+r y dos de a+s. Al fusionar m+a, esas cinco parejas desaparecen. Volvemos a contar y ahora ganan ma+r con tres.

![De letras a ma y después a mar. En mas la segunda fusión no se aplica](img/bpe.svg)

Antes había 15 piezas. Tras la primera fusión quedan 10 y tras la segunda quedan 7. El coste es que necesitamos dos entradas nuevas en el vocabulario. Aplicar las reglas aprendidas a «masa» produce [ma, s, a]. Durante la inferencia usamos el orden aprendido de fusiones. Si volviéramos a aprenderlo para cada frase, un mismo identificador podría acabar representando cosas diferentes.

### Carácter, byte e identificador

Una pantalla muestra «ñ» como una letra. En UTF-8 su forma precompuesta ocupa dos bytes. También puede escribirse como una n y una tilde combinante, que juntas ocupan tres. Para ver la diferencia ejecuta esto en Python 3.

```python
import unicodedata
for forma in ("NFC", "NFD"):
    texto = unicodedata.normalize(forma, "año")
    print(forma, len(texto), list(texto.encode("utf-8")))
# NFC 3 [97, 195, 177, 111]
# NFD 4 [97, 110, 204, 131, 111]
```

El identificador 195 en una tabla de tokens no tiene por qué representar el byte 195. La tabla asigna sus propios índices. Dos índices consecutivos tampoco implican significados cercanos. Por eso aprendemos un vector para cada fila.

**Ejercicio.** Un documento de 3.620 bytes ocuparía unos 1.000 tokens a 3,62 bytes por token y 870 a 4,16. ¿Qué ocurre si el documento real incluye muchas cifras? Estas medias sirven para planificar. Antes de decidir si cabe en la ventana, tokeniza el texto exacto, incluidos espacios y marcas especiales. Registra la distribución de longitudes por lengua, porque la media oculta los documentos que se recortan.
