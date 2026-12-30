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

### Tokens por byte

Cada token equivale, de media, a unos 4 bytes de texto, pero depende de la lengua. Lo medimos en nuestros datos:

| Lengua | Bytes por token |
| --- | --: |
| Castellano | 4,16 |
| Gallego | 4,02 |
| Catalán | 3,88 |
| Euskera | 3,62 |

El euskera se corta en más trozos: es una lengua aglutinante (une muchos sufijos a cada palabra) y probablemente tuvo menos peso al construir el tokenizador. Es, además, la lengua más difícil para todos los modelos de la competición.
