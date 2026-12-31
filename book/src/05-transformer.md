# 5. El Transformer por dentro

El Transformer es la arquitectura de casi todos los LLM actuales, incluidos los nuestros. Es una pila de bloques iguales: cada bloque deja que los tokens se miren entre sí (atención) y luego procesa cada token por separado (MLP).

### El recorrido completo

1. **Embedding:** cada token se convierte en su vector.
2. **Bloques:** el vector atraviesa N bloques (12 en R5, 14 en R7). Cada uno añade información.
3. **Cabeza de salida:** el vector final se multiplica por una matriz que da un logit por token del vocabulario.
4. **Softmax:** los logits se convierten en probabilidades.

![Esquema de un Transformer: tokens, embedding, bloques de atención y MLP, cabeza de salida y softmax](img/transformer.svg)

En el bloque básico la atención comunica posiciones y el MLP trabaja en cada una por separado. R9 incorpora otras vías de comunicación, como convoluciones y memoria de secuencias.

### Atención: cómo un token mira a los anteriores

La atención es el mecanismo que permite usar el contexto. Funciona como una búsqueda en una biblioteca:

- Cada token emite una **consulta** (*query*, Q): «qué busco».
- Cada token anterior ofrece una **clave** (*key*, K): «qué contengo», y un **valor** (*value*, V): «qué aporto si me eligen».
- Se compara la consulta con cada clave. Las que encajan mejor reciben más peso, y el token recibe la mezcla ponderada de sus valores.

Ejemplo: en «María dejó las llaves en la mesa y luego ella…», la consulta de «ella» encaja con la clave de «María» y recoge su información.

### Cabezas: varias búsquedas a la vez

La atención se divide en cabezas (*heads*), cada una con sus propias consultas y claves. Una puede seguir la gramática, otra los nombres propios y otra la palabra anterior. R5 tenía 12 cabezas de 64 dimensiones.

Una variante ahorra cómputo: GQA (*Grouped Query Attention*). Varias cabezas de consulta comparten las mismas claves y valores. R7 tiene 4 cabezas de consulta y 2 de clave y valor.

### Causalidad: no mirar el futuro

Al predecir el token 10, el modelo solo puede ver los tokens 1 a 9. Si viera el 10, aprendería a copiarlo y no a predecirlo. Esto se garantiza con una máscara causal que prohíbe mirar hacia delante. Todas nuestras mejoras se comprueban contra esta regla.

### Posición: RoPE

La atención por sí sola no sabe en qué orden van los tokens. RoPE (*Rotary Position Embedding*) gira los vectores de consulta y clave un ángulo que depende de la posición. Así, la comparación entre dos tokens depende de la distancia que los separa.

### MLP: pensar sobre cada token

Tras la atención, cada token pasa por un MLP (*multilayer perceptron*): una matriz que ensancha el vector (por ejemplo, de 320 a 1.280 en un bloque denso ilustrativo), una activación y otra matriz que lo devuelve a su tamaño. Aquí se guarda gran parte del conocimiento del modelo, como datos o patrones frecuentes.

### Dos detalles que lo hacen estable

- **Conexión residual:** cada bloque no sustituye el vector, le suma una corrección. El vector es como un documento compartido al que cada bloque añade notas. El atajo facilita que el gradiente llegue a las primeras capas.
- **Normalización (RMSNorm):** antes de cada parte se reescala el vector para que su media cuadrática (raíz de la media de cuadrados) sea 1. Evita que los números crezcan sin control.

### Contexto

El contexto es cuántos tokens anteriores puede ver el modelo. En la competición está fijado en 1.000 tokens, tanto para entrenar como para el examen. El coste de la atención crece con el contexto, así que este límite también fija cuánto cómputo se lleva.

## Resolver una cabeza de atención a mano

En la posición de «ella» supón que ya calculaste tres puntuaciones de compatibilidad. La fórmula habitual es el producto escalar de la consulta y cada clave dividido por la raíz del ancho de la cabeza. Si las coordenadas fueran independientes, centradas y de varianza uno, sumar 64 productos daría varianza 64. Dividir por 8 devuelve la varianza a uno y evita que la softmax se vuelva demasiado extrema solo por usar vectores largos.

| Posición visible | Puntuación ya escalada | Exponencial | Peso | Valor que transporta |
|---|---:|---:|---:|---|
| María | ln(2) | 2 | 1/2 | (2, 0) |
| llegó | 0 | 1 | 1/4 | (0, 4) |
| ella | 0 | 1 | 1/4 | (0, 0) |

La salida es (1, 1). «Llegó» tiene la mitad del peso de «María», pero aporta una unidad a la segunda coordenada, tanto como «María» aporta a la primera. Las claves sirven para elegir y los valores determinan el contenido. Un mapa de pesos por sí solo resulta insuficiente para explicar una respuesta.

### Dos restricciones simultáneas

![Matriz triangular con dos bloques. Luna puede leer EOS y luna, pero no sol ni roja](img/mascara.svg)

Lee una fila horizontal. Al procesar «luna» intentamos predecir «roja». El modelo puede mirar «luna» porque ya la recibió como entrada. Las columnas prohibidas reciben puntuación menos infinito **antes** de normalizar. Así su exponencial vale cero. Si anuláramos pesos después de la softmax sin recalcular el total, parte de la masa desaparecería y el denominador aún dependería del futuro.

### Seguir las dimensiones

En R9 un estado tiene 448 coordenadas. Las consultas ocupan 384, repartidas en seis grupos de 64. Claves y valores tienen dos grupos de 64 cada uno. Tres consultas comparten cada grupo de claves y valores. Concatenamos las seis salidas y proyectamos de 384 a 448 antes de sumar el atajo.

![La rama entrega una corrección con el mismo ancho que la entrada](img/residual.svg)

**Práctica.** En el dibujo, la raíz de la media de cuadrados de la entrada es √12,5. Dividir (3, 4) por esa cantidad da aproximadamente (0,85, 1,13). Comprueba que sus cuadrados promedian uno. En RMSNorm se añade una constante pequeña dentro de la raíz para poder procesar también un vector de ceros y puede aprenderse una escala por coordenada.

### Laboratorio de causalidad con Python

[Descarga atencion.py](ejemplos/atencion.py). Cada índice de documento identifica un tramo distinto. El vector cero ocupa el lugar de EOS. Usamos el propio vector de cada posición como consulta, clave y valor para aislar el efecto de la máscara.

```python
{{#include ejemplos/atencion.py}}
```

Antes de mirar la salida, anticipa la primera fila de cada documento. Solo tiene una clave disponible y su peso será uno. Después cambia `range(i+1)` por `range(len(vectores))`. Fallará la primera comprobación porque el futuro ya puede influir en el pasado. Restaura el límite y quita el filtro por documento para provocar el segundo fallo. Entender qué mutación detecta cada prueba ayuda a valorar su cobertura.
