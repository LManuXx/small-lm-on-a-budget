# 5. El Transformer por dentro

El Transformer es la arquitectura de casi todos los LLM actuales, incluidos los nuestros. Es una pila de bloques iguales: cada bloque deja que los tokens se miren entre sí (atención) y luego procesa cada token por separado (MLP).

### El recorrido completo

1. **Embedding:** cada token se convierte en su vector.
2. **Bloques:** el vector atraviesa N bloques (12 en R5, 14 en R7). Cada uno añade información.
3. **Cabeza de salida:** el vector final se multiplica por una matriz que da un logit por token del vocabulario.
4. **Softmax:** los logits se convierten en probabilidades.

![Esquema de un Transformer: tokens, embedding, bloques de atención y MLP, cabeza de salida y softmax](img/transformer.svg)

La atención es la única parte en la que un token ve a los demás; todo lo demás trabaja token a token.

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

Tras la atención, cada token pasa por un MLP (*multilayer perceptron*): una matriz que ensancha el vector (de 320 a 1.280 en R7), una activación y otra matriz que lo devuelve a su tamaño. Aquí se guarda gran parte del conocimiento del modelo, como datos o patrones frecuentes.

### Dos detalles que lo hacen estable

- **Conexión residual:** cada bloque no sustituye el vector, le suma una corrección. El vector es como un documento compartido al que cada bloque añade notas. Sin esto, las redes profundas no aprenden.
- **Normalización (RMSNorm):** antes de cada parte se reescala el vector para que su tamaño medio sea 1. Evita que los números crezcan sin control.

### Contexto

El contexto es cuántos tokens anteriores puede ver el modelo. En la competición está fijado en 1.000 tokens, tanto para entrenar como para el examen. El coste de la atención crece con el contexto, así que este límite también fija cuánto cómputo se lleva.
