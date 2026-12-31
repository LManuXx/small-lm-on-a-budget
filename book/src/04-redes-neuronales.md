# 4. Redes neuronales y álgebra con ejemplos

Una red neuronal es una función con muchos números ajustables (los parámetros) que transforma una lista de números de entrada en otra de salida. Aprender es encontrar los valores de esos parámetros que hacen buenas predicciones.

### Vectores: el texto convertido en números

Un vector es una lista de números. Cada token se representa con un vector; en R5 eran 768 números por token y en R7 son 320. Esa lista es el «estado» del token: lo que el modelo sabe de él en ese momento.

Al principio cada vector solo dice qué token es. A medida que atraviesa la red, se va enriqueciendo con el contexto: «banco» acabará con un vector distinto si se habla de dinero o de un parque.

### Embeddings: el diccionario de vectores

Un embedding es una tabla con una fila por token: 16.384 filas, cada una con su vector. Para empezar, el modelo busca la fila del token. No hay cálculo, solo una consulta, por eso estas tablas apenas cuestan cómputo.

Esta idea de «tabla que se consulta» volverá en el capítulo 11: nuestras memorias de n-gramas son tablas parecidas, indexadas por grupos de tokens en vez de por un token.

### Capas lineales: la multiplicación de matrices

Una matriz es una tabla de números. Multiplicar un vector por una matriz produce otro vector en el que cada número es una suma ponderada de los de entrada. Es la operación básica de toda red neuronal, y la que consume casi todo el cómputo.

Una matriz de 320 × 1.280 tiene 409.600 parámetros. Aplicarla a un token cuesta unas 2 operaciones por parámetro: una multiplicación y una suma.

### Activaciones: la parte no lineal

Si la red solo multiplicara matrices, todo el conjunto equivaldría a una sola matriz, y no podría aprender cosas complejas. Por eso, entre multiplicaciones, se aplica una función de activación a cada número.

- **ReLU:** deja los positivos y pone a cero los negativos.
- **ReLU²:** como ReLU, pero elevado al cuadrado. Es la que usaba R5.
- **xIELU:** una variante con parámetros que se aprenden. La usamos desde R6 (capítulo 10).

### De vector a probabilidades: la softmax

Al final, el modelo produce un número por cada uno de los 16.384 tokens: los *logits*. La función softmax los convierte en probabilidades que suman 100 %: eleva *e* a cada logit y divide por la suma. Un logit alto da mucha probabilidad; uno bajo, casi ninguna.

## Una neurona que puedes calcular en papel

Supón que hemos representado un contexto con x = (2, −1). Una neurona tiene dos pesos (3, 4) y un desplazamiento fijo durante esta predicción, llamado **sesgo**, de −1. Primero hace el producto escalar, 2 × 3 + (−1) × 4 = 2. Suma el sesgo y obtiene 1. ReLU deja pasar ese 1. Otra neurona con pesos (0, 2) y sesgo 0 obtiene −2 y devuelve 0. Juntas construyen el vector (1, 0).

En una matriz agrupamos los pesos de cada neurona en una fila. Dos neuronas que reciben dos entradas requieren cuatro pesos y, si los usamos, dos sesgos. Con una entrada por columna escribimos y = Wx + b. En código es habitual ordenar los ejemplos por filas y calcular X por la transpuesta de W. Transponer intercambia filas y columnas y permite aplicar la misma operación a todo el lote.

**Por qué importa el orden.** ReLU(2 − 3) vale 0. ReLU(2) − ReLU(3) vale −1. La activación cambia qué combinaciones se conservan. Si eliminamos las activaciones, dos matrices consecutivas A y B se pueden sustituir por su producto BA. El sesgo solo añade otro desplazamiento.

### De los logits a una decisión

Usa dos logits, ln(3) y 0. Sus exponenciales son 3 y 1. Dividir cada una por 4 da 75 % y 25 %. Sumar 100 a ambos multiplica numerador y denominador por el mismo factor, que se cancela. Para evitar desbordamiento se resta el máximo antes de tomar exponenciales. Al menos una exponencial valdrá 1 y ninguna será mayor.

<div class="laboratorio" data-lab="softmax"></div>

**Predice antes de mover el control.** Si duplicas la diferencia de logits, ¿se duplica la probabilidad? Lo que pasa de 3 a 9 es la razón entre probabilidades. La primera probabilidad pasa de 3/4 a 9/10. Esta distinción reaparece al ajustar la [temperatura de generación](17-generacion.md).
