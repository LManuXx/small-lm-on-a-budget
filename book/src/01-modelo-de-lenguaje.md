# 1. Qué es un modelo de lenguaje

Un modelo de lenguaje es un programa que, dado un texto, calcula la probabilidad de cada posible continuación. Todo lo demás (chatear, traducir, resumir) sale de repetir esa única operación.

### Predecir la siguiente pieza

Imagina el texto «El perro ladra al». Un modelo no elige una palabra: reparte probabilidad entre todas las que conoce. Por ejemplo, «cartero» 18 %, «gato» 12 %, «vecino» 9 %, y un poco para miles de opciones más. Los porcentajes siempre suman 100 %.

Para escribir un texto largo, el modelo elige una pieza, la añade al final y vuelve a predecir. Esto se llama generación autorregresiva: cada paso usa todo lo escrito antes.

### Por qué esto basta para «entender»

Para predecir bien hay que saber muchas cosas. Para continuar «La capital de Francia es» hace falta geografía; para continuar una frase en euskera hace falta gramática vasca; para cerrar un paréntesis hace falta recordar que se abrió. Un modelo que predice muy bien ha tenido que aprender, de forma implícita, todo eso.

Por eso la medida de calidad de un modelo de lenguaje es sencilla: cuánta probabilidad dio al texto real. Un buen modelo se sorprende poco con textos que no ha visto.

### Qué significa «grande» en LLM

LLM son las siglas de *Large Language Model*. «Grande» se refiere a dos cosas:

- **Parámetros:** los números internos que el modelo ajusta al aprender. GPT-3 tenía 175.000 millones; nuestros modelos tienen entre 20 y 220 millones.
- **Datos:** el texto con el que aprende. Los modelos comerciales leen billones de palabras; nosotros, entre 500 y 1.900 millones de tokens.

Nuestros modelos son pequeños a propósito: la competición pone un límite estricto de cálculo, y el reto es sacar el máximo de ese límite.

### Dos fases: entrenar y usar

1. **Entrenamiento:** el modelo lee el texto, predice cada pieza, compara con la real y corrige sus parámetros un poco. Repite esto millones de veces. Es la parte cara.
2. **Inferencia:** el modelo ya entrenado solo predice. En la competición, la inferencia es el examen: medimos cuánta probabilidad da a textos que nunca vio.
