# 1. Qué es un modelo de lenguaje

Un modelo de lenguaje es un programa que, dado un texto, calcula la probabilidad de cada posible continuación. En un modelo autorregresivo, repetir esa operación permite producir texto. Para seguir instrucciones suele hacer falta entrenamiento adicional.

### Predecir la siguiente pieza

Imagina el texto «El perro ladra al». Un modelo no elige una palabra: reparte probabilidad entre todas las que conoce. Por ejemplo, «cartero» 18 %, «gato» 12 %, «vecino» 9 %, y un poco para miles de opciones más. Los porcentajes siempre suman 100 %.

Para escribir un texto largo, el modelo elige una pieza, la añade al final y vuelve a predecir. Esto se llama generación autorregresiva: cada paso usa todo lo escrito antes.

### Qué puede aprender al predecir

Para predecir bien hay que saber muchas cosas. Para continuar «La capital de Francia es» hace falta geografía; para continuar una frase en euskera hace falta gramática vasca; para cerrar un paréntesis hace falta recordar que se abrió. También puede acertar de memoria y fallar si reformulamos la pregunta.

Por eso la medida de calidad de un modelo de lenguaje es sencilla: cuánta probabilidad dio al texto real. Un buen modelo se sorprende poco con textos que no ha visto.

### Qué significa «grande» en LLM

LLM son las siglas de *Large Language Model*. «Grande» se refiere a dos cosas:

- **Parámetros:** los números internos que el modelo ajusta al aprender. GPT-3 tenía 175.000 millones; nuestros modelos tienen hasta 633,3 millones en total en R9, de los que unos 53,2 millones están activos por token según nuestra contabilidad.
- **Datos:** el texto con el que aprende. Los modelos comerciales leen billones de palabras; nosotros, entre 500 y 1.900 millones de tokens.

Nuestros modelos son pequeños a propósito: la competición pone un límite estricto de cálculo, y el reto es sacar el máximo de ese límite.

### Dos fases: entrenar y usar

1. **Entrenamiento:** el modelo lee el texto, predice cada pieza, compara con la real y corrige sus parámetros un poco. En R9 hubo 7.812 actualizaciones. Es la parte cara.
2. **Inferencia:** el modelo ya entrenado solo predice. En la competición, la inferencia es el examen: medimos cuánta probabilidad da a textos que nunca vio.

## Del porcentaje a una frase completa

Escribe «El tren» en una ficha. Detrás dibuja dos caminos. En nuestro ejemplo, el modelo asigna 0,6 a «llega» y 0,4 a «sale». Después de «llega» reparte la probabilidad entre «hoy» (0,5) y «mañana» (0,5). Después de «sale» ofrece «hoy» (0,9) y «mañana» (0,1). Hemos reducido el diccionario para que podamos enumerar **todos** los finales.

| Final | Producto de decisiones | Probabilidad |
|---|---|---:|
| llega hoy | 0,6 × 0,5 | 0,30 |
| llega mañana | 0,6 × 0,5 | 0,30 |
| sale hoy | 0,4 × 0,9 | 0,36 |
| sale mañana | 0,4 × 0,1 | 0,04 |

![Los cuatro caminos terminan con probabilidades de 30, 30, 36 y 4 por ciento](img/caminos.svg)

Multiplicamos porque el segundo porcentaje se aplica solo al grupo que tomó el primer camino. De cien viajes simulados esperamos que unos cuarenta pasen por «sale» y que treinta y seis de esos cuarenta terminen en «hoy». Las cuatro probabilidades suman uno. A esta descomposición se la llama **regla de la cadena**. La barra en P(hoy | sale) se lee «dado que vimos sale».

La estrategia de elegir siempre la opción más probable en el paso actual se llama *greedy*. Aquí empieza por «llega» y pierde el mejor final completo. Enumerar todas las posibilidades funciona con dos opciones y dos pasos. Con diez opciones por paso y veinte pasos ya habría 10²⁰ caminos.

### Una pregunta que el modelo no puede resolver

Si el tren se ha cancelado hace cinco minutos y el modelo carece de información actual, incluso una continuación con probabilidad 0,99 puede ser falsa. Distingue la probabilidad de unas palabras de la probabilidad de que el hecho ocurra. El [capítulo de recuperación](20-rag.md) añade una fuente consultable.

**Comprueba tu intuición.** Sabiendo solo que la frase termina en «hoy», ¿qué fracción de esas frases contiene «sale»?

<details><summary>Reconstruir el grupo de referencia</summary>

Hay 30 + 36 = 66 finales con «hoy» por cada cien, en promedio. De ellos, 36 dicen «sale». La respuesta es 36/66 ≈ 54,5 %. Usar el 90 % invertiría la condición de la pregunta.

</details>
