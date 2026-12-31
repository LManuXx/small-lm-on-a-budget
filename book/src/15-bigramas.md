# 15. Tu primer modelo de lenguaje sin GPU

¿Cuánto puede aprender un predictor que solo recuerda la última palabra? Vamos a entrenarlo con seis frases en menos de un segundo. Necesitas Python 3 y un archivo de texto. Puedes ejecutar el bloque entero o [descargar el programa](ejemplos/bigramas.py). En los siguientes laboratorios seguimos usando la biblioteca estándar.

## El contrato del experimento

Usaremos espacios para separar palabras y dos marcas para delimitar cada frase. Esto hace visible el aprendizaje y evita depender del tokenizador de MiniGolfo. Las únicas palabras posibles pertenecen a un vocabulario que fijamos de antemano. Si quisiéramos aceptar texto libre habría que reservar una pieza para palabras desconocidas o pasar a unidades más pequeñas.

Observa las cuatro frases de trenes del programa. Tres acaban en «llega». La estimación directa de P(llega | tren) es 3/4. Para «sale» es 1/4. ¿Qué probabilidad tendría «tren» después de «tren»? Cero. Un solo caso imprevisto haría infinita la pérdida del documento entero.

## Añadir observaciones imaginarias

Reservamos una cuenta para cada posible continuación, incluso las que ya han aparecido. Esta técnica se llama *suavizado de Laplace*. Con seis posibles salidas, el denominador para «tren» pasa de 4 a 10. Ahora «llega» recibe 4/10, «sale» recibe 2/10 y las cuatro opciones restantes reciben 1/10 cada una.

![Después de tren, llega obtiene cuatro de diez cuentas y sale dos](img/bigramas.svg)

```python
{{#include ejemplos/bigramas.py}}
```

Guarda el archivo y ejecuta `python3 bigramas.py`. Verás 0,4 para «llega» después de «tren». La prueba de suma recorre también contextos finales. La marca de inicio funciona como contexto y nunca se ofrece como salida. Evitamos contar una transición artificial entre dos documentos.

## Qué está midiendo el programa

En «el tren sale» puntuamos cuatro decisiones, incluida la de terminar. La primera utiliza la marca inicial. La segunda recibe «el», sin acceso a las demás palabras. La última recibe «sale». Acumulamos bits y dividimos por cuatro. La unidad son bits por predicción en este vocabulario. Para calcular BPB tendríamos que definir el texto exacto cuyos bytes contamos, el tratamiento de los espacios y de los límites. Por eso no ponemos este resultado en la tabla de R9.

### Una limitación que puedes demostrar

Prueba «el tren llega» y «el barco llega». ¿Podría el modelo aprovechar una pista situada antes de «el» para elegir el vehículo? La clave de la tabla es siempre «el». Aunque repitas mil veces cada contexto completo, la tabla seguirá mezclando ambos casos. En un trigrama la clave contendría las dos últimas piezas. Con un vocabulario de V símbolos pasaríamos de V posibles contextos de una pieza a V² parejas. Una tabla dispersa guarda solo las observadas, pero las parejas raras siguen teniendo pocos ejemplos.

### Práctica con solución

Cambia una copia de «el tren llega» por «el tren sale». Escribe tu predicción antes de ejecutar.

<details><summary>Comprobar el resultado</summary>

El contexto «tren» conserva cuatro observaciones y cada verbo aparece dos veces. Ambos reciben (2 + 1)/(4 + 6) = 0,3. La pérdida de «el tren sale» baja en la predicción del verbo. Revisa también la probabilidad del final tras «sale», cuya fila ha ganado una observación. En un modelo de secuencias un ejemplo actualiza varias filas.

</details>

Como ampliación, cambia el suavizado a 0,1. El modelo confiará más en las cuentas observadas. Evalúa tanto frases frecuentes como parejas inéditas antes de decidir si eso es deseable.
