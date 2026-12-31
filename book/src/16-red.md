# 16. Entrena una red y comprueba su gradiente

El capítulo anterior dedicaba una fila independiente a cada contexto. Vamos a compartir un peso entre contextos y a entrenarlo a partir de errores. Verás exactamente qué hace una biblioteca de diferenciación automática en un caso pequeño.

## Dos entradas y un objetivo binario

Imagina un corpus ficticio de horarios. Solo admitimos dos finales, «llega» y «sale». Codificamos una pista de llegada con x = 1 y una pista de salida con x = −1. La etiqueta y vale 1 para «llega» y 0 para «sale». En cada grupo hay tres ejemplos que siguen la pista y uno que la contradice. Por tanto, ni siquiera la mejor predicción puede eliminar toda la sorpresa.

Calculamos z = wx + b y p = 1/(1 + exp(−z)). Esta última función es la **sigmoide**. Equivale a tomar la primera probabilidad de una softmax con puntuaciones (z, 0). Cuando w y b son cero, ambas clases reciben un 50 %.

![La sigmoide sube desde casi cero hasta casi uno y pasa por un medio en cero](img/sigmoide.svg)

## Derivar la actualización

Si y = 1 el coste es −ln(p). Si y = 0 el coste es −ln(1 − p). Podemos escribir ambas situaciones juntas como −y ln(p) − (1 − y) ln(1 − p). El primer término desaparece para la clase cero y el segundo para la clase uno.

La derivada de la sigmoide respecto a z es p(1 − p). Al multiplicarla por la derivada de la pérdida respecto a p, los denominadores se cancelan y queda p − y. Como la pendiente de z respecto a w es x, cada ejemplo aporta (p − y)x al gradiente de w. El sesgo recibe p − y.

En el primer paso, un ejemplo x = 1, y = 1 aporta −0,5 al peso. Otro con x = −1, y = 0 aporta también −0,5. Los dos favorecen aumentar w aunque sus etiquetas sean distintas. Las dos excepciones empujan al revés. En promedio el gradiente inicial del peso es −0,25.

```python
{{#include ejemplos/red.py}}
```

[Descarga red.py](ejemplos/red.py) y ejecútalo con `python3 red.py`. La pérdida baja desde ln(2) ≈ 0,693 hasta unos 0,562 nats. El peso se aproxima a ln(3) ≈ 1,099 y el sesgo queda en cero por simetría. La probabilidad final para x = 1 se aproxima a 0,75.

## Cómo saber si el programa aprende por la razón correcta

La diferencia central evalúa la pérdida a un lado y al otro del peso. Es independiente de la expresión que programamos para su derivada. Cambia deliberadamente el signo del gradiente e identifica qué comprobación falla. Luego restaura el programa. Una prueba hecha solo en el mínimo sería débil porque tanto el gradiente correcto como su opuesto valdrían casi cero.

**Reto.** Sustituye todas las entradas x por cero. ¿Qué peso puede seguir aprendiendo? El gradiente de w se anula porque siempre multiplica por cero. El sesgo puede aprender la frecuencia global, que aquí ya es 1/2. Si añades ejemplos positivos, el sesgo aumenta. Ningún ajuste permite distinguir dos contextos que codificaste igual.

En una cabeza de vocabulario cada logit recibe una versión de p − y, con y igual a uno para el token observado y cero para los demás. Esa diferencia viaja hacia atrás a través de matrices, atajos y atención. El principio que acabas de comprobar sigue siendo el mismo.
