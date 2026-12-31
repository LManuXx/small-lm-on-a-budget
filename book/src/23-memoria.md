# 23. Seminario de memoria. ¿Qué debería guardar una tabla?

Completa «Boletín Oficial del…» y después «El ayuntamiento que había recibido las alegaciones decidió…». En la primera tarea una secuencia local puede ser muy informativa. En la segunda probablemente necesitas entender una relación más larga. Si el modelo reconstruye la primera frase en muchas capas, quizá una consulta directa deje capacidad disponible para la segunda.

## La propuesta de Engram

[Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372) (Cheng y colaboradores, 2026) estudia cómo repartir capacidad entre cálculos que se activan según el contexto y memoria que se consulta mediante patrones de tokens. Los expertos seleccionan una función que procesa el estado actual. Una tabla de n-gramas determina la dirección de lectura a partir de los identificadores recientes. Una puerta que sí observa el contexto puede regular cuánto se incorpora de esa lectura.

Los autores estudian configuraciones que mantienen comparables los parámetros y el cómputo, y encuentran una curva en U al redistribuir capacidad. Dedicar muy poco a memoria obliga a reconstruir patrones. Dedicar demasiado reduce el espacio para transformaciones aprendidas. En una comparación a escala de 27.000 millones de parámetros informan de mejoras también en pruebas de razonamiento. Esa observación motiva estudiar qué trabajo se libera en las primeras capas. Un aumento de BPB o una mejora en MiniGolfo requieren medición propia.

## Un ejemplo de interferencia

Usa una tabla de cinco filas y la regla didáctica fila = (3a + b) módulo 5. El módulo es el resto de dividir por cinco. Los pares (1, 2) y (2, 4) devuelven 0. Si uno empuja la primera coordenada de esa fila hacia 1 y otro hacia −1, el entrenamiento recibe señales opuestas sobre un único parámetro. La frecuencia relativa decide cuál domina.

Con siete filas, esos dos pares dan 5 y 3. Hemos separado ese conflicto particular. Tendremos otros si hay más claves distintas que filas. Para M claves independientes repartidas uniformemente sobre H filas, una fila concreta queda vacía con probabilidad (1 − 1/H) elevada a M. Así esperamos H × [1 − (1 − 1/H)ᴹ] filas ocupadas. Con cinco claves y cinco filas son unas 3,36. Una tabla con tantas filas como claves puede seguir teniendo bastantes colisiones.

<div class="laboratorio" data-lab="hash"></div>

## Qué tenemos y qué falta probar

R9 ya consulta ocho tablas y tiene puertas y proyecciones por capa. Ampliar una tabla prueba una parte de la hipótesis. Reproducir Engram exigiría documentar además cómo se forman las claves, cómo se filtra la lectura y dónde se introduce en la red. El acceso a una dirección conocida permite preparar lecturas con antelación, aunque una GPU pequeña puede sufrir por el tráfico de memoria.

| Variante propuesta | Qué se mantiene | Qué pregunta contesta |
|---|---|---|
| Duplicar filas de una sola tabla | Ancho 48 y resto del modelo | ¿Compensa comprar memoria adicional? |
| Duplicar filas y reducir ancho a 24 | Número aproximado de parámetros de esa tabla | ¿Conviene separar patrones a costa de representar menos rasgos? |
| Mismo tamaño con otra función de dispersión | Número de filas y ancho | ¿Dependemos de colisiones afortunadas? |

**Criterio de interpretación.** Registra claves distintas por fila y también cuántas consultas reciben las filas conflictivas. Cien colisiones entre palabras raras podrían importar menos que una que afecte a un prefijo muy frecuente. Si la ocupación mejora sin cambiar el BPB, investiga si la puerta ignora la tabla o si las nuevas filas reciben muy pocos ejemplos para aprender. Incluye la memoria del optimizador y la velocidad antes de recomendar ampliar las ocho.
