# 17. Generación, temperatura y calibración

Tienes un modelo entrenado y quieres escribir un horario. La salida en una posición es una lista de probabilidades. Falta decidir qué hacer con ella. Esa decisión puede cambiar todo el texto aunque los pesos permanezcan congelados.

## Una distribución que cabe en cuatro tarjetas

Después de «El tren» colocamos cuatro tarjetas con probabilidades 0,50, 0,30, 0,15 y 0,05. Para muestrear, genera un número uniforme entre cero y uno. Si es menor que 0,50 elige la primera. Entre 0,50 y 0,80 elige la segunda. Entre 0,80 y 0,95 elige la tercera. En el resto, la cuarta. Así una alternativa rara aparece de vez en cuando.

Una semilla fija permite repetir el ejemplo si usas el mismo orden y generador. Cambiar la primera tarjeta elegida modifica la distribución del paso siguiente. Por eso comparar dos textos aislados con distintas semillas puede exagerar las diferencias entre modelos.

## Modificar la concentración

La temperatura T divide los logits antes de aplicar softmax. Si conoces ya las probabilidades, es equivalente a elevar cada una a 1/T y volver a normalizar. Con T = 0,5 se elevan al cuadrado. Las dos primeras pasan de una razón 5/3 a 25/9. Con T alta la diferencia se reduce. Para elegir siempre el máximo usa una operación explícita, pues dividir por cero daría un error.

<div class="laboratorio" data-lab="temp"></div>

**Top-k** conserva las k alternativas de mayor puntuación. Con k = 2 quedan 0,50 y 0,30, que al dividir por 0,80 producen 0,625 y 0,375. **Top-p** conserva el prefijo más corto de la lista ordenada cuya suma alcanza el umbral. Con p = 0,9 necesitamos tres tarjetas. Si la primera tuviera por sí sola 0,94, bastaría una. El orden de temperatura y truncado importa porque cambia la masa acumulada.

## ¿Cuándo termina la respuesta?

Tras cada elección se añade la pieza al prefijo y se repite el cálculo. La generación termina si aparece el símbolo de fin o si alcanzamos el límite de salida. Registra cuál ocurrió. Una respuesta cortada por presupuesto puede parecer incapaz de cerrar una frase aunque el modelo habría terminado unos pasos después.

## Calibración en un examen

Agrupa mil predicciones según la probabilidad asignada a su primera opción. En un grupo de cien con confianza media 0,8, acertar sesenta indica un exceso de confianza de veinte puntos en ese grupo. Examina el tamaño de cada grupo y repite por lengua. Un promedio puede esconder errores opuestos.

La calibración del siguiente token y la veracidad de una respuesta completa son objetivos distintos. Un modelo puede prever perfectamente qué palabra suele seguir a un rumor y seguir propagando el rumor. Para evaluar hechos necesitamos evidencia independiente.

**Ejercicio.** ¿Qué BPB obtendríamos al puntuar con top-k si un token observado quedó fuera? Su probabilidad sería cero y su sorpresa infinita. En la evaluación del libro se puntúa la distribución del modelo antes de aplicar estrategias de generación.
