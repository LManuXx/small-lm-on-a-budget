# 27. Proyecto final. Auditar R9 y diseñar R10

Tu equipo dispone de una sola tanda de entrenamientos. Tiene que defender en qué gastarla. Entrega un informe que otra persona pueda reconstruir y una propuesta que pueda salir mal de una manera informativa. La primera parte se completa sin pesos, datos privados ni GPU.

## Parte I. Reconstruir lo publicado

Desde la raíz del [repositorio](https://github.com/LManuXx/small-lm-on-a-budget), ejecuta `python3 book/src/ejemplos/auditoria.py`. Si trabajas con una copia del libro, [descarga el programa](ejemplos/auditoria.py) y conserva la estructura de las carpetas `results/r8` y `results/r9`. El programa verifica la versión del examen, las ponderaciones, los cortes y las cuatro contribuciones antes de calcular las diferencias.

```python
{{#include ejemplos/auditoria.py}}
```

![Las curvas oficiales de R8 y R9 se acercan a lo largo del entrenamiento](img/cortes.svg)

Obtendrás diferencias de −48,74, −30,12, −28,82, −26,24 y −23,15 mBPB. Restar las notas ya redondeadas del último corte da −23,1. Conserva todos los decimales hasta el final. En el informe indica qué versión del repositorio usaste y qué resultado esperabas antes de ejecutar el programa.

**Pregunta de defensa.** ¿Son cinco victorias independientes? Los cortes de cada versión comparten entrenamiento, inicialización e historia. Tenemos una curva por receta. El hecho de ganar en todos los puntos describe esas trayectorias, pero no estima cómo variarían al reiniciar.

## Parte II. Buscar un resultado que la media esconda

Añade al bucle una columna por lengua con la diferencia final multiplicada por su peso oficial. Comprueba que las cuatro columnas suman el cambio global. Repite con pesos iguales. Luego contesta qué métrica usarías si el producto solo atendiera consultas en gallego y qué prueba adicional pedirías para evaluar la fidelidad al resumir documentos.

<details><summary>Pista para verificar la implementación</summary>

En el último corte de R9, la contribución aproximada del castellano al total es 0,40 × 0,8754 = 0,35016. Con pesos uniformes la media de los cuatro valores redondeados de R9 es 0,9936. La receta sigue siendo la misma. La población objetivo ha cambiado. Para evaluar resúmenes hace falta además comparar sus afirmaciones con las fuentes, como en el capítulo 21.

</details>

## Parte III. Registrar un experimento antes de entrenar

Escoge una sola intervención de los capítulos 22 a 26. Este ejemplo de registro usa la división de expertos. Los umbrales son decisiones del ejercicio.

| Campo | Compromiso de ejemplo |
|---|---|
| Hipótesis | Conservar el ancho activo de los expertos y aumentar las combinaciones disponibles de expertos pequeños puede reducir el BPB |
| Control | R9 reconstruido con la misma partición y calendario que la variante |
| Intervención | 128 expertos de 272, top-8, mismo experto compartido |
| Variables registradas | FLOPs, tokens, filas únicas, memoria máxima, tiempo, carga por capa y BPB por lengua |
| Pruebas previas | Causalidad, aislamiento, normalización, equivalencia de rutas y reanudación |
| Piloto | 3 % del cómputo, mismas semillas 101, 102 y 103 en cada par de recetas |
| Decisión | Ampliar si la mejora media supera 3 mBPB, se mantiene en dos pares como mínimo y ninguna lengua empeora en promedio más de 5 mBPB |
| Motivo de parada | Fuga de información, valores no finitos o presupuesto excedido |

Los seis pilotos consumen como máximo 6 × 0,03 × 3 × 10¹⁷ = 5,4 × 10¹⁶ operaciones si se respeta el tope de cada uno. La confirmación larga es un gasto adicional. Los umbrales ayudan a tomar una decisión con recursos limitados. Con tres pares, presenta todas las diferencias individuales y evita generalizar a otros tamaños.

## Parte IV. Defensa y evaluación

Entrega el programa, tabla de resultados, figura con unidades, registro previo y dos páginas de discusión. Si trabajas sin GPU, entrega la auditoría completa y el diseño de los pilotos. Deja sus resultados como pendientes. Si puedes entrenar, compara con el control ejecutado en tu entorno y adjunta los registros, incluidas las ejecuciones fallidas.

| Criterio | Puntos | Qué debe poder comprobar el lector |
|---|---:|---|
| Reproducción | 25 | Las cuatro lenguas reconstruyen las dos curvas |
| Explicación | 20 | Un ejemplo pequeño permite calcular el mecanismo a mano |
| Diseño experimental | 25 | La comparación controla el presupuesto e identifica qué más cambia |
| Interpretación | 20 | Distingue calidad, variabilidad, coste y limitaciones |
| Comunicación | 10 | Las cifras llevan unidades y las propuestas se distinguen de los resultados |

Acaba con una frase que describa qué observación te haría cambiar de opinión. Si la variante reduce BPB pero vuelve inviable el entrenamiento en tu GPU, puedes haber descubierto algo sobre la arquitectura y a la vez decidir conservar R9.
