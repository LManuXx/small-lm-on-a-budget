# 13. Cómo experimentamos sin engañarnos

Un entrenamiento completo cuesta horas y dinero, así que casi todas las decisiones se toman con pruebas cortas. El método consiste en que esas pruebas digan la verdad: comparar solo lo comparable, medir el ruido y comprobar que nada hace trampa.

### Ablaciones: cambiar una cosa cada vez

Una ablación es un entrenamiento idéntico al de referencia salvo en una pieza. La diferencia estima su efecto en esa configuración, con incertidumbre. Nuestras reglas:

1. **Mismo cómputo:** todas las pruebas gastan el 3 % del presupuesto. No se compara por pasos ni por tiempo.
2. **Misma semilla y mismos datos:** el azar inicial y el orden del texto son iguales.
3. **Un control en cada tanda:** el modelo de referencia se vuelve a entrenar en las mismas condiciones.
4. **Medir el ruido:** repetimos el control con otra semilla. Usamos 1 a 2 mBPB como referencia práctica para decidir qué repetir.
5. **Confirmar lo que gana:** la mejor combinación se repite con otra semilla antes de adoptarla.
6. **Combinar al final:** probar piezas sueltas y luego las ganadoras juntas. Como vimos en R6, el conjunto puede comportarse distinto de la suma.

![La receta se elige antes de la confirmación y del examen](img/ensayo.svg)

### Los límites de las pruebas cortas

Una prueba del 3 % favorece lo que aprende rápido al principio. Algunas ideas solo rinden en entrenamientos largos: un modelo más profundo o un calendario distinto pueden perder al 3 % y ganar al 100 %. Por eso no descartamos esas ideas para siempre: las anotamos como «no demostradas» y, cuando la evidencia externa es fuerte (como la bajada en raíz), las adoptamos con cautela.

### Pruebas automáticas de honestidad

Antes de entrenar, cada versión pasa unas pruebas con modelos diminutos. Si alguna falla, no se entrena:

| Prueba | Qué garantiza | Resultado en R7 |
| --- | --- | --- |
| Las probabilidades suman 1 | El modelo es una distribución válida, y el BPB es honesto | Error máximo de 5 × 10⁻⁷ |
| Causalidad | Cambiar un token futuro no altera ninguna predicción anterior | Diferencia de 2 × 10⁻⁶ o menos |
| Aislamiento de documentos | Cambiar el documento anterior no altera el siguiente | Diferencia de 2,4 × 10⁻⁶ o menos |
| Entrenamiento = examen | La pérdida de entrenamiento coincide con lo que mide Hugging Face | Diferencia de 2,9 × 10⁻⁶ o menos |
| MoE rápido = MoE simple | La versión optimizada da lo mismo que un bucle experto a experto | Diferencia de 4 × 10⁻⁴ |
| Memoria léxica | Las tablas de n-gramas no cruzan un `<eos>` | Correcto |

Las diferencias pequeñas que aparecen son errores de redondeo normales en cálculos con decimales, no fugas: una fuga real, como la de R5, movía las predicciones hasta 3,5 nats.

### Del portátil a la nube

1. **Prueba local:** en la RTX 4060 de 8 GB, entrenamientos del 3 % (unos 15 a 25 minutos cada uno). Las tandas largas se lanzan de noche.
2. **Prueba en Colab:** antes del entrenamiento completo, un 0,5 % en la A100 para medir velocidad, memoria y coste.
3. **Huella del código:** comprobamos que el código de Colab es idéntico al local comparando su sha256, una huella digital del archivo.
4. **Entrenamiento completo:** guarda los cinco checkpoints y puede reanudarse si Colab se desconecta.
5. **Examen oficial:** se evalúa con el programa de la competición, no con el nuestro.

### El presupuesto se comprueba solo

El programa de entrenamiento calcula los FLOPs de cada parte antes de empezar y se niega a arrancar si superan 3 × 10¹⁷. Así ninguna mejora puede saltarse la regla sin que nos demos cuenta.

## Separar dos fuentes de incertidumbre

Aunque congelásemos los pesos, otra colección de documentos podría cambiar la nota. Aunque congelásemos los documentos, otra inicialización podría producir otros pesos. Remuestrear documentos aborda la primera pregunta. Reentrenar con otras semillas aborda la segunda.

Para comparar A y B en el mismo examen guarda una fila por documento con lengua, bytes, bits de A y bits de B. Dentro de cada lengua extrae con reemplazo tantos documentos como había. Cada extracción arrastra **las dos** puntuaciones del mismo documento. Suma bits y bytes antes de dividir, combina las cuatro lenguas y guarda B menos A. Repite, por ejemplo, 2.000 veces. Ordena las diferencias y consulta los percentiles 2,5 y 97,5 para un intervalo descriptivo de bootstrap. Si varias noticias reproducen el mismo original, considera remuestrear grupos completos.

Los JSON publicados contienen promedios por lengua y corte. A partir de ellos no podemos reconstruir la variación por documento. El [proyecto final](27-proyecto.md) propone una alternativa reproducible con los datos disponibles.

### El precio de probar muchas ideas

Si cada una de veinte pruebas independientes tuviera una probabilidad de 0,05 de producir una falsa alarma, la probabilidad de al menos una sería 1 − 0,95²⁰ ≈ 64 %. Las variantes reales comparten datos y arquitectura, así que este cálculo ilustra el riesgo y no estima el error concreto de R6.

**Decisión práctica.** Elige en una validación de desarrollo. Después congela receta, criterio de éxito y número de repeticiones. Informa de los resultados de todas las semillas previstas, incluso si la primera ya parece concluyente.
