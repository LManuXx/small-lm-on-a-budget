# 22. Seminario de datos. ¿Cuánto vale repetir un token?

En la primera semana te preguntamos si leer dos documentos distintos equivale a leer el mismo dos veces. La pregunta necesita un punto de comparación. Si solo tienes un documento, volver a leerlo puede ser útil. Si puedes elegir otro de igual calidad y la primera lectura ya enseñó casi todo, repetir puede ser una mala inversión. Ambas afirmaciones pueden cumplirse en el mismo entrenamiento.

## Tres artículos y tres decisiones

[Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (2023) estudia qué hacer cuando el conjunto de datos deja de crecer. Sus experimentos llegan hasta 9.000 millones de parámetros y 900.000 millones de tokens. En parte de ese régimen, sustituir datos nuevos por hasta cuatro vueltas tuvo un coste pequeño. Al aumentar más la repetición disminuyó el rendimiento marginal. El resultado depende del tamaño, la fuente y el presupuesto.

[Selecting Repetition Counts Across Model Scales](https://arxiv.org/abs/2610.05126) (2026) plantea un problema cotidiano de laboratorio. Si eliges las vueltas con una red pequeña, ¿se mantiene el orden de las recetas al ampliar la red? En sus mezclas de un dominio objetivo con datos generales, el orden cambia con la escala. En una prueba de 520 millones de parámetros con Proof-Pile-2, pasar de dieciséis repeticiones a ocho redujo la pérdida usando menos tokens. R9 tiene cuatro lenguas y un orden fijado. El resultado nos invita a confirmar a mayor escala las decisiones tomadas en pruebas cortas.

[What Is a Repeated Token Worth?](https://arxiv.org/abs/2610.05591) (2026) distingue el beneficio sobre detenerse al acabar la primera vuelta del coste frente a continuar con material fresco. Los autores encuentran que importan la cantidad de texto único relativa al tamaño del modelo y la distribución de las repeticiones. Repetir fragmentos consecutivamente puede producir resultados diferentes de espaciarlos aun con los mismos recuentos.

## Cuatro documentos permiten ver el problema

Imagina A, B, C y D con 100 tokens cada uno. Las secuencias ABCDAB y AABBCD consumen 600 tokens y exponen exactamente dos veces A y B. En la primera los gradientes de A quedan separados por otras tres actualizaciones si cada documento es un paso. En la segunda son consecutivos. Un optimizador con memoria llega a la segunda A en un estado diferente. Es un ejemplo conceptual. El orden de MiniGolfo se debe respetar.

![Dos calendarios con la misma cantidad de lecturas y distinta separación entre ellas](img/epocas.svg)

Supón pérdidas ficticias de 1,10 al parar tras una vuelta, 1,05 al repetir y 1,02 al emplear texto nuevo con el mismo gasto final. Repetir gana 50 mBPB frente a parar y pierde 30 frente al texto nuevo. El +96 mBPB de la prueba corta del capítulo 12 pertenece a la segunda clase de comparación. No demuestra que hubiera sido mejor apagar la GPU al terminar la primera vuelta.

## Protocolo para decidir con 500.000 filas

1. Reserva de antemano una partición de desarrollo dentro del rango permitido, respetando documentos y orden. Verifica qué lenguas contiene. El cargador histórico lee la validación del final del conjunto y requeriría adaptación para esta prueba.
2. En la parte de entrenamiento, guarda un corte al terminar la primera vuelta y otro tras media vuelta adicional. Registra el calendario de la tasa. El primer corte de una ejecución larga aún puede estar lejos del final de la bajada.
3. Entrena un control que termine su calendario en una vuelta. Esta comparación incluye la diferencia de cómputo. En otra tanda compara una receta más ancha de una vuelta a presupuesto igualado y etiqueta el cambio de arquitectura.
4. Si el BPB de entrenamiento baja y la validación se estanca, compara dos niveles de dropout léxico, manteniendo las vueltas. Desglosa la pérdida según frecuencia del n-grama y lengua.

**Discusión.** ¿Qué N usar en una ley ajustada a modelos densos cuando hay expertos y tablas? Presenta por separado tokens únicos por parámetro total y por activo. En R9 serían aproximadamente 500/633,3 = 0,79 y 500/53,2 = 9,40. Esa diferencia hace arriesgado trasladar un número óptimo directamente al MoE.
