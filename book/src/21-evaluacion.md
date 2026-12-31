# 21. Evaluar capacidades más allá del BPB

Dos modelos obtienen el mismo BPB. Uno conserva cifras y confunde quién hizo qué. El otro identifica correctamente a las personas y cambia fechas. Si el producto final resume boletines, necesitamos medir ambos comportamientos por separado.

## Construir contrastes mínimos

Empieza con un hecho inventado y cambia una sola relación. Conserva una clave de respuestas independiente del generador.

| Fuente | Pregunta | Clave |
|---|---|---|
| Ada escribió a Leo el martes | ¿Quién recibió la carta? | Leo |
| Leo escribió a Ada el martes | ¿Quién recibió la carta? | Ada |
| Ada escribió a Leo el miércoles | ¿Qué día escribió Ada? | miércoles |
| Ada escribió a Leo | ¿Qué día escribió Ada? | Sin evidencia |

Si el modelo siempre responde «Leo» acierta una de las dos primeras preguntas. Si exigimos acertar **las dos** para aprobar el contraste, fracasa. Esta segunda medida descubre estrategias que ignoran el orden de los nombres. Alterna la posición de la opción correcta y guarda juntos los pares al dividir los datos.

Para un modelo base, puedes ofrecer dos finales y sumar las logprobabilidades de sus tokens condicionadas al mismo prefijo. Comprueba los espacios iniciales y la tokenización de la frontera. La suma favorece a menudo las cadenas cortas. Normalizar por longitud responde a otra pregunta, la facilidad media de sus piezas. Fija el criterio antes de mirar qué modelo gana y usa opciones de estructura comparable.

## Un informe de errores en lugar de una única nota

Supón que hay 80 preguntas contestables y 20 sin respuesta. El asistente contesta bien 60, mal 10 y se abstiene en las 10 restantes del primer grupo. En el segundo se abstiene 15 veces e inventa 5.

![De 100 preguntas hay 60 aciertos con evidencia y 15 abstenciones correctas](img/evaluacion.svg)

- **Cobertura.** Responde en 75 de 100 casos.
- **Precisión de las respuestas emitidas.** Acierta 60 de 75, un 80 %.
- **Abstención adecuada cuando falta evidencia.** Lo hace en 15 de 20, un 75 %.
- **Éxito global contando abstenciones correctas.** Resuelve 60 + 15 de 100.

Un umbral más conservador podría elevar la precisión dejando sin atender gran parte del servicio. Compara los modelos a cobertura similar. Una línea de base que se abstiene siempre permite detectar métricas que premian demasiado el silencio.

## Cuatro lenguas, varias dificultades

Prepara ejemplos naturales revisados por hablantes de cada lengua. Conserva metadatos sobre fuente, longitud, número de entidades y si el ejemplo fue traducido. Una traducción literal puede simplificar la sintaxis o cambiar la pista que resolvía la pregunta. Separa resultados por lengua y por tipo de error antes de ponderar.

**Práctica de revisión ciega.** Oculta el nombre de la receta, intercambia el orden de las respuestas y entrega una rúbrica con tres criterios independientes, fidelidad, completitud y formato. Pide a dos lectores que puntúen veinte ejemplos. Si coinciden en dieciséis, el acuerdo bruto es 80 %. Revisa los cuatro desacuerdos. El acuerdo bruto por sí solo no corrige coincidencias por azar ni preferencias compartidas.

**Entrega.** Publica la plantilla de evaluación, versiones, política de generación, ejemplos fallidos y resultados por subgrupo. Mantén este informe junto al BPB. Una mejora en compresión no basta para afirmar que un modelo sigue instrucciones, ofrece mejores citas o evita inventar horarios.
