# 20. Responder con documentos y citar la evidencia

El horario cambió ayer. Un modelo entrenado hace un mes puede dominar el idioma y desconocer la hora nueva. En un sistema de generación con recuperación, o RAG, buscamos material relevante y se lo damos al generador junto con la pregunta. La [propuesta de Lewis y colaboradores](https://arxiv.org/abs/2005.11401) combina memoria aprendida y una colección externa. Aquí montaremos una versión mínima para estudiar sus errores.

![Los documentos se fragmentan e indexan. La pregunta recupera pasajes que acompañan a la respuesta](img/rag.svg)

## Un índice que puedes inspeccionar

Nuestra colección ficticia consta de tres pasajes.

| Identificador | Pasaje |
|---|---|
| A | Lugo. El tren sale a las 09:00 los domingos. |
| B | Lugo. El tren sale a las 08:00 los lunes. |
| C | Vigo. El tren sale a las 09:00 los lunes. |

Pregunta «¿Cuándo sale el tren de Lugo los lunes?». Para el ejemplo elegimos dos rasgos, presencia de Lugo y de lunes. Los vectores A, B y C son (1, 0), (1, 1) y (0, 1). La pregunta corresponde a (1, 1).

La similitud coseno divide el producto escalar por el producto de las longitudes. Para A obtenemos 1/√2 ≈ 0,707. Para B, 2/2 = 1. Para C, de nuevo 0,707. Recuperamos B. La respuesta respaldada es «A las 08:00, según B». Un buscador real podría usar vectores aprendidos y combinar esa señal con coincidencias literales de nombres y números.

**Caso límite.** Si preguntas por Ourense el sábado, nuestro vector vale (0, 0). La división no está definida. Devuelve «sin evidencia» antes de calcular el coseno. Para una consulta por Lugo el sábado, el vector sí existe, pero falta una condición en la representación. Recuperar A o B tampoco justifica dar una hora.

## El tamaño de los fragmentos cambia el problema

Imagina que «Lugo» aparece en el título de una tabla y cada fila contiene solo día y hora. Al indexar filas aisladas pierdes la ciudad. Al recuperar el documento completo puedes llenar la ventana con cientos de horarios irrelevantes. Una solución consiste en adjuntar el título a cada fila, conservar el identificador original y registrar fecha y versión. Si dos avisos se contradicen, comprueba su periodo de vigencia antes de elegir uno.

Con una ventana de 1.000 tokens, una instrucción y pregunta de 150 y una reserva de salida de 200 quedan 650 para evidencia y separadores. Con pasajes de 200 y diez tokens extra por referencia caben tres. Una cita visible permite volver al original y comprobar si respalda exactamente la afirmación.

## Separar búsqueda y redacción

Construye diez preguntas con identificador de evidencia anotado. Si el pasaje correcto aparece entre los tres primeros en ocho preguntas, tienes un 80 % de aciertos de recuperación a tres. Si en seis de esas ocho el generador responde bien, obtienes 75 % de éxito condicionado a recuperar evidencia. El éxito con respaldo sobre el conjunto completo es 6/10.

Repite suministrando directamente la evidencia correcta. Si ahora acierta diez, empieza por mejorar la búsqueda. Si sigue confundiendo días, revisa la presentación de las filas y la extracción. Añade preguntas sin respuesta y mide por separado cuántas veces el asistente se abstiene correctamente.

El puntero de R9 solo puede reutilizar tokens que recibe en su contexto. Un índice externo cambia ese contexto. Los dos mecanismos pueden colaborar, pero encontrar una palabra en un documento no demuestra que la frase entera sea cierta.
