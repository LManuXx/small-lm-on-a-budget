# Prólogo

Esta guía explica, desde cero, cómo funciona un modelo de lenguaje (LLM) y cómo entrenamos el nuestro para la competición Parámetro MiniGolfo de CervantesLabs. Al terminarla deberías entender qué es un token, qué hace cada parte de un Transformer, cómo se entrena, cómo se mide, y por qué cada mejora que hemos probado ayudó o no.

No hace falta saber nada de inteligencia artificial. Basta con saber qué es un porcentaje y una media. Las matemáticas aparecen solo cuando aclaran algo, y siempre explicadas con palabras.

### Cómo leerla

Los capítulos van de lo básico a lo avanzado, y cada uno se apoya en los anteriores.

| Parte | Capítulos | Qué aprenderás |
| --- | --- | --- |
| Fundamentos | 1 a 4 | Qué es un modelo de lenguaje, qué son los tokens, cómo se mide un modelo y qué es una red neuronal |
| El motor | 5 a 7 | Cómo funciona un Transformer por dentro, cómo se entrena y cuánto cómputo cuesta |
| Nuestro trabajo | 8 a 12 | La competición, nuestras versiones R1 a R9 y cada mejora, con sus resultados |
| Método y futuro | 13 y 14 | Cómo experimentamos sin engañarnos y qué probaremos después |
| Laboratorios e inferencia | 15 a 18 | Entrenar en Python, generar texto y estimar la memoria |
| Del modelo al asistente | 19 a 21 | Ajustar respuestas, recuperar evidencia y medir errores |
| Seminario de investigación | 22 a 26 | Leer artículos y convertirlos en experimentos |
| Proyecto final | 27 | Auditar los resultados y defender una propuesta para R10 |
| Consulta | Glosario | Cada término técnico, en una o dos frases |

Si un término te suena raro, búscalo en el [glosario](glosario.md). Las cifras de resultados son medidas reales de nuestros experimentos del 28 al 31 de diciembre de 2026.

## El curso y sus tres recorridos

Imagina que lees «El tren de Lugo llega a…». ¿Cómo aprende una máquina que aquí puede aparecer una hora? ¿Por qué a veces inventa una? ¿Cómo demostrarías que tu último cambio la ayuda? El curso recorre esas tres preguntas. Puedes trabajar con lápiz y papel hasta el primer laboratorio. Los controles del navegador usan cálculos locales y los ejemplos numéricos tienen una explicación escrita.

| Recorrido | Producto que podrás enseñar | Dónde empezar |
|---|---|---|
| Primera lectura | Una predicción explicada desde los bytes hasta la puntuación | [Fundamentos](01-modelo-de-lenguaje.md) y [laboratorio sin GPU](15-bigramas.md) |
| Ingeniería | Un modelo entrenado, pruebas de causalidad y un cálculo de memoria | [El motor](05-transformer.md), [red mínima](16-red.md) y [sistemas](18-sistemas.md) |
| Investigación | Una comparación reproducible y una defensa de sus límites | [R6](10-r6.md), [seminario de artículos](22-datos.md) y [proyecto final](27-proyecto.md) |

Para estudiar en grupo, dedicad dos sesiones semanales durante doce semanas. En la primera, reconstruid un ejemplo sin mirar la solución. En la segunda, cambiad una condición y explicad el resultado. Reservad las semanas 1 a 3 para los capítulos 1 a 7, 4 y 5 para 8 a 14, 6 a 8 para los laboratorios y aplicaciones, 9 y 10 para artículos y las dos últimas para el proyecto.

**Cómo leer las cifras.** Una frase inventada, una red de dos números o un deslizador son ejemplos didácticos. Las tablas de R5 a R9 distinguen validación propia y examen. Las propuestas para R10 son experimentos pendientes. El capítulo 14 conserva el punto de partida histórico y los capítulos 22 a 26 revisan sus hipótesis con bibliografía.

Antes de avanzar, intenta explicar qué diferencia hay entre leer el mismo documento dos veces y leer dos distintos. Guarda tu respuesta. Volverás a ella cuando tengas que decidir cuánto texto merece la pena repetir.
