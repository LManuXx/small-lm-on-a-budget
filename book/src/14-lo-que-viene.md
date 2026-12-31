# 14. Lo que viene

R9 ha dado 0,9700 BPB con la regla de las 500.000 filas, y está enviado. Los de arriba ya bajan de 0,96. Separamos las hipótesis de arquitectura de una mejora del protocolo de validación. Los capítulos de investigación desarrollan cómo ponerlas a prueba.

### Pasos hechos

- [x] R7: 0,9584 BPB oficial, fuera de la clasificación por la regla nueva
- [x] R8: 500.000 filas × 1,5 vueltas, 0,9931 BPB, enviado (#195, #196)
- [x] R9: tronco ancho, Memory Mosaics y AdEMAMix en las partes densas, 0,9700 BPB, enviado (#237, #238)

### Ideas para R10

| Idea | Qué es | Por qué podría ayudar |
| --- | --- | --- |
| Tablas léxicas mucho mayores | Pasar de 262.000 filas por tabla a cerca de un millón | llull-v2 (#198) lo hace con 1.040 M parámetros totales y baja a 0,9632. Casi no cuestan cómputo |
| Más expertos y más pequeños | 64 o 128 expertos con top-4 a top-6 | La distancia entre #212 y alberti-v4 es de unos 5 mBPB. Falta aislar la causa |
| Validación dentro del límite | Medir con filas del propio rango de 500.000 en vez de filas del final del dataset | Cumple la regla al pie de la letra: hoy leemos 1.000 filas de fuera solo para medir |
| Mezcla en log-odds | Combinar softmax, copia y n-gramas con pesos aprendidos por contexto | Cada rama pesaría más donde mejor acierta |
| Máscara de tokens canónicos | No dar probabilidad a formas de tokenizar que el tokenizador nunca produce (Vieira et al., ICML 2025) | Recupera probabilidad desperdiciada sin cambiar el modelo |
| Otras semillas | Repetir R9 con dos semillas más | La organización verifica los primeros puestos con tres |

### Ideas aplazadas y criterios de la época

- **Predicción de varios tokens a la vez (MTP):** las cabezas auxiliares consumen presupuesto y falta medir si compensan en R9.
- **Atención diferencial:** con 1.000 tokens habría que demostrar que la ganancia justifica el coste.
- **LatentMoE:** más expertos en un espacio comprimido. En nuestra ablación al 3 % empeoró 14,3 mBPB.
- **Muchas vueltas a los mismos datos:** con 3,8 vueltas, las tablas léxicas memorizan y se pierden 96 mBPB. Nos quedamos en 1,5.
- **Memorias de producto (UltraMem, PEER):** complejas y con ventaja poco clara frente a nuestras tablas hash.
- **Evaluación dinámica:** seguir entrenando durante el examen. El examen oficial no la contempla.

### Lo que dice la comunidad

En el Discord de CervantesLabs, otros participantes comparten resultados. Dos que nos sirven: mezclar las cuatro lenguas en el entrenamiento no perjudica a ninguna, y las ventajas de la atención híbrida se reducen en las posiciones avanzadas del contexto. Ambos refuerzan nuestras decisiones: un solo modelo para las cuatro lenguas y atención estándar.

## Convertir una idea en una pregunta medible

Elige una hipótesis antes de seleccionar una arquitectura. Si sospechas que las tablas memorizan, mide la pérdida en secuencias vistas una y dos veces frente a documentos reservados. Si sospechas que faltan especialistas, comprueba la carga y el coste de agrupar tokens. Una mejora global puede ocultar un daño local en ambos casos.

| Señal inicial | Primera prueba | Lectura |
|---|---|---|
| El entrenamiento mejora al repetir, la validación se estanca | Variar el dropout de las tablas manteniendo las filas | [Repetición](22-datos.md) |
| Secuencias frecuentes comparten filas con muchas otras | Medir ocupación y frecuencia de colisiones | [Engram](23-memoria.md) |
| La atención siempre devuelve una mezcla aunque no haya una pista útil | Comparar la puerta actual con una identidad fija | [Puertas](24-puertas.md) |
| Un experto recibe casi todo el trabajo | Cambiar la granularidad y medir el reparto | [Especialistas](25-expertos.md) |
| La mejora aparece pronto y luego se estrecha | Separar efectos de la receta y del calendario | [Optimización](26-optimizacion.md) |

**Antes del seminario**, construye el [primer predictor](15-bigramas.md). Tiene una ventaja pedagógica sobre R9. Puedes listar todas las secuencias que recuerda, localizar de dónde sale cada número y observar cómo una sola repetición cambia una decisión.
