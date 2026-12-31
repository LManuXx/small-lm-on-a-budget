# 14. Lo que viene

R9 ha dado 0,9700 BPB con la regla de las 500.000 filas, y está enviado. Los de arriba ya bajan de 0,96. Las mejoras con más evidencia son tablas léxicas mucho mayores y una validación interna que no lea filas fuera del límite.

### Pasos hechos

- [x] R7: 0,9584 BPB oficial, fuera de la clasificación por la regla nueva
- [x] R8: 500.000 filas × 1,5 vueltas, 0,9931 BPB, enviado (#195, #196)
- [x] R9: tronco ancho, Memory Mosaics y AdEMAMix en las partes densas, 0,9700 BPB, enviado (#237, #238)

### Ideas para R10

| Idea | Qué es | Por qué podría ayudar |
| --- | --- | --- |
| Tablas léxicas mucho mayores | Pasar de 262.000 filas por tabla a cerca de un millón | llull-v2 (#198) lo hace con 1.040 M parámetros totales y baja a 0,9632. Casi no cuestan cómputo |
| Más expertos y más pequeños | 64 o 128 expertos con top-4 a top-6 | El nuevo primero (#212) gana 5 mBPB a alberti-v4 solo con eso |
| Validación dentro del límite | Medir con filas del propio rango de 500.000 en vez de filas del final del dataset | Cumple la regla al pie de la letra: hoy leemos 1.000 filas de fuera solo para medir |
| Mezcla en log-odds | Combinar softmax, copia y n-gramas con pesos aprendidos por contexto | Cada rama pesaría más donde mejor acierta |
| Máscara de tokens canónicos | No dar probabilidad a formas de tokenizar que el tokenizador nunca produce (Vieira et al., ICML 2025) | Recupera probabilidad desperdiciada sin cambiar el modelo |
| Otras semillas | Repetir R9 con dos semillas más | La organización verifica los primeros puestos con tres |

### Ideas descartadas y por qué

- **Predicción de varios tokens a la vez (MTP):** ayuda en modelos grandes, pero en modelos pequeños suele empeorar la predicción del siguiente token.
- **Atención diferencial:** su ventaja aparece con contextos largos; con 1.000 tokens apenas aporta.
- **LatentMoE:** más expertos en un espacio comprimido. En nuestra ablación al 3 % empeoró 14,3 mBPB.
- **Muchas vueltas a los mismos datos:** con 3,8 vueltas, las tablas léxicas memorizan y se pierden 96 mBPB. Nos quedamos en 1,5.
- **Memorias de producto (UltraMem, PEER):** complejas y con ventaja poco clara frente a nuestras tablas hash.
- **Evaluación dinámica:** seguir entrenando durante el examen. El examen oficial no la contempla.

### Lo que dice la comunidad

En el Discord de CervantesLabs, otros participantes comparten resultados. Dos que nos sirven: mezclar las cuatro lenguas en el entrenamiento no perjudica a ninguna, y las ventajas de la atención híbrida se reducen en las posiciones avanzadas del contexto. Ambos refuerzan nuestras decisiones: un solo modelo para las cuatro lenguas y atención estándar.
