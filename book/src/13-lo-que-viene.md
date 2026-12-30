# 13. Lo que viene

R7 ha terminado con 0,9584 BPB oficial. Lo inmediato es enviarlo y repetirlo con otras semillas. Después, las mejoras con más evidencia son memorias léxicas más grandes y una mejor forma de mezclar las ramas de predicción.

### Pasos inmediatos

- [x] Terminar el entrenamiento completo de R7 en Colab (A100, 2 h 40 min)
- [x] Pasar el examen oficial a los cinco checkpoints: 0,9584 BPB
- [ ] Preparar el envío: pesos en Hugging Face, PR de código y PR de envío
- [ ] Repetir con otras dos semillas: R7 está en el top 3 y la organización verifica con tres

### Ideas para R8

Salen de nuestra investigación de artículos y competiciones similares. Ninguna está probada aún en nuestro código.

| Idea | Qué es | Por qué podría ayudar |
| --- | --- | --- |
| Tablas léxicas mucho mayores | Pasar de 262.000 filas por tabla a varios millones | Casi no cuestan cómputo. En otro proyecto, crecer de 377.000 a 84,6 M filas bajó la pérdida 36 milinats |
| Mezcla en log-odds | Combinar softmax, copia y n-gramas con pesos aprendidos por contexto, no con una sola puerta | Cada rama pesaría más donde mejor acierta |
| Máscara de tokens canónicos | No dar probabilidad a formas de tokenizar que el tokenizador nunca produce (Vieira et al., ICML 2025) | Recupera probabilidad desperdiciada sin cambiar el modelo |
| Trucos del *speedrun* modded-nanogpt | *Softcap* asimétrico, puerta dispersa en la atención, lote creciente, ortogonalización Polar Express | Probados en entrenamientos con cómputo fijo |
| Ajustar el tamaño del MoE | Probar entre 17 y 34 M activos con 1.500 a 2.900 M tokens | Según nuestros cálculos de escalado, el óptimo está en esa zona |
| Nuevos optimizadores | Variantes de Muon como Hyperball | Posible mejora directa de la eficiencia |

### Ideas descartadas y por qué

- **Predicción de varios tokens a la vez (MTP):** ayuda en modelos grandes, pero en modelos pequeños suele empeorar la predicción del siguiente token.
- **Atención diferencial:** su ventaja aparece con contextos largos; con 1.000 tokens apenas aporta.
- **Memorias de producto (UltraMem, PEER):** complejas y con ventaja poco clara frente a nuestras tablas hash.
- **Evaluación dinámica:** seguir entrenando durante el examen. El examen oficial no la contempla.

### Lo que dice la comunidad

En el Discord de CervantesLabs, otros participantes comparten resultados. Dos que nos sirven: mezclar las cuatro lenguas en el entrenamiento no perjudica a ninguna, y las ventajas de la atención híbrida se reducen en las posiciones avanzadas del contexto. Ambos refuerzan nuestras decisiones: un solo modelo para las cuatro lenguas y atención estándar.
