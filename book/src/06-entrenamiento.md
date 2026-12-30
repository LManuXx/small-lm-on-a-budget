# 6. Cómo se entrena un modelo

Entrenar es repetir millones de veces un ciclo de cuatro pasos: predecir, medir el error, calcular cómo cambiar cada parámetro para reducirlo y aplicar ese cambio un poco.

### El ciclo de entrenamiento

1. **Paso hacia delante (*forward*):** el modelo lee un trozo de texto y predice cada token.
2. **Pérdida:** se mide la sorpresa media frente a los tokens reales (capítulo 3).
3. **Paso hacia atrás (*backward*):** se calcula el gradiente, es decir, en qué dirección mover cada parámetro para que la pérdida baje. Cuesta unas dos veces el paso hacia delante.
4. **Actualización:** el optimizador mueve cada parámetro una cantidad pequeña en esa dirección.

La imagen clásica es bajar una montaña con niebla: no ves el valle, pero notas la pendiente bajo tus pies y das un paso cuesta abajo. El gradiente es la pendiente; la tasa de aprendizaje, el tamaño del paso.

### Lotes y micro-lotes

Un lote (*batch*) es el grupo de ejemplos que se usa en cada actualización. Con más ejemplos, la dirección es más fiable, pero cada paso cuesta más.

- **R5:** 25 filas de 1.000 tokens por paso, 20.000 pasos.
- **R7:** 96 filas por paso, unos 19.800 pasos.

Si el lote no cabe en la memoria de la GPU, se divide en micro-lotes: se calculan los gradientes por partes y se suman antes de actualizar. El resultado es el mismo; solo cambia la velocidad. Por eso en Colab elegimos `--micro 48`: cuanto más grande, más rápido, mientras quepa en memoria.

### La tasa de aprendizaje y su calendario

La tasa de aprendizaje (*learning rate*, LR) es lo que más influye en el resultado. Muy alta, el entrenamiento se vuelve inestable; muy baja, aprende despacio. Tampoco es fija: sigue un calendario.

Usamos WSD (*Warmup-Stable-Decay*):

1. **Calentamiento:** unos pocos pasos subiendo desde cero, para no romper el modelo al principio.
2. **Estable:** la mayor parte del entrenamiento a tasa constante, explorando.
3. **Bajada:** al final la tasa baja hasta casi cero y el modelo se asienta en un buen punto. Es como frenar al llegar: la pérdida cae de golpe en esta fase.

R5 bajaba en línea recta durante el 45 % final. R7 baja con forma de raíz (*1-sqrt*) durante el 40 % final, hasta el 1 % de la tasa inicial.

### Optimizadores: AdamW y Muon

El optimizador decide cuánto mover cada parámetro a partir del gradiente.

- **AdamW:** el estándar. Lleva una media de los gradientes recientes (momento) y adapta el paso a cada parámetro. Lo usamos para embeddings, la cabeza de salida y los parámetros pequeños.
- **Muon:** un optimizador reciente para las matrices grandes. Antes de aplicar el gradiente lo “ortogonaliza” con unas pocas iteraciones de Newton-Schulz, que reparten el cambio por igual entre todas las direcciones de la matriz. En la práctica aprende con menos datos. En nuestra primera tanda, cambiar AdamW por Muon bajó la validación de 2,097 a 1,400 BPB con el mismo cómputo.

Muon tiene un coste extra que la competición cuenta (capítulo 7). Por eso en R7 los expertos usan 3 iteraciones en lugar de 5.

### EMA: la media de los pesos

Durante el entrenamiento los parámetros oscilan un poco alrededor de su mejor valor. La EMA (*Exponential Moving Average*) guarda una media móvil de los pesos, y es la versión que se evalúa. Es como tomar la foto de grupo media en vez de una en la que alguien parpadea.

### Checkpoints

Un checkpoint es una copia del modelo guardada a mitad del entrenamiento. La competición exige cinco: al 10, 25, 50, 75 y 100 % del cómputo. Sirven para comprobar que el entrenamiento es honesto y para reanudar si Colab se desconecta.
