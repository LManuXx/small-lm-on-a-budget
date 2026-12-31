# 6. Cómo se entrena un modelo

Entrenar es repetir muchas veces un ciclo de cuatro pasos: predecir, medir el error, calcular cómo cambiar cada parámetro para reducirlo y aplicar ese cambio un poco.

### El ciclo de entrenamiento

1. **Paso hacia delante (*forward*):** el modelo lee un trozo de texto y predice cada token.
2. **Pérdida:** se mide la sorpresa media frente a los tokens reales (capítulo 3).
3. **Paso hacia atrás (*backward*):** se calcula el gradiente, es decir, cómo varía la pérdida al aumentar ligeramente cada parámetro. Cuesta unas dos veces el paso hacia delante.
4. **Actualización:** el optimizador mueve cada parámetro una cantidad pequeña usando esa información, en el caso más simple en sentido contrario al gradiente.

La imagen clásica es bajar una montaña con niebla: no ves el valle, pero notas la pendiente bajo tus pies y das un paso cuesta abajo. El gradiente es la pendiente; la tasa de aprendizaje, el tamaño del paso.

### Lotes y micro-lotes

Un lote (*batch*) es el grupo de ejemplos que se usa en cada actualización. Con más ejemplos, la dirección es más fiable, pero cada paso cuesta más.

- **R5:** 25 filas de 1.000 tokens por paso, 20.000 pasos.
- **R7:** 96 filas por paso, unos 19.800 pasos.

Si el lote no cabe en la memoria de la GPU, se divide en micro-lotes: se calculan los gradientes por partes y se suman antes de actualizar. Con la media bien ponderada y operaciones independientes por ejemplo se recupera el gradiente del lote salvo redondeo. Las pérdidas auxiliares calculadas por micro-lote pueden cambiarlo. Por eso en Colab elegimos `--micro 48`: medimos el rendimiento dentro del límite de memoria.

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
- **Muon:** un optimizador reciente para las matrices grandes. Antes de aplicar el gradiente lo “ortogonaliza” con unas pocas iteraciones de Newton-Schulz, que reparten el cambio por igual entre todas las direcciones de la matriz. En nuestra primera tanda, cambiar AdamW por Muon y el calendario coseno por WSD bajó la validación de 2,097 a 1,400 BPB con el mismo cómputo.

Muon tiene un coste extra que la competición cuenta (capítulo 7). Por eso en R7 los expertos usan 3 iteraciones en lugar de 5.

### EMA: la media de los pesos

Durante el entrenamiento los parámetros oscilan un poco alrededor de su mejor valor. La EMA (*Exponential Moving Average*) guarda una media móvil de los pesos, y es la versión que se evalúa. Es como tomar la foto de grupo media en vez de una en la que alguien parpadea.

### Checkpoints

Un checkpoint es una copia del modelo guardada a mitad del entrenamiento. La competición exige cinco: al 10, 25, 50, 75 y 100 % del cómputo. Sirven para comprobar que el entrenamiento es honesto y para reanudar si Colab se desconecta.

## Ver la derivada en movimiento

Para aislar el mecanismo usaremos una pérdida de juguete L(w) = (w − 3)². En w = 1 vale 4. Si avanzas una centésima baja a 3,9601. La pendiente aproximada es (3,9601 − 4)/0,01 = −3,99. Al reducir el incremento nos acercamos a la derivada exacta 2(w − 3) = −4.

![Parábola con mínimo en tres y errores iguales a ambos lados](img/pasos.svg)

Un paso de descenso resta la pendiente multiplicada por la tasa η. Con η = 0,25 obtenemos w nuevo = 1 − 0,25 × (−4) = 2. La pérdida baja a 1. El siguiente paso tendrá una pendiente menor. Si la tasa fuera 1, saltaríamos de 1 a 5 y vuelta a 1 sin ganar nada.

<div class="laboratorio" data-lab="lr"></div>

### Cómo llega el error al principio de la red

Sustituye w por el resultado de una multiplicación u = 2w. Ahora L = (u − 3)². En w = 1, u vale 2 y la derivada de L respecto a u vale −2. Por cada unidad que cambia w, u cambia dos. La derivada respecto a w es −2 × 2 = −4. Esta es la **regla de la cadena para derivadas**. En una red, el paso hacia atrás reutiliza resultados guardados en el paso hacia delante y suma las contribuciones de todos los caminos que llegan a un peso.

### Un fallo silencioso en la acumulación

Tenemos tres tokens con gradientes 1, 3 y 8. La media correcta vale 4. Si procesas [1, 3] y después [8], las medias parciales son 2 y 8. Promediarlas sin ponderar da 5. Multiplica cada media por su número de tokens válidos y divide la suma por 3. Esto importa cuando hay relleno o ignoramos parte del texto. Aplica el recorte de la norma del gradiente después de acumular si quieres limitar el paso completo.

**Para comprobarlo con código**, el [laboratorio de la red mínima](16-red.md) compara una derivada calculada a mano con dos evaluaciones de la pérdida.
