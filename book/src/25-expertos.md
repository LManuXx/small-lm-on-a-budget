# 25. Seminario de expertos. Dividir el mismo trabajo

Supón que cuatro especialistas grandes pueden repartirse una tarea o que ocho pequeños pueden trabajar por parejas. En el primer sistema hay cuatro decisiones posibles. En el segundo hay 8 × 7 / 2 = 28 parejas sin importar el orden. Más combinaciones permiten reutilizar partes de una solución, aunque el sistema podría aprender a escoger siempre la misma pareja.

## De la idea a la evidencia

[DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024) separa dos herramientas. La segmentación fina divide redes de expertos en unidades más pequeñas y permite activar más de ellas. El aislamiento de expertos compartidos proporciona una ruta común para patrones que todos necesitan. La interpretación es que así se reduce trabajo duplicado entre especialistas. Para verificarla habría que estudiar sus salidas y qué información se pierde al quitar cada uno.

[Slicing and Dicing](https://arxiv.org/abs/2605.11689) (Li y colaboradores, 2026) amplía la comparación a más de dos mil entrenamientos de hasta 6.600 millones de parámetros. Varía conjuntamente tamaño, cantidad de expertos y mecanismos de reparto. En sus escalas, el tamaño de experto que funciona mejor depende sobre todo de los parámetros activos y cambia poco al variar únicamente el total. La distinción permite separar dos preguntas que a menudo se confunden al leer una clasificación.

## Comparar sin regalar trabajo a una variante

En una red de dos matrices, ignorando sesgos, un experto de ancho intermedio h conectado a un tronco d tiene 2dh pesos. Si hay E expertos y elegimos k, la parte enrutada almacena 2dEh y activa 2dkh por token. Dejamos el experto compartido de 448 fijo.

| Configuración | E | k | h | E × h | k × h |
|---|---:|---:|---:|---:|---:|
| R9 | 32 | 2 | 1.088 | 34.816 | 2.176 |
| División en dos | 64 | 4 | 544 | 34.816 | 2.176 |
| División en cuatro | 128 | 8 | 272 | 34.816 | 2.176 |
| Más capacidad | 64 | 2 | 1.088 | 69.632 | 2.176 |

Las primeras tres filas igualan las matrices de expertos almacenadas y activas. La última duplica las almacenadas. En todas falta contar el enrutador, las selecciones, la mezcla y el optimizador. Para R9, d = 448. La primera fila activa 1.949.696 pesos de expertos enrutados por capa. Multiplica otra vez antes de comparar con la contabilidad del modelo completo, que también incluye el resto de las capas y la cabeza.

### Una sorpresa sobre el reparto

Con T tokens bien repartidos hay Tk/E asignaciones por experto. En las tres primeras recetas k/E vale 1/16. Cada experto recibe en promedio el mismo número de tokens. Aun así la segunda receta mueve el doble de asignaciones y ejecuta multiplicaciones más estrechas. En la última el promedio por experto cae a la mitad. Separar asignaciones, ancho y tiempo ayuda a explicar resultados aparentemente contradictorios.

[Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2408.15664) propone ajustar sesgos de selección en función de la carga reciente. Al modificar la selección sin sumar al objetivo una penalización de equilibrio se evita que el gradiente de esa penalización compita con el de predicción. En R9 conviven sesgo y término auxiliar. Dejar solo el sesgo sería otra ablación. Mantén su actualización fuera de las predicciones del mismo lote para evitar que la selección dependa de tokens futuros.

**Hipótesis inicial.** Calcula primero el coste de 64 expertos de 544 con top-4. Compara el núcleo rápido con el bucle simple, vuelve a calcular FLOPs y mide tiempo por paso. Si aumenta el coste del enrutador, publica las dos comparaciones, a tokens iguales para entender el mecanismo y a presupuesto igual para elegir receta. No hay un resultado de R10 implícito en esta tabla.
## Laboratorio de presupuesto. Una propuesta que no cabe

Usa el entorno de entrenamiento descrito en el [README del proyecto](https://github.com/LManuXx/small-lm-on-a-budget#reproducing). El modo `--solo-presupuesto` construye la forma de los tensores en el dispositivo virtual `meta` de PyTorch y termina antes de entrenar. Desde la raíz, ejecuta la siguiente orden.

```bash
python3 golfo/r8/train_r8.py --nombre presupuesto --filas 750000 \
  --d 448 --capas 16 --attn 384 --puertas --ssmax --canon-utf8 \
  --ngram-aprendido --ngram-extra 3 --lex-tablas 8 --lex-dropout 0.1 \
  --mosaico --ademamix 5 --ademamix-denso --micro 32 --solo-presupuesto \
  --expertos 64 --topk 4 --experto 544
```

Sustituye los tres números de la última línea según la tabla. Estas son las salidas del contador del repositorio para 7.812 pasos. Ambas columnas de operaciones están en unidades de 10¹⁷.

| Expertos / k / ancho | 6ND | Total contado | ¿Cabe? |
|---|---:|---:|---|
| 32 / 2 / 1.088 | 2,3932 | 2,9537 | Sí |
| 64 / 4 / 544 | 2,4035 | 3,0080 | No |
| 64 / 4 / 512 | 2,3210 | 2,9127 | Sí |
| 128 / 8 / 272 | 2,4242 | 2,9005 | Sí |

¿Por qué la última fila sube en 6ND y baja en el total? Busca `ns_cost` en el entrenador. Para una matriz de lados a ≤ b y r iteraciones, el contador de Newton-Schulz usa 2r a²(2b + a). Al pasar de una matriz de 448 × 544 a dos de 448 × 272 el lado corto baja de 448 a 272 y entra al cuadrado. Aunque agrupemos más matrices, esa parte del optimizador se abarata. El recuento incluye todas las matrices de expertos en cada actualización.

Para conservar la anchura activa del control dentro del límite, el proyecto final toma la cuarta fila. El ancho 272 requiere comprobar el rendimiento y la compatibilidad del núcleo de GPU antes de lanzar una tanda. La tabla demuestra viabilidad aritmética. No mide calidad, tiempo ni memoria máxima.
