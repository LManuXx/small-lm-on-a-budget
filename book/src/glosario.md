# Glosario

| Término | Significado |
| --- | --- |
| Ablación | Entrenamiento idéntico a uno de referencia salvo en una pieza, para medir cuánto aporta |
| Activación | Función no lineal entre multiplicaciones de matrices (ReLU, ReLU², xIELU) |
| AdamW | Optimizador estándar que adapta el paso a cada parámetro |
| Atención | Mecanismo por el que cada token recoge información de los tokens anteriores |
| Backout | Resta aprendida del estado de una capa intermedia antes de la cabeza de salida |
| BPB | Bits por byte: información que le falta al modelo para adivinar el texto, repartida por byte. Más bajo es mejor |
| BPB ponderado | Nota oficial: 40 % castellano y 20 % cada una de catalán, gallego y euskera |
| BPE | Método para construir el tokenizador fusionando las parejas de piezas más frecuentes |
| Cabeza (de atención) | Una de las búsquedas paralelas dentro de la atención |
| Cabeza de salida | Matriz final que convierte el vector de cada token en logits |
| Canónico (id) | Id compartido por variantes de un token: mayúsculas, espacio delante |
| Causalidad | Regla de que una predicción solo puede usar tokens anteriores |
| Checkpoint | Copia del modelo guardada durante el entrenamiento |
| Contexto | Número de tokens anteriores que el modelo puede ver: 1.000 en la competición |
| Copia (puntero de) | Rama que asigna probabilidad a tokens ya vistos en el documento |
| Embedding | Tabla con un vector por token |
| EMA | Media móvil de los pesos; es la versión que se guarda y evalúa |
| Entropía cruzada | Cálculo de la pérdida: media de −log de la probabilidad dada al token correcto |
| `<eos>` | Token que marca el fin de un documento |
| Experto | Uno de los MLP pequeños de un MoE |
| FLOP | Una operación aritmética con decimales |
| GQA | Atención en la que varias cabezas de consulta comparten claves y valores |
| Gradiente | Vector de derivadas parciales de la pérdida con respecto a los parámetros |
| Hash (tabla) | Tabla en la que la fila se calcula a partir de la clave con una fórmula; dos claves pueden caer en la misma fila (colisión) |
| LLM | *Large Language Model*: modelo de lenguaje grande |
| Logit | Puntuación sin normalizar de cada token, antes de la softmax |
| Lote (*batch*) | Grupo de ejemplos usado en cada actualización |
| mBPB | Milésima de BPB |
| Micro-lote | Parte de un lote que se procesa de una vez en la GPU |
| MLP | Parte del bloque que procesa cada token por separado |
| MoE | *Mixture of Experts*: varios expertos y un enrutador que elige cuáles usa cada token |
| Muon | Optimizador que ortogonaliza el gradiente de cada matriz antes de aplicarlo |
| N-grama | Secuencia de N tokens seguidos (bigrama = 2, trigrama = 3) |
| Nat | Unidad de información con logaritmo natural; 1 nat = 1,44 bits |
| NorMuon | Variante de Muon con normalización adicional |
| Parámetro | Número ajustable del modelo |
| Parámetros activos | Los que trabajan para cada token; en un MoE, menos que el total |
| Pérdida (*loss*) | Media de la sorpresa del modelo ante los tokens reales |
| PLE | *Per-Layer Embeddings*: cada capa recibe su propia lectura de la memoria |
| Residual (conexión) | Cada bloque suma una corrección al vector en lugar de sustituirlo |
| RMSNorm | Normalización por la raíz de la media de cuadrados, con estabilización numérica |
| RoPE | Codificación de la posición mediante rotaciones de consultas y claves |
| Semilla | Número que fija el azar inicial; repetir con otra semilla mide el ruido |
| Softmax | Función que convierte logits en probabilidades que suman 100 % |
| Tasa de aprendizaje | Tamaño de cada paso de actualización |
| Token | Trozo de texto que el modelo lee como una unidad |
| Tokenizador | Programa que corta el texto en tokens |
| Transformer | Arquitectura de bloques con atención y MLP en la que se basan los LLM |
| Validación interna | Medida propia con textos no usados en entrenamiento, para comparar variantes |
| Vector | Lista de números que representa un token |
| WSD | Calendario de tasa de aprendizaje: calentamiento, fase estable y bajada final |
| xIELU | Función de activación con parámetros aprendidos |
| z-loss | Penalización que evita que los logits crezcan demasiado |

## Laboratorios y seminario

| Término | Significado |
|---|---|
| Bigrama | Dos piezas consecutivas. Un predictor de bigramas usa la primera para estimar la segunda |
| Bootstrap | Remuestreo con reemplazo para explorar la variabilidad de una estimación |
| Caché KV | Claves y valores conservados para reutilizarlos durante la generación |
| Calibración | Correspondencia entre la confianza anunciada y la frecuencia de acierto |
| Colisión | Dos claves distintas acceden a la misma fila de una tabla |
| Corpus | Conjunto de textos utilizado para entrenar o evaluar |
| DPO | Entrenamiento con preferencias entre respuestas y un modelo de referencia |
| Dropout | Desactivación aleatoria de componentes durante el entrenamiento |
| Época | Una pasada por el conjunto de entrenamiento |
| Inferencia | Uso de los pesos aprendidos para calcular predicciones |
| Latencia | Tiempo que transcurre hasta obtener un resultado |
| LoRA | Adaptación mediante una corrección matricial de rango reducido |
| MoE top-k | Selección de k expertos enrutados por token |
| Perplejidad | Exponencial de la pérdida media en nats por token |
| Prefill | Procesamiento inicial de los tokens de entrada antes de generar |
| RAG | Generación condicionada por pasajes recuperados de una colección |
| SFT | Ajuste supervisado a partir de demostraciones de respuestas deseadas |
| Sigmoide | Función que lleva una puntuación real al intervalo entre cero y uno |
| Temperatura | Divisor positivo de los logits que regula la concentración de probabilidades |
