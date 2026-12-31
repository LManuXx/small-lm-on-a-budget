# 19. Del predictor al asistente

Escribe «¿A qué hora sale el tren?» en un modelo base. Podría continuar con una segunda pregunta, una noticia o una respuesta. Los tres formatos aparecen en textos reales. Para orientar su comportamiento hay que especificar qué clase de continuación buscamos y cómo reconocerla.

## Una demostración enseña un formato

En el ajuste supervisado de instrucciones, conocido como SFT, cada ejemplo contiene una petición y una respuesta deseada. Imagina una aplicación que convierte avisos ferroviarios en fichas.

| Parte | Texto didáctico | ¿Puntuamos estos tokens? |
|---|---|---|
| Instrucción | Extrae la estación y la hora | No |
| Entrada | El tren sale de Lugo a las nueve | No |
| Respuesta | Lugo, 09:00 | Sí |
| Fin de respuesta | EOS | Sí |

La máscara de pérdida controla qué respuestas premiamos. La máscara causal controla qué posiciones podemos consultar. Si ocultáramos la pregunta en la atención, la red perdería justo la evidencia que necesita. Si excluimos la pregunta solo de la pérdida, la respuesta aún puede enviar gradientes a través de sus representaciones.

Divide los datos por familias de avisos. Diez variaciones de la misma plantilla repartidas al azar entre entrenamiento y examen pueden dar una falsa impresión de generalización. Reserva estaciones y formatos nuevos. Incluye avisos sin hora para enseñar a devolver «desconocida».

## Adaptar matrices con LoRA

[Hu y colaboradores](https://arxiv.org/abs/2106.09685) proponen congelar la matriz original W y aprender una corrección BA de rango pequeño. El rango limita cuántas direcciones independientes utiliza la corrección. La predicción se escribe Wx + sB(Ax), donde s controla la escala.

![Una ruta usa doce pesos congelados. La corrección de rango uno aprende siete pesos](img/lora.svg)

En el dibujo A tiene una fila de cuatro pesos y B una columna de tres. Si A = (1, 0, 0, −1), entonces A lee la diferencia entre la primera y la última coordenada. B = (2, 0, −1) distribuye esa diferencia hacia las salidas. Para x = (5, 1, 2, 3) y s = 1 sumamos (4, 0, −2). Con rango uno todas las correcciones son múltiplos de la misma dirección.

Una matriz de 448 × 448 contiene 200.704 pesos. Con rango 8 ajustamos 8 × (448 + 448) = 7.168, un 3,57 % de esa matriz. Todavía hay que almacenar el modelo base y calcular activaciones. Antes de prometer un ahorro de memoria mide pesos, gradientes, estados del optimizador y activaciones por separado.

## Cuando hay dos respuestas razonables

En [DPO](https://arxiv.org/abs/2305.18290) se entrena con una respuesta preferida y otra descartada para el mismo mensaje. Se compara cuánto cambia la logprobabilidad de cada respuesta respecto a un modelo de referencia. Restamos el cambio de la descartada al de la preferida. Una sigmoide convierte ese margen escalado en una preferencia predicha y se penaliza que sea baja.

Si la preferida pasa de −6 a −5 y la descartada de −7 a −7,5, el margen relativo es 1 − (−0,5) = 1,5. Si ambas mejoran una unidad, el margen sigue en cero. Elegir siempre respuestas más largas al etiquetar pares puede enseñar verbosidad en vez de precisión.

**Práctica.** Construye tres pares de igual longitud aproximada, uno con hora equivocada, otro con una estación inventada y otro con formato incorrecto. Define qué error es más grave y pide a dos personas que etiqueten por separado. Sus desacuerdos señalan qué parte de las instrucciones necesita más precisión. Estas actividades son posteriores al preentrenamiento y quedan fuera de la nota MiniGolfo.
