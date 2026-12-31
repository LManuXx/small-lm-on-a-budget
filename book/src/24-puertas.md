# 24. Seminario de atención. Aprender cuándo ignorar una pista

Una cabeza tiene tres posiciones visibles y ninguna contiene información útil. Si sus puntuaciones son iguales, la softmax devuelve un tercio para cada una. Si los tres valores apuntan hacia la misma dirección, la suma conservará esa dirección. ¿Cómo puede decidir la red que prefiere dejar intacto el estado?

## Escoger y regular son operaciones distintas

En [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708) (2025) se comparan más de treinta variantes en modelos densos de 1.700 millones de parámetros y MoE de 15.000 millones. Una puerta sigmoide específica de cada cabeza después de la atención mejora sus resultados y la estabilidad. Los autores estudian también la concentración desproporcionada de atención en ciertas posiciones, denominada *attention sink*, y la extrapolación a secuencias largas.

Una puerta recibe una señal z dependiente de la entrada y devuelve un multiplicador. Si la atención entrega (4, −2) y la puerta vale 0,25, la rama aporta (1, −0,5). Los pesos relativos con que la cabeza leyó las posiciones no cambian. Sí cambia cuánto llega a la siguiente operación. Una conexión residual ofrece otra ruta para conservar la información de entrada.

### Leer la implementación antes de proponer una mejora

En [modeling_r8.py](https://github.com/LManuXx/small-lm-on-a-budget/blob/main/golfo/r8/modeling_r8.py), busca `g.sigmoid()`. R9 ya multiplica cada cabeza por **dos veces** una sigmoide. Los pesos iniciales de la puerta son cero. El multiplicador empieza en 2 × 0,5 = 1 y puede tanto atenuar como amplificar. Cambiar a una sigmoide sin el factor dos reduciría la salida inicial a la mitad. Una comparación directa mezclaría la forma de la puerta con la escala de la rama.

<div class="laboratorio" data-lab="gate"></div>

En el mismo bloque hay otras dos operaciones. Scalable-Softmax multiplica la consulta por un factor aprendido que depende del logaritmo del número de posiciones visibles. Puede cambiar la concentración de la distribución. XSA elimina la componente de la salida paralela al valor propio normalizado. Si el valor propio apunta en la dirección (1, 0), XSA transforma (4, −2) en (0, −2). Multiplicar por una puerta después regula la componente restante.

## Diseñar una ablación interpretable

Empieza con un diseño de cuatro celdas, cruzando XSA activada o desactivada con puerta aprendida o multiplicador fijo uno. Mantén Scalable-Softmax igual en todas. Para cada celda registra BPB por posición en el documento, media del multiplicador por cabeza, proporción de valores próximos a cero y atención al inicio del documento. Compara posiciones de igual longitud visible para evitar confundir el efecto con la máscara.

Si la puerta reduce la atención aparente al comienzo pero empeora el BPB, la imagen más uniforme por sí sola no justifica el cambio. Si mejora solo al pasar de 4.000 tokens, tendría poca aplicación dentro de la ventana de 1.000. Esa longitud ampliada sería un estudio externo al concurso.

**Ejercicio.** Una cabeza tiene salida cero por cancelación de sus valores. ¿Qué se observa al abrir la puerta hasta casi dos? La contribución permanece en cero. Para detectar cabezas útiles mide conjuntamente norma de salida, puerta y cambio de pérdida al intervenir.
