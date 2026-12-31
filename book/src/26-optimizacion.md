# 26. Seminario de optimización. ¿Cuánto pasado conservar?

Un gradiente estima qué cambio bajaría la pérdida cerca de los pesos actuales. Si los siguientes lotes difieren mucho, confiar solo en la última observación produce movimientos erráticos. Confiar demasiado en el pasado también tiene un precio cuando cambia la dirección útil.

## Dos escalas de tiempo

Una media exponencial actualiza m con βm + (1 − β)g, donde g es el gradiente reciente. Si m vale 1 y llega g = −1, con β = 0,9 la media queda en 0,8. Con β = 0,99 queda en 0,98. Al repetir gradientes negativos, la primera cambia de signo antes. El peso relativo de una observación pasada se reduce a la mitad tras ln(0,5)/ln(β) actualizaciones si β permanece fijo.

![Tras cien pasos queda cerca del 37 % con beta 0,99 y casi nada con 0,9](img/medias.svg)

<div class="laboratorio" data-lab="ema"></div>

[The AdEMAMix Optimizer](https://arxiv.org/abs/2409.03137) (Pagliardini y colaboradores, 2024) combina una media rápida de gradientes con otra lenta. Adam ya guarda un promedio de gradientes al cuadrado para ajustar la escala. La nueva media lenta conserva el **signo** de las observaciones, a diferencia de ese promedio cuadrático. La EMA de pesos del capítulo 6 promedia parámetros para evaluar y opera sobre otra magnitud.

### Leer la receta de R9

Abre [train_r8.py](https://github.com/LManuXx/small-lm-on-a-budget/blob/main/golfo/r8/train_r8.py) y localiza las clases `Optim` y `AdEMAMix`. Primero se separan los pesos que usa Muon. Entre los restantes, la opción `--ademamix-denso` reserva la mezcla para grupos densos elegibles. La media lenta se guarda en bfloat16, un formato de dos bytes. Su peso crece gradualmente hasta el alfa configurado. También evoluciona el coeficiente de memoria.

El valor objetivo de β lento se calcula como 1 − 2/pasos. Para 7.812 pasos obtenemos aproximadamente 0,999744. Si fuese constante desde el principio, la semivida sería de unos 2.707 pasos. Para una prueba de 234 pasos, el objetivo sería 0,99145 y la semivida constante equivalente rondaría 81 pasos. Como el coeficiente cambia durante la ejecución, esas cifras describen el valor final y no la historia completa.

## ¿Por qué no aplicar el mismo método a todas las matrices?

[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025) estudia cómo extender Muon a entrenamientos mayores y destaca la regularización de pesos y la escala efectiva de actualización. Muon trata la actualización como una matriz y aproxima una transformación que iguala el peso de sus direcciones singulares. Como intuición, una matriz diagonal con entradas 10 y 1 amplifica diez veces más una dirección. Su factor polar ideal tiene entradas 1 y 1. Las iteraciones aproximadas y los factores de escala de una receta real modifican ese ejemplo.

Un vector de sesgos y una tabla cuyas filas se consultan de manera muy desigual presentan otras geometrías de actualización. Que R9 separe grupos ofrece una hipótesis útil. Para demostrar que las tablas causan inestabilidad haría falta comparar expresamente su tratamiento.

## Plan de contraste

Fija arquitectura y mosaico. Mantén Muon en los mismos parámetros. Compara AdamW para el resto, AdEMAMix solo en los grupos densos y una tercera variante que incorpore además las tablas. Registra por grupo la norma de la actualización dividida por la norma del peso, con un mínimo positivo en el denominador. Examina filas frecuentes y raras por separado. Anota también memoria máxima, pérdidas no finitas y pasos de reanudación.

**Pregunta para defender en público.** Si una versión gana al 10 % y empata al final, ¿ha servido de algo? Para el objetivo oficial importa el último corte. Para un equipo que descarta variantes en pruebas cortas, cambiar la velocidad inicial puede alterar qué ideas sobreviven. Guarda ambas conclusiones por separado.
