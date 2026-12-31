from collections import Counter, defaultdict
from math import log2

frases = ["el tren llega"] * 3 + ["el tren sale",
          "el barco llega", "el barco sale"]
vocabulario = "el tren barco llega sale FIN".split()
cuentas = defaultdict(Counter)


def parejas(frase):
    tokens = ["INICIO", *frase.split(), "FIN"]
    return zip(tokens, tokens[1:])


for frase in frases:
    for previo, actual in parejas(frase):
        cuentas[previo][actual] += 1


def prob(previo, actual, alfa=1.0):
    assert actual in vocabulario and alfa > 0
    fila = cuentas[previo]
    return (fila[actual] + alfa) / (sum(fila.values()) + alfa * len(vocabulario))


def bits(frase):
    costes = [-log2(prob(a, b)) for a, b in parejas(frase)]
    return sum(costes) / len(costes)


for contexto in cuentas:
    assert abs(sum(prob(contexto, t) for t in vocabulario) - 1) < 1e-10
print(prob("tren", "llega"))
print(bits("el tren sale"))
