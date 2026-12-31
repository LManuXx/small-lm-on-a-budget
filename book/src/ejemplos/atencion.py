from math import exp, sqrt


def cabeza(vectores, documentos):
    # Q = K = V para poder seguir la cuenta sin matrices aprendidas.
    resultado = []
    for i, q in enumerate(vectores):
        visibles = [vectores[j] for j in range(i+1)
                    if documentos[j] == documentos[i]]
        scores = [sum(a*b for a, b in zip(q, k))/sqrt(len(q))
                  for k in visibles]
        mayor = max(scores)
        pesos = [exp(s-mayor) for s in scores]
        resultado.append([sum(w*v[d] for w, v in zip(pesos, visibles))
                          / sum(pesos) for d in range(len(q))])
    return resultado


x = [(1, 0), (0, 1), (0, 0), (2, 1), (1, 2)]
doc = [0, 0, 1, 1, 1]
base = cabeza(x, doc)
assert cabeza(x[:-1] + [(9, 9)], doc)[:4] == base[:4]
assert cabeza([(8, 8)] + x[1:], doc)[2:] == base[2:]
print(base)
