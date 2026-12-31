from math import exp, log

datos = [(1, 1)] * 3 + [(1, 0)] + [(-1, 0)] * 3 + [(-1, 1)]


def paso(w, b):
    coste = dw = db = 0.0
    for x, y in datos:
        p = 1 / (1 + exp(-(w*x + b)))
        coste -= log(p if y else 1-p)
        dw += (p-y)*x
        db += p-y
    n = len(datos)
    return coste/n, dw/n, db/n


w = b = 0.0
h = 1e-5
numerico = (paso(w+h, b)[0] - paso(w-h, b)[0]) / (2*h)
assert abs(numerico - paso(w, b)[1]) < 1e-7
print(paso(w, b))
for _ in range(100):
    perdida, dw, db = paso(w, b)
    w -= 0.5*dw
    b -= 0.5*db
print(w, b, paso(w, b)[0])
