"""Regenera las figuras didácticas con python3 book/tools/curso.py."""
import json
from math import log2
from make_figures import IMG, ROOT, svg, text, line, box, ACCENT, QUIET, GRID

TEAL = "#00665b"
ORANGE = "#a74316"


def save(name, title, body, height):
    header = text(20, 33, title, 19, 650)
    (IMG / f"{name}.svg").write_text(svg(660, height, title, header + "".join(body)))


def diagram(name, title, rows):
    body = []
    for i, row in enumerate(rows):
        y = 52 + i * 86
        width = 650 / len(row)
        for j, pair in enumerate(row):
            x = 5 + width * j
            a, b = pair.split("|")
            body += [box(x+14, y, width-28, 62, j == len(row)-1, "#f2f7f6"),
                     text(x+width/2, y+25, a, 16, 600, TEAL, "middle"),
                     text(x+width/2, y+47, b, 14, anchor="middle")]
            if j:
                body.append(line(f"M{x-13} {y+31}h24", True))
    save(name, title, body, y+78)


def chart(name, title, series, xticks, yticks, label):
    def x(v):
        return 65 + 550*(v-xticks[0])/(xticks[-1]-xticks[0])

    def y(v):
        return 285 - 195*(v-yticks[0])/(yticks[-1]-yticks[0])

    body = []
    for t in yticks:
        body += [line(f"M65 {y(t)}H615", arrow=False, color=GRID),
                 text(55, y(t)+5, str(t).replace(".", ","), 15, anchor="end")]
    for t in xticks:
        body.append(text(x(t), 307, str(t), 14, anchor="middle"))
    for j, (key, data) in enumerate(series.items()):
        c = [TEAL, ORANGE][j]
        body.append(text(65+280*j, 65, key, 16, 600, c))
        body.append(line("M"+" L".join(f"{x(a)} {y(b)}" for a,b in data),
                         arrow=False, color=c, width=3))
        if len(data) < 15:
            for a,b in data:
                body.append(f'<circle cx="{x(a)}" cy="{y(b)}" r="5" fill="{c}"><title>{b:.4f}</title></circle>')
    body.append(text(340, 338, label, 15, fill=QUIET, anchor="middle"))
    save(name, title, body, 355)


def mask():
    body = []
    for i, token in enumerate(["sol", "azul", "EOS", "luna", "roja"]):
        y = 102+43*i
        body += [text(146, y+5, token, 16, anchor="end"),
                 text(205+81*i, 67, token, 16, anchor="middle")]
        for j in range(5):
            visible = j <= i and (i < 2 or j >= 2)
            x = 205+81*j
            body += [box(x-37,y-19,74,38,visible,"#f5f4f1"),
                     text(x,y+6,"sí" if visible else "×",17,600,TEAL if visible else QUIET,"middle")]
    body.append(text(25,330,"Cada fila consulta las columnas. EOS abre un contexto nuevo.",16))
    save("mascara","Qué posiciones puede leer cada token",body,350)


if __name__ == "__main__":
    mask()
    diagram("bpe","Dos fusiones sobre el mismo texto",[
        ["m · a · r|3 piezas","ma · r|fusionar m + a","mar|fusionar ma + r"],
        ["m · a · s|3 piezas","ma · s|también gana ma","ma · s|sin pareja mar"]])
    diagram("fila","De una fila a tres preguntas",[
        ["El|posición 1","sol|posición 2","sale|posición 3","EOS|posición 4"],
        ["El → sol|1 predice 2","sol → sale|2 predice 3","sale → EOS|3 predice 4"]])
    diagram("copia","Dos caminos hasta el mismo token",[
        ["Vocabulario|P(Lugo) = 0,10","Peso 0,60|0,60 × 0,10","Aporta 0,06|6 puntos de 100"],
        ["Copia|P(Lugo) = 0,75","Peso 0,40|0,40 × 0,75","Aporta 0,30|30 puntos de 100"]])
    diagram("residual","Una corrección que conserva las dimensiones",[
        ["Entrada x|(3, 4)","Rama F(x)|(−1, 2)","Suma x + F(x)|(2, 6)"]])
    diagram("rag","Buscar antes de responder",[
        ["Preparación|documentos","Fragmentos|texto y origen","Índice|representaciones"],
        ["Consulta|pregunta","Recuperación|pasajes relevantes","Respuesta|afirmación y cita"]])
    diagram("lora","Una entrada, dos caminos y una suma",[
        ["Entrada|4 coordenadas","W congelada|3 × 4 pesos","Wx|3 coordenadas"],
        ["Misma entrada|4 coordenadas","A reduce a 1|B amplía a 3","B(Ax)|3 coordenadas"]])
    chart("bits","Sorpresa de la respuesta observada",{"Bits por token":[(p,-log2(p/100)) for p in range(1,101)]},[0,25,50,75,100],[0,2,4,6,8],"Probabilidad asignada (%) · sin valor finito en cero")
    chart("pasos","Cómo cambia el error al mover un peso",{"Pérdida (w − 3)²":[(i/10,(i/10-3)**2) for i in range(61)]},[0,1,2,3,4,5,6],[0,3,6,9],"Peso w · ejemplo de una dimensión")
    chart("coste","Un presupuesto de 3 × 10¹⁷ operaciones",{"Millones de tokens":[(n,50000/n) for n in range(20,101)]},[20,40,60,80,100],[0,500,1000,1500,2000,2500],"Millones de parámetros activos · aproximación 6ND")
    cuts = [10,25,50,75,100]
    data = {}
    for model in ["r8","r9"]:
        rows = json.loads((ROOT / "results" / model / "evolucion_bpb.json").read_text())["cortes"]
        assert [int(r["corte"][3:]) for r in rows] == cuts
        data[model.upper()+" · BPB oficial"] = [(t,float(r["ponderado"])) for t,r in zip(cuts,rows)]
    chart("cortes","R9 mantiene la ventaja en los cinco cortes",data,cuts,[0.95,1.05,1.15,1.25,1.3],"Presupuesto consumido (%) · menor BPB es mejor")
    diagram("caminos","Elegir el verbo cambia las opciones de tiempo",[
        ["El tren|inicio","llega · 60 %|se divide por igual","hoy o mañana|30 % cada final"],
        ["El tren|inicio","sale · 40 %|90 % frente a 10 %","hoy o mañana|36 % frente a 4 %"]])
    diagram("ensayo","Qué comparamos en cada fase",[
        ["Desarrollo|varias recetas","Validación|elegir una","Confirmación|semillas nuevas"],
        ["Examen|receta fijada","Resultados|por lengua","Informe|coste e incertidumbre"]])
    diagram("bigramas","Qué sigue a tren con suavizado de Laplace",[
        ["llega|3 casos","3 + 1|4 de 10","40 %|continuación favorita"],
        ["sale|1 caso","1 + 1|2 de 10","20 %|segunda opción"],
        ["Otras 4 piezas|0 casos","0 + 1 por pieza|4 de 10 en total","40 % en total|10 % cada una"]])
    diagram("epocas","Exposición de cada fragmento en dos calendarios",[
        ["A B C D|primera vuelta","A B|media vuelta","6 lecturas|4 textos distintos"],
        ["A A B B|repetición inmediata","C D|textos restantes","6 lecturas|4 textos distintos"]])
    diagram("evaluacion","Dónde se pierden las respuestas correctas",[
        ["Con evidencia|80 preguntas","70 respuestas|10 abstenciones","60 aciertos|10 errores"],
        ["Sin evidencia|20 preguntas","5 respuestas|15 abstenciones","15 aciertos|5 invenciones"]])
    chart("sigmoide","Cómo influye el peso en la probabilidad",{"P(llega) con x = 1 y b = 0":[(i/10,1/(1+2.718281828**(-i/10))) for i in range(-50,51)]},[-5,-3,0,3,5],[0,0.25,0.5,0.75,1],"Peso w · con w = 0 ambas clases reciben la mitad")
    chart("medias","Cuánta memoria queda de una observación",{
        "β = 0,9":[(i,0.9**i) for i in range(101)],
        "β = 0,99":[(i,0.99**i) for i in range(101)]},[0,20,40,60,80,100],[0,0.25,0.5,0.75,1],"Pasos transcurridos · fracción del peso inicial")
