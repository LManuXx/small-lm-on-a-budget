// Cada experimento conserva un ejemplo resuelto en el texto para lectura sin JS.
(() => {
    const n = x => x.toLocaleString("es-ES", { maximumFractionDigits: 3 });
    const sigmoid = z => 1 / (1 + Math.exp(-z));
    const labs = {
        bits: ["Probabilidad del token (%)", 1, 100, 1, 25,
            p => n(-Math.log2(p / 100)) + " bits de sorpresa"],
        softmax: ["Diferencia entre logits", -5, 5, .01, 1.1,
            z => "A y B", z => [sigmoid(z), sigmoid(-z)]],
        lr: ["Tasa de aprendizaje", 0, 1.2, .05, .25, eta => {
            const w = 1 + 4 * eta;
            return "Tras un paso desde 1, w = " + n(w) + " · Pérdida = " + n((w - 3) ** 2);
        }],
        flops: ["Parámetros activos (millones)", 20, 100, 1, 50,
            p => n(40000 / p) + " millones de tokens con un 20 % de reserva"],
        copy: ["Peso de la copia (%)", 0, 100, 1, 40,
            p => "Probabilidad de Lugo = " + n(10 + .65 * p) + " %"],
        temp: ["Temperatura", .1, 3, .1, 1, () => "Distribución tras normalizar", t => {
            const a = [.5, .3, .15, .05].map(p => p ** (1 / t));
            return a.map(x => x / a.reduce((s, y) => s + y));
        }],
        kv: ["Secuencias simultáneas", 1, 64, 1, 1,
            b => n(7.8125 * b) + " MiB con GQA · " + n(23.4375 * b) + " MiB con seis grupos KV"],
        hash: ["Filas para cinco claves", 1, 40, 1, 5,
            h => n(h * (1 - (1 - 1/h) ** 5)) + " filas ocupadas en promedio"],
        gate: ["Entrada de la puerta", -6, 6, .1, 0,
            z => "Factor " + n(2 * sigmoid(z)) + " · Salida (" + n(8 * sigmoid(z)) + ", " + n(-4 * sigmoid(z)) + ")"],
        ema: ["Coeficiente fijo β", .8, .9999, .0001, .9,
            b => "Semivida de " + n(Math.log(.5) / Math.log(b)) + " pasos"]
    };
    document.querySelectorAll("[data-lab]").forEach((el, i) => {
        const [title, min, max, step, value, calc, bars] = labs[el.dataset.lab];
        const id = "ensayo-" + i;
        el.innerHTML = '<label for="' + id + '"></label><input type="range" id="' + id +
            '"><output for="' + id + '"></output><div></div><button type="button">Restablecer</button>';
        const [label, slider, result, chart, button] = el.children;
        label.textContent = title;
        Object.assign(slider, {min, max, step, value});
        const draw = () => {
            const x = slider.valueAsNumber;
            result.textContent = slider.value.replace(".", ",") + " → " + calc(x);
            if (bars) chart.replaceChildren(...bars(x).map((p, j) => {
                const row = document.createElement("div");
                const meter = document.createElement("meter");
                meter.value = p;
                const name = "ABCD"[j];
                meter.setAttribute("aria-label", "Opción " + name);
                row.append(name, meter, n(100 * p) + " %");
                return row;
            }));
        };
        slider.oninput = draw;
        button.onclick = () => { slider.value = value; draw(); };
        draw();
    });
})();
