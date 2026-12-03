"""Investigación: ¿conviene descartar las señales con el stop muy lejos?
Misma estrategia de Pablo: círculo verde Strong, ATR% >= 2%, compra en la apertura siguiente, stop = mínimo de 20 ruedas de la señal,
vende la mitad a +2R (stop a la entrada), cierra a las 20 ruedas. Costo 0,15% por lado. Señales desde 2020-01-01.
Agrupa las señales según qué tan lejos queda el stop (% del precio de compra) y mide cada grupo."""
import json
import numpy as np, pandas as pd
import investigacion_circulos as I
from investigacion_retroceso import plan20, INICIO, RIESGO

CORTES = [0.10, 0.15, 0.22, 0.30]  # límites de los grupos (riesgo del stop)
DESCARTES = [0.15, 0.20, 0.25, 0.30, 0.40]


def fila(rs, mot):
    v = np.array(rs, dtype=float)
    if not len(v): return "sin datos"
    ee = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    pm = 100 * np.mean([m == "stop a la entrada" for m in mot])  # llegaron a +2R (vendieron la mitad)
    ps = 100 * np.mean([m == "stop" for m in mot])
    return f"{len(v):>4} ops | R medio {v.mean():+5.2f} ±{ee:4.2f} | ganadoras {100 * (v > 0).mean():3.0f}% | llegan a +2R {pm:3.0f}% | cortan por stop {ps:3.0f}% | R total {v.sum():+7.1f}"


def main():
    d = json.load(open("data/tendencia_acciones.json"))
    simbolos = sorted(d["cedear"].keys())
    datos = {s: I.preparar(x) for s, x in I.bajar(simbolos, inicio="2019-01-01").items()}
    ini = pd.Timestamp(INICIO)
    ops = []
    for s, P in datos.items():
        f = P["f"]; n = len(f)
        for i in range(210, n - 1):
            if f[i] < ini or not P["verde"][i] or not P["strong"][i] or np.isnan(P["atrp"][i]) or P["atrp"][i] < 0.02: continue
            stop = P["low20"][i]; ent = P["O"][i + 1]
            A = plan20(P, i + 1, ent, stop)
            if A is None: continue
            ops.append(dict(s=s, f=f[i], R=A[0], mot=A[2], riesgo=(ent - stop) / ent, ret=A[1]))
    L = [f"RIESGO DEL STOP. {len(datos)} acciones con CEDEAR, {len(ops)} señales Strong con ATR% >= 2% desde {INICIO}. Compra en la apertura siguiente. Costo 0,15% por lado.",
         "Plan: stop en el mínimo de 20 ruedas, vende la mitad a +2R (stop a la entrada), cierra a las 20 ruedas.",
         "R = ganancia o pérdida medida en veces el riesgo (1R = lo que pierdo si salta el stop). Con el 1% de riesgo fijo, 1R = $40.000.",
         "Límites: solo acciones que hoy cotizan (sobreviven), sin dividendos, señales superpuestas de una misma acción cuentan por separado, precios en USD de la acción.", ""]
    L.append("===== POR GRUPOS DE DISTANCIA DEL STOP (% del precio de compra) =====")
    lim = [0.0] + CORTES + [9.0]
    nombres = ["hasta 10%", "10% a 15%", "15% a 22%", "22% a 30%", "más de 30%"]
    for nom, a, b in zip(nombres, lim[:-1], lim[1:]):
        h = [x for x in ops if a < x["riesgo"] <= b]
        L.append(f"  {nom:<11}: " + fila([x["R"] for x in h], [x["mot"] for x in h]))
    L.append("")
    L.append("===== DESCARTANDO LAS SEÑALES CON STOP MÁS LEJOS QUE… (lo que te quedaría) =====")
    L.append("  (R total = suma de R de todas las operaciones que quedan: es lo que importa si operás todas)")
    L.append("  sin descartar: " + fila([x["R"] for x in ops], [x["mot"] for x in ops]))
    for t in DESCARTES:
        h = [x for x in ops if x["riesgo"] <= t]
        L.append(f"  hasta {100 * t:.0f}%".ljust(15) + ": " + fila([x["R"] for x in h], [x["mot"] for x in h]))
    L.append("")
    L.append("===== ESTABILIDAD POR PERÍODO =====")
    for nom, a, b in (("2020-2022", "2020-01-01", "2022-12-31"), ("2023-2026", "2023-01-01", "2026-12-31")):
        L.append(f"  {nom}:")
        for g, (x0, x1) in (("hasta 15%", (0, 0.15)), ("15% a 30%", (0.15, 0.30)), ("más de 30%", (0.30, 9))):
            h = [x for x in ops if pd.Timestamp(a) <= x["f"] <= pd.Timestamp(b) and x0 < x["riesgo"] <= x1]
            L.append(f"      {g:<11}: " + fila([x["R"] for x in h], [x["mot"] for x in h]))
    L.append("")
    L.append("===== RETORNO DE LA ACCIÓN (sin medir en R), por grupo: ¿suben más las de stop lejano? =====")
    for nom, a, b in zip(nombres, lim[:-1], lim[1:]):
        h = [x["ret"] for x in ops if a < x["riesgo"] <= b]
        if h: L.append(f"  {nom:<11}: {len(h):>4} ops | retorno medio por operación {100 * np.mean(h):+5.1f}% | mediano {100 * np.median(h):+5.1f}%")
    txt = "\n".join(L)
    open("data/investigacion_riesgo.txt", "w", encoding="utf-8").write(txt + "\n"); print(txt)


if __name__ == "__main__":
    main()
