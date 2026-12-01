"""Investigación: ¿conviene comprar en la apertura siguiente a la señal, o esperar un retroceso?
Universo: acciones con CEDEAR de data/tendencia_acciones.json. Señales desde 2020-01-01. Costo 0,15% por lado.
Estrategia de Pablo: círculo verde Strong con ATR% >= 2%; stop = mínimo de 20 ruedas al momento de la señal; vende la mitad a +2R y sube el stop a la entrada; cierra todo a las 20 ruedas de la compra.
Variantes de entrada: A) apertura siguiente (la actual) | B) orden límite más abajo, válida 5 ruedas; si no se ejecuta, no se compra.
Además mide si las señales más «estiradas» rinden peor."""
import json, sys
import numpy as np, pandas as pd
import investigacion_circulos as I

COSTO = I.COSTO
DIAS = 20
VENTANA = 5
INICIO = "2020-01-01"
RIESGO = 40000  # pesos por operación (1% de $4.000.000)


def plan20(P, e, ent, stop):
    """Compra en la rueda e al precio ent. Devuelve (R, retorno neto, motivo) o None si todavía no terminó."""
    if not (0 < stop < ent): return None
    R = ent - stop; obj = ent + 2 * R; sc = stop; mitad = False; rm = None; n = len(P["C"])
    neto = lambda a, b: b * (1 - COSTO) / (a * (1 + COSTO)) - 1
    for j in range(e, min(n, e + DIAS)):
        o, hi, lo = P["O"][j], P["H"][j], P["L"][j]
        if lo <= sc:
            px = min(sc, o) if j > e else sc
            rr = neto(ent, px)
            if mitad: ret = 0.5 * rm + 0.5 * rr; return (ret / (R / ent), ret, "stop a la entrada")
            return (rr / (R / ent), rr, "stop")
        if not mitad and hi >= obj:
            px = max(obj, o) if j > e else obj
            rm = neto(ent, px); mitad = True; sc = ent
    if n - e < DIAS: return None  # todavía abierta
    j = e + DIAS - 1; rr = neto(ent, P["C"][j])
    ret = 0.5 * rm + 0.5 * rr if mitad else rr
    return (ret / (R / ent), ret, "20 ruedas")


def limite(P, i, nivel, stop):
    """Orden de compra a nivel `nivel`, válida VENTANA ruedas desde i+1. Devuelve (rueda, precio) o None."""
    n = len(P["C"])
    for j in range(i + 1, min(n, i + 1 + VENTANA)):
        if P["O"][j] <= stop: return None
        if P["L"][j] <= nivel:
            return j, min(nivel, P["O"][j])
    return None


def stats(rs):
    v = np.array(rs, dtype=float)
    if not len(v): return "sin datos"
    ee = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return f"R medio {v.mean():+5.2f} ±{ee:4.2f} | ganadoras {100 * (v > 0).mean():3.0f}% | {RIESGO * v.mean():+9,.0f} $ por operación".replace(",", ".")


def main():
    d = json.load(open("data/tendencia_acciones.json"))
    simbolos = sorted(d["cedear"].keys())
    datos = {s: I.preparar(x) for s, x in I.bajar(simbolos, inicio="2019-01-01").items()}
    ini = pd.Timestamp(INICIO)
    senales = []
    for s, P in datos.items():
        f = P["f"]; n = len(f); H = pd.Series(P["H"]); techo = H.shift(1).rolling(20).max().values
        for i in range(210, n - 1):
            if f[i] < ini or not P["verde"][i] or np.isnan(P["atrp"][i]) or P["atrp"][i] < 0.02: continue
            stop = P["low20"][i]
            A = plan20(P, i + 1, P["O"][i + 1], stop)
            if A is None: continue
            c = P["C"][i]; atr = P["atrp"][i] * c
            niveles = {"B1 -0,5 ATR": c - 0.5 * atr, "B2 -1 ATR": c - 1.0 * atr, "B3 -3%": c * 0.97, "B4 -5%": c * 0.95, "B5 vuelve al techo roto": techo[i]}
            var = {}
            for k, nv in niveles.items():
                r = None
                if nv > stop:
                    ll = limite(P, i, nv, stop)
                    if ll: r = plan20(P, ll[0], ll[1], stop)
                var[k] = r
            senales.append(dict(s=s, f=f[i], strong=bool(P["strong"][i]), A=A, var=var,
                                ext50=c / P["sma50"][i] - 1, gap=P["O"][i + 1] / c - 1, ext_techo=(c - techo[i]) / atr,
                                riesgo_pct=(P["O"][i + 1] - stop) / P["O"][i + 1]))
    L = [f"ENTRAR EN LA APERTURA O ESPERAR UN RETROCESO. {len(datos)} acciones con CEDEAR, señales desde {INICIO}, ATR% >= 2%. Costo {100 * COSTO:.2f}% por lado.",
         f"Plan: stop en el mínimo de 20 ruedas de la señal, vende la mitad a +2R (stop a la entrada), cierra a las {DIAS} ruedas. Órdenes límite válidas {VENTANA} ruedas.",
         f"Ejemplo en pesos: capital $4.000.000, riesgo 1% = ${RIESGO:,}".replace(",", ".") + " por operación; «$ por operación» = R medio × 40.000.",
         "Límites: solo acciones que hoy cotizan (sobreviven), sin dividendos, señales superpuestas de una misma acción cuentan por separado, precios en USD de la acción (sin dólar CCL).", ""]
    for nom, g in [("STRONG + ATR>=2% (tu estrategia)", [x for x in senales if x["strong"]]), ("VERDE (Strong o no) + ATR>=2%", senales)]:
        L.append(f"===== {nom}: {len(g)} señales =====")
        L.append("  A) apertura siguiente (actual)      : " + stats([x["A"][0] for x in g]))
        for k in ["B1 -0,5 ATR", "B2 -1 ATR", "B3 -3%", "B4 -5%", "B5 vuelve al techo roto"]:
            ll = [x for x in g if x["var"][k]]; no = [x for x in g if not x["var"][k]]
            if not ll: L.append(f"  {k}: nunca se ejecutó"); continue
            L.append(f"  {k:<24}: se ejecuta en {100 * len(ll) / len(g):3.0f}% ({len(ll)}) | " + stats([x["var"][k][0] for x in ll]))
            L.append(f"      esas mismas con A (apertura)   : " + stats([x["A"][0] for x in ll]))
            L.append(f"      las que NO se ejecutaron con A : " + (stats([x["A"][0] for x in no]) if no else "ninguna"))
            L.append(f"      R por señal (no ejecutadas = 0): {np.sum([x['var'][k][0] for x in ll]) / len(g):+5.2f}  contra A: {np.mean([x['A'][0] for x in g]):+5.2f}")
        L.append("")
    L.append("===== ¿RINDEN PEOR LAS SEÑALES MÁS ESTIRADAS? (compra en la apertura, tu estrategia con Strong) =====")
    g = [x for x in senales if x["strong"]]
    for nom, clave in (("Cierre sobre la media de 50 (%)", "ext50"), ("Distancia al techo roto, en ATR", "ext_techo"), ("Gap de apertura vs cierre (%)", "gap"), ("Riesgo del stop (% del precio)", "riesgo_pct")):
        v = np.array([x[clave] for x in g]); q = np.quantile(v, [1 / 3, 2 / 3])
        L.append(f"  {nom}: cortes en {q[0]:.3f} y {q[1]:.3f}")
        for t, (a, b) in zip(["menor tercio", "tercio medio", "mayor tercio"], [(-9e9, q[0]), (q[0], q[1]), (q[1], 9e9)]):
            h = [x["A"][0] for x in g if a < x[clave] <= b]
            L.append(f"      {t:<13}: {len(h):>4} ops | " + stats(h))
    L.append("")
    L.append("===== ESTABILIDAD POR PERÍODO (Strong + ATR>=2%) =====")
    for nom, a, b in (("2020-2022", "2020-01-01", "2022-12-31"), ("2023-2026", "2023-01-01", "2026-12-31")):
        h = [x for x in g if pd.Timestamp(a) <= x["f"] <= pd.Timestamp(b)]
        L.append(f"  {nom}: {len(h)} señales | A: " + stats([x["A"][0] for x in h]))
        for k in ["B1 -0,5 ATR", "B3 -3%", "B5 vuelve al techo roto"]:
            ll = [x for x in h if x["var"][k]]
            if ll: L.append(f"      {k:<24} se ejecuta {100 * len(ll) / len(h):3.0f}% | " + stats([x["var"][k][0] for x in ll]) + f" | R por señal {np.sum([x['var'][k][0] for x in ll]) / len(h):+5.2f}")
    txt = "\n".join(L)
    open("data/investigacion_retroceso.txt", "w", encoding="utf-8").write(txt + "\n"); print(txt)


if __name__ == "__main__":
    main()
