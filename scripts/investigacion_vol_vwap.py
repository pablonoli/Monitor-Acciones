"""Investigación: ¿mejora la estrategia de Pablo si se filtra por volumen y por VWAP anclado (AVWAP)?
Estrategia: círculo verde Strong, ATR% >= 2%, compra en la apertura siguiente, stop = mínimo de 20 ruedas de la señal,
vende la mitad a +2R (stop a la entrada), cierra a las 20 ruedas. Costo 0,15% por lado. Señales desde 2020-01-01.
Filtros de volumen (con datos diarios, a la manera del indicador TAPLOT Vol PPs): distribución, acumulación, U/D, pocket pivot de 10, volumen seco.
Filtros de VWAP: precio sobre el AVWAP mensual, semanal y anclado en el mínimo de 60 ruedas (con precio típico (máx+mín+cierre)/3 de cada día).
Todo se mide con lo que se sabía al cierre de la señal."""
import json
import numpy as np, pandas as pd
import investigacion_circulos as I
from investigacion_retroceso import plan20, INICIO


def extra(x):
    """Indicadores de volumen y de AVWAP, todos calculados con datos hasta el cierre de cada día."""
    c, h, l, v = x["Close"], x["High"], x["Low"], x["Volume"].astype(float)
    cant = c.shift(1)
    avg = v.rolling(50).mean()
    arriba, abajo = c > cant, c < cant
    pos = (c - l) / (h - l).replace(0, np.nan)  # 0 = cierra en el mínimo, 1 = en el máximo
    dist = abajo & (v >= avg) & (pos < 0.5)  # día de baja con volumen alto que cierra en la mitad de abajo
    acc = arriba & (v >= 1.25 * avg) & (pos > 0.5)  # día de suba con volumen alto que cierra en la mitad de arriba
    dist25 = dist.astype(float).rolling(25).sum()
    acc25 = acc.astype(float).rolling(25).sum()
    vup = v.where(arriba, 0.0).rolling(50).sum()
    vdn = v.where(abajo, 0.0).rolling(50).sum()
    ud = vup / vdn.replace(0, np.nan)
    max_dn10 = v.where(abajo).shift(1).rolling(10, min_periods=1).max()  # mayor volumen de un día de baja en las 10 ruedas previas
    pp10 = arriba & (v > max_dn10)
    seco10 = (v / avg).shift(1).rolling(10).min() <= 0.55  # algún día con volumen 45% bajo el promedio en las 10 ruedas previas
    idx = x.index.tz_localize(None) if getattr(x.index, "tz", None) is not None else x.index
    tp = (h + l + c) / 3
    pv = tp * v
    mes = np.array(idx.to_period("M").astype(str)); sem = np.array(idx.to_period("W").astype(str))
    av_m = pv.groupby(mes).cumsum() / v.groupby(mes).cumsum().replace(0, np.nan)
    av_s = pv.groupby(sem).cumsum() / v.groupby(sem).cumsum().replace(0, np.nan)
    lv = l.values; n = len(lv); cpv = np.cumsum(pv.values); cv = np.cumsum(v.values); av60 = np.full(n, np.nan)
    for i in range(59, n):
        a = i - 59 + int(np.argmin(lv[i - 59:i + 1]))
        s = cv[i] - (cv[a - 1] if a > 0 else 0.0)
        if s > 0: av60[i] = (cpv[i] - (cpv[a - 1] if a > 0 else 0.0)) / s
    return dict(dist25=dist25.values, acc25=acc25.values, ud=ud.values, pp10=pp10.values, seco10=seco10.values,
                av_m=av_m.values, av_s=av_s.values, av60=av60)


def est(rs):
    v = np.array(rs, dtype=float); n = len(v)
    if not n: return None
    ee = v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return n, v.mean(), ee, 100 * (v > 0).mean(), v.sum()


def txt(rs):
    e = est(rs)
    if not e: return "sin datos"
    return f"{e[0]:>4} ops | R medio {e[1]:+5.2f} ±{e[2]:4.2f} | ganadoras {e[3]:3.0f}% | R total {e[4]:+7.1f}"


def comparar(L, nombre, ops, f):
    a = [o["R"] for o in ops if f(o)]; b = [o["R"] for o in ops if not f(o)]
    L.append(f"  {nombre}")
    L.append("      cumple    : " + txt(a)); L.append("      no cumple : " + txt(b))
    ea, eb = est(a), est(b)
    if ea and eb and ea[0] > 1 and eb[0] > 1:
        dif = ea[1] - eb[1]; se = float(np.hypot(ea[2], eb[2]))
        L.append(f"      diferencia de R medio: {dif:+5.2f} (z = {dif / se:+4.1f}; con |z| menor que 2 no se distingue del azar)")
    return (ea[1] - eb[1]) / float(np.hypot(ea[2], eb[2])) if ea and eb and ea[0] > 1 and eb[0] > 1 else 0.0


def main():
    d = json.load(open("data/tendencia_acciones.json"))
    simbolos = sorted(d["cedear"].keys())
    bajados = I.bajar(simbolos, inicio="2019-01-01")
    ini = pd.Timestamp(INICIO); ops = []
    for s, x in bajados.items():
        P = I.preparar(x); E = extra(x); f = P["f"]; n = len(f)
        for i in range(210, n - 1):
            if f[i] < ini or not P["verde"][i] or not P["strong"][i] or np.isnan(P["atrp"][i]) or P["atrp"][i] < 0.02: continue
            if any(np.isnan(E[k][i]) for k in ("dist25", "acc25", "ud", "av_m", "av_s", "av60")): continue
            A = plan20(P, i + 1, P["O"][i + 1], P["low20"][i])
            if A is None: continue
            c = P["C"][i]
            ops.append(dict(s=s, f=pd.Timestamp(f[i]).tz_localize(None) if getattr(f[i], "tzinfo", None) else pd.Timestamp(f[i]), R=A[0], dist=E["dist25"][i], acc=E["acc25"][i], ud=E["ud"][i],
                            pp=bool(E["pp10"][i]), seco=bool(E["seco10"][i]), am=bool(c > E["av_m"][i]), asem=bool(c > E["av_s"][i]), a60=bool(c > E["av60"][i]),
                            extm=c / E["av_m"][i] - 1, ext60=c / E["av60"][i] - 1))
    L = [f"VOLUMEN Y VWAP COMO FILTRO. {len(bajados)} acciones con CEDEAR, {len(ops)} señales Strong con ATR% >= 2% desde {INICIO}. Compra en la apertura siguiente. Costo 0,15% por lado.",
         "Plan: stop en el mínimo de 20 ruedas, vende la mitad a +2R (stop a la entrada), cierra a las 20 ruedas. R = ganancia medida en veces el riesgo.",
         "Cada filtro divide las señales en las que lo cumplen y las que no, y compara el R medio. z grande (más de 2,5 en valor absoluto) = diferencia que probablemente no es azar.",
         "Ojo: se prueban muchos filtros a la vez; por azar, alguno puede salir con z cerca de 2. Solo creer en lo que se repite en los dos períodos.",
         "Definiciones (con datos diarios, aproximadas al indicador): distribución = día de baja con volumen >= promedio de 50 ruedas y cierre en la mitad de abajo; acumulación = día de suba con volumen >= 1,25 veces el promedio y cierre en la mitad de arriba;",
         "U/D = volumen de días de suba / volumen de días de baja de 50 ruedas; pocket pivot 10 = día de suba con volumen mayor al de cualquier día de baja de las 10 ruedas previas; volumen seco = algún día de las 10 previas con volumen 45% o más bajo el promedio.",
         "Límites: solo acciones que hoy cotizan (sobreviven), sin dividendos, señales superpuestas de una misma acción cuentan por separado, precios en USD de la acción. Los AVWAP son aproximados (datos diarios, precio típico).", ""]
    L.append("===== TODAS LAS SEÑALES (tu estrategia actual) =====")
    L.append("  " + txt([o["R"] for o in ops])); L.append("")
    zs = []
    L.append("===== VOLUMEN =====")
    L.append("  Distribución en las últimas 25 ruedas (0 a 1 = verde; 2 a 3; 4 a 5 = ámbar; 6 o más = rojo):")
    for nom, a, b in (("0 a 1", -1, 1), ("2 a 3", 1, 3), ("4 a 5", 3, 5), ("6 o más", 5, 99)):
        L.append(f"      {nom:<8}: " + txt([o["R"] for o in ops if a < o["dist"] <= b]))
    L.append("")
    for nom, f in (("Distribución de 3 o menos en 25 ruedas (sin ámbar)", lambda o: o["dist"] <= 3),
                   ("U/D de 50 ruedas mayor que 1 (más volumen en suba que en baja)", lambda o: o["ud"] > 1),
                   ("Acumulación de 3 o más en 25 ruedas", lambda o: o["acc"] >= 3),
                   ("Pocket pivot de 10 el día de la señal", lambda o: o["pp"]),
                   ("Volumen seco en alguna de las 10 ruedas previas", lambda o: o["seco"])):
        zs.append(comparar(L, nom, ops, f)); L.append("")
    L.append("===== VWAP ANCLADO =====")
    for nom, f in (("Precio de cierre sobre el AVWAP mensual", lambda o: o["am"]),
                   ("Precio de cierre sobre el AVWAP semanal", lambda o: o["asem"]),
                   ("Precio de cierre sobre el AVWAP anclado en el mínimo de 60 ruedas", lambda o: o["a60"]),
                   ("Sobre los tres AVWAP a la vez", lambda o: o["am"] and o["asem"] and o["a60"])):
        zs.append(comparar(L, nom, ops, f)); L.append("")
    for nom, clave in (("Distancia del cierre al AVWAP mensual (%)", "extm"), ("Distancia del cierre al AVWAP anclado en el mínimo de 60 ruedas (%)", "ext60")):
        v = np.array([o[clave] for o in ops]); q = np.quantile(v, [1 / 3, 2 / 3])
        L.append(f"  {nom}: cortes en {100 * q[0]:.1f}% y {100 * q[1]:.1f}%")
        for t, (a, b) in zip(["menor tercio", "tercio medio", "mayor tercio"], [(-9e9, q[0]), (q[0], q[1]), (q[1], 9e9)]):
            L.append(f"      {t:<13}: " + txt([o["R"] for o in ops if a < o[clave] <= b]))
        L.append("")
    L.append("===== COMBINACIONES =====")
    for nom, f in (("Distribución <= 3 y U/D > 1", lambda o: o["dist"] <= 3 and o["ud"] > 1),
                   ("Distribución <= 3 y sobre el AVWAP mensual", lambda o: o["dist"] <= 3 and o["am"]),
                   ("Distribución <= 3, U/D > 1 y sobre los tres AVWAP", lambda o: o["dist"] <= 3 and o["ud"] > 1 and o["am"] and o["asem"] and o["a60"])):
        zs.append(comparar(L, nom, ops, f)); L.append("")
    L.append("===== ESTABILIDAD POR PERÍODO (R medio de los que cumplen / los que no cumplen) =====")
    per = (("2020-2022", pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")), ("2023-2026", pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-31")))
    for nom, f in (("Distribución <= 3", lambda o: o["dist"] <= 3), ("U/D > 1", lambda o: o["ud"] > 1), ("Pocket pivot 10", lambda o: o["pp"]),
                   ("Volumen seco previo", lambda o: o["seco"]), ("Sobre AVWAP mensual", lambda o: o["am"]), ("Sobre AVWAP de 60 ruedas", lambda o: o["a60"]),
                   ("Sobre los tres AVWAP", lambda o: o["am"] and o["asem"] and o["a60"])):
        partes = []
        for pn, a, b in per:
            h = [o for o in ops if a <= o["f"] <= b]
            ea = est([o["R"] for o in h if f(o)]); eb = est([o["R"] for o in h if not f(o)])
            partes.append(f"{pn}: " + (f"{ea[1]:+5.2f} ({ea[0]} ops)" if ea else "sin datos") + " / " + (f"{eb[1]:+5.2f} ({eb[0]} ops)" if eb else "sin datos"))
        L.append(f"  {nom:<26}: " + " | ".join(partes))
    L.append("")
    L.append(f"Filtros comparados: {len(zs)}. Con tantas pruebas, uno o dos con |z| cerca de 2 pueden ser casualidad. Los que importan: |z| mayor que 2,5 y mismo signo en los dos períodos.")
    txt_f = "\n".join(L)
    open("data/investigacion_vol_vwap.txt", "w", encoding="utf-8").write(txt_f + "\n"); print(txt_f)


if __name__ == "__main__":
    main()
