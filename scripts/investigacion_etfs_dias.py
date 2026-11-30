"""Investigación ETFs, parte 2: ¿cambia algo si los «20 días» son otros?
Dos números distintos que hoy valen 20:
  (a) DÍAS DEL TECHO / STOP: el círculo verde exige romper el máximo de N ruedas, y el stop va en el mínimo de esas mismas N ruedas.
  (b) DÍAS MÁXIMOS DE LA OPERACIÓN: se cierra todo en esa rueda (hoy la 20).
Regla de entrada probada: círculo verde común + ATR >= 1% (la que mejor anduvo en ETFs en investigacion_etfs.py). Entrada: apertura siguiente. Mitad en +2R con stop a la entrada. Costo 0,15% por lado.
Grupos: tus 14 ETFs y el grupo ampliado (igual que investigacion_etfs.py). Señales desde 2020-01-01. Resultado: data/investigacion_etfs_dias.txt"""
import numpy as np, pandas as pd
import investigacion_circulos as I
import investigacion_etfs as E

NS = [10, 20, 40, 55]
HS = [10, 20, 40, 60]
CORTE = pd.Timestamp("2023-01-01")


def preparar_n(x, N):
    c, h, l, v = x["Close"], x["High"], x["Low"], x["Volume"]
    techo = h.shift(1).rolling(N).max()
    mom = c.diff(); z = (mom - mom.rolling(50).mean()) / mom.rolling(50).std(ddof=0)
    sma200 = c.rolling(200).mean()
    verde = (c > techo) & (c.shift(1) <= techo.shift(1)) & (z > 1.5) & (c > sma200)
    cant = c.shift(1)
    tr = pd.concat([h - l, (h - cant).abs(), (l - cant).abs()], axis=1).max(axis=1)
    atrp = (tr / c).rolling(14).mean()
    return dict(O=x["Open"].values, H=h.values, L=l.values, C=c.values, f=x.index, verde=verde.values, atrp=atrp.values, low=l.rolling(N).min().values, sma200=sma200.values)


def plan(P, e, stop, maxr):
    ent = P["O"][e]
    if not (0 < stop < ent): return None
    R = ent - stop; obj = ent + 2 * R; sc = stop; mitad = False; rm = 0.0; n = len(P["C"])
    last = min(n, e + maxr) - 1
    for j in range(e, last + 1):
        o, hi, lo = P["O"][j], P["H"][j], P["L"][j]
        if lo <= sc:
            rr = I.neto(ent, min(sc, o))
            return (0.5 * rm + 0.5 * rr if mitad else rr), False
        if not mitad and hi >= obj:
            rm = I.neto(ent, max(obj, o)); mitad = True; sc = ent
    rr = I.neto(ent, P["C"][last])
    return (0.5 * rm + 0.5 * rr if mitad else rr), (last == n - 1 and n - e < maxr)


def filas(datos):
    sen, base = [], []
    for s, x in datos.items():
        for N in NS:
            P = preparar_n(x, N); n = len(P["f"])
            for i in range(210, n - 1):
                if P["f"][i] < E.DESDE or np.isnan(P["atrp"][i]) or np.isnan(P["sma200"][i]) or np.isnan(P["low"][i]): continue
                es_sen = bool(P["verde"][i]) and P["atrp"][i] >= 0.01
                es_base = P["C"][i] > P["sma200"][i] and i % 3 == 0
                if not (es_sen or es_base): continue
                e = i + 1; ent = P["O"][e]; stop = P["low"][i]
                for H in HS:
                    res = plan(P, e, stop, H)
                    if res is None or res[1]: continue
                    fila = (s, N, H, P["f"][i], res[0], res[0] / ((ent - stop) / ent))
                    if es_sen: sen.append(fila)
                    if es_base: base.append(fila)
    cols = ["s", "N", "H", "f", "ret", "r"]
    return pd.DataFrame(sen, columns=cols), pd.DataFrame(base, columns=cols)


def tabla(df, titulo, celda, L):
    L.append(titulo)
    L.append(f"{'techo/stop (días)':<18}| " + " | ".join(f"{'máx. ' + str(h) + ' días':>20}" for h in HS))
    for N in NS:
        fila = []
        for H in HS:
            g = df[(df["N"] == N) & (df["H"] == H)]
            fila.append(f"{celda(g):>20}" if len(g) else f"{'—':>20}")
        L.append(f"{N:<18}| " + " | ".join(fila))
    L.append("")


def informe(nombre, datos, L):
    sen, base = filas(datos)
    L += [f"=================== {nombre} ({len(datos)} ETFs) ===================", ""]
    tabla(sen, "R MEDIO (operaciones) — círculo verde común + ATR >= 1%", lambda g: f"{g['r'].mean():+.2f} ({len(g)})", L)
    tabla(sen, "GANADORAS", lambda g: f"{100 * (g['ret'] > 0).mean():.0f}%", L)
    tabla(sen, "R MEDIO 2020-22 / 2023-26 (¿es estable?)", lambda g: f"{g[g['f'] < CORTE]['r'].mean():+.2f} / {g[g['f'] >= CORTE]['r'].mean():+.2f}", L)
    tabla(base, "LÍNEA DE BASE: R medio de comprar cualquier día sobre la SMA 200 (1 de cada 3 días), mismo stop y mismos días", lambda g: f"{g['r'].mean():+.2f}", L)
    # ventaja sobre la línea de base
    b = base.groupby(["N", "H"])["r"].mean()
    s = sen.groupby(["N", "H"])["r"].mean()
    L.append("VENTAJA SOBRE LA LÍNEA DE BASE (R medio de la regla menos R medio de la base)")
    L.append(f"{'techo/stop (días)':<18}| " + " | ".join(f"{'máx. ' + str(h) + ' días':>20}" for h in HS))
    for N in NS:
        L.append(f"{N:<18}| " + " | ".join(f"{(s.get((N, H), np.nan) - b.get((N, H), np.nan)):>+20.2f}" for H in HS))
    L.append("")


def main():
    todos = E.bajar_uno(E.TUS + E.EXTRA)
    ult = max(x.index[-1] for x in todos.values())
    L = [f"ETFs, PARTE 2: ¿CAMBIAN LOS «20 DÍAS»? Señales desde {E.DESDE.date()} hasta {ult.date()}.",
         "Filas: días del techo (el verde rompe el máximo de N ruedas) y del stop (mínimo de esas N ruedas). Columnas: días máximos de la operación (se cierra todo en esa rueda). Hoy tu sistema usa 20 y 20.",
         "R medio = ganancia promedio por operación medida en veces el riesgo (1R = $40.000 con capital $4.000.000 y 1%). Entre paréntesis: cantidad de operaciones.",
         "LÍMITES: (1) se prueban 16 combinaciones sobre los mismos datos, y siempre alguna sale mejor por casualidad (sesgo de selección); (2) solo ETFs que existen hoy; (3) operaciones superpuestas y correlacionadas (muchos ETFs dan señal el mismo día); (4) diferencias menores a 0,05 R o a 15 puntos de ganadoras pueden ser casualidad; (5) sin impuestos ni tipo de cambio.", ""]
    informe("TUS 14 ETFs", {s: x for s, x in todos.items() if s in E.TUS}, L)
    informe("GRUPO AMPLIADO", todos, L)
    txt = "\n".join(L)
    open("data/investigacion_etfs_dias.txt", "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
