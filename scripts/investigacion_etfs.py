"""Investigación: ¿qué regla de entrada sirve para ETFs? (la regla actual: círculo Strong + ATR % >= 2% casi no da señales en ETFs).
Misma entrada y mismo plan que en tu sistema: compra en la apertura siguiente a la señal, stop en el mínimo de 20 ruedas, vende la mitad en +2R y sube el stop al precio de compra, cierra todo en la rueda 20. Costo 0,15% por lado.
Se compara contra «comprar cualquier día con cierre sobre la SMA 200» (línea de base, mismo plan).
Dos grupos: tus 14 ETFs del dashboard y un grupo ampliado (~60 ETFs líquidos) para tener más señales. Señales desde 2020-01-01.
Resultado: data/investigacion_etfs.txt"""
import sys
import numpy as np, pandas as pd, yfinance as yf
import investigacion_circulos as I

TUS = ["SPY", "QQQ", "DIA", "IWM", "EEM", "EWZ", "FXI", "GLD", "SLV", "XLE", "XLF", "SOXX", "ARKK", "IBIT"]
EXTRA = ["XLK", "XLV", "XLY", "XLP", "XLU", "XLI", "XLB", "XLRE", "XLC", "SMH", "XBI", "IBB", "KRE", "XHB", "ITA", "GDX", "GDXJ", "USO", "UNG", "URA", "TAN", "ICLN",
         "KWEB", "EWJ", "EWY", "EWT", "EWW", "EWG", "EWH", "INDA", "VNQ", "TLT", "HYG", "LQD", "EFA", "VTI", "MDY", "IJR", "IVV", "VOO", "RSP", "MTUM", "QUAL",
         "IGV", "XME", "XOP", "OIH", "COPX", "PICK", "DBC"]
DESDE = pd.Timestamp("2020-01-01")
MAXR = 20
RIESGO_ARS = 40000  # capital 4.000.000 x 1%

VARIANTES = [
    ("0. TU REGLA HOY: Strong + ATR >= 2%", lambda r: r["strong"] and r["atrp"] >= 0.02),
    ("1. Strong, cualquier ATR", lambda r: r["strong"]),
    ("2. Strong + ATR >= 1,5%", lambda r: r["strong"] and r["atrp"] >= 0.015),
    ("2b. Strong + ATR >= 1%", lambda r: r["strong"] and r["atrp"] >= 0.01),
    ("3. Verde + volumen > 1,5x + ATR >= 1%", lambda r: r["verde"] and r["vr"] > 1.5 and r["atrp"] >= 0.01),
    ("4. Verde + Z > 2,5 (sin pedir volumen) + ATR >= 1%", lambda r: r["verde"] and r["z"] > 2.5 and r["atrp"] >= 0.01),
    ("5. Verde común + ATR >= 1%", lambda r: r["verde"] and r["atrp"] >= 0.01),
    ("6. Verde común, cualquier ATR", lambda r: r["verde"]),
]


def bajar_uno(simbolos, inicio="2018-06-01"):
    out = {}
    for s in simbolos:
        for intento in range(3):
            try:
                d = yf.download(s, start=inicio, interval="1d", auto_adjust=False, progress=False, threads=False)
                if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
                x = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
                if len(x) > 300: out[s] = x
                break
            except Exception as e:
                print("falló", s, intento, e, file=sys.stderr)
    return out


def plan(P, e, stop):
    """Plan del sistema con tope de MAXR ruedas. Devuelve (retorno neto, abierta) o None si el stop no sirve."""
    ent = P["O"][e]
    if not (0 < stop < ent): return None
    R = ent - stop; obj = ent + 2 * R; sc = stop; mitad = False; rm = 0.0; n = len(P["C"])
    last = min(n, e + MAXR) - 1
    for j in range(e, last + 1):
        o, hi, lo = P["O"][j], P["H"][j], P["L"][j]
        if lo <= sc:
            rr = I.neto(ent, min(sc, o))
            return (0.5 * rm + 0.5 * rr if mitad else rr), False
        if not mitad and hi >= obj:
            rm = I.neto(ent, max(obj, o)); mitad = True; sc = ent
    rr = I.neto(ent, P["C"][last])
    abierta = (last == n - 1 and n - e < MAXR)
    return (0.5 * rm + 0.5 * rr if mitad else rr), abierta


def filas_de(datos):
    sen, base = [], []
    for s, (x, P) in datos.items():
        c, v = x["Close"], x["Volume"]
        mom = c.diff(); z = ((mom - mom.rolling(50).mean()) / mom.rolling(50).std(ddof=0)).values
        vr = (v / v.rolling(20).mean()).values
        n = len(P["f"])
        for i in range(210, n - 1):
            if P["f"][i] < DESDE or np.isnan(P["atrp"][i]) or np.isnan(P["sma200"][i]): continue
            e = i + 1; ent = P["O"][e]; stop = P["low20"][i]
            es_base = P["C"][i] > P["sma200"][i]
            es_verde = bool(P["verde"][i])
            if not (es_base or es_verde): continue
            res = plan(P, e, stop)
            if res is None or res[1]: continue
            ret = res[0]; riesgo = (ent - stop) / ent
            fila = dict(s=s, f=P["f"][i], ret=ret, riesgo=riesgo, r=ret / riesgo, atrp=P["atrp"][i], verde=es_verde, strong=bool(P["strong"][i]),
                        z=z[i] if not np.isnan(z[i]) else -9, vr=vr[i] if not np.isnan(vr[i]) else 0)
            if es_verde: sen.append(fila)
            if es_base: base.append(fila)
    return pd.DataFrame(sen), pd.DataFrame(base)


def linea(nombre, df, anios):
    if df is None or len(df) == 0: return f"{nombre:<52}|    0 |"
    r = df["r"].values; ret = df["ret"].values; n = len(df)
    ee = 1.96 * r.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    a = df[df["f"] < pd.Timestamp("2023-01-01")]["r"]; b = df[df["f"] >= pd.Timestamp("2023-01-01")]["r"]
    ta = f"{a.mean():+.2f} ({len(a)})" if len(a) else "—"; tb = f"{b.mean():+.2f} ({len(b)})" if len(b) else "—"
    return (f"{nombre:<52}| {n:>5} | {df['f'].nunique():>6} | {n / anios:>5.1f} | {100 * (ret > 0).mean():>4.0f}% | {100 * ret.mean():+6.2f}% | {r.mean():+5.2f} ±{ee:4.2f} | {ta:>13} | {tb:>13} | "
            f"${r.mean() * RIESGO_ARS:>+9,.0f}")


def informe(titulo, datos, anios, L):
    sen, base = filas_de(datos)
    L += [f"== {titulo} ({len(datos)} ETFs) ==",
          f"{'Regla':<52}| {'ops':>5} | {'fechas':>6} | {'/año':>5} | {'gan.':>5} | {'prom.':>7} | {'R medio ±':>12} | {'R 2020-22':>13} | {'R 2023-26':>13} | {'$ por op. (1R=$40.000)':>9}"]
    for nombre, f in VARIANTES:
        df = sen[sen.apply(f, axis=1)] if len(sen) else sen
        L.append(linea(nombre, df, anios))
    L.append(linea("L. Línea de base: cualquier día sobre la SMA 200", base, anios))
    L.append("")
    # por ETF para tu regla y para la variante 2
    if len(sen):
        for nombre, f in (VARIANTES[0], VARIANTES[3]):
            df = sen[sen.apply(f, axis=1)]
            L.append(f"Señales por ETF, regla «{nombre}»: " + (", ".join(f"{s} {len(g)}" for s, g in sorted(df.groupby('s'), key=lambda t: -len(t[1]))) or "ninguna"))
    L.append("")


def main():
    datos_tus = {s: (x, I.preparar(x)) for s, x in bajar_uno(TUS).items()}
    datos_ext = {s: (x, I.preparar(x)) for s, x in bajar_uno(TUS + EXTRA).items()}
    ult = max(P["f"][-1] for _, P in datos_ext.values())
    anios = (ult - DESDE).days / 365.25
    L = [f"ETFs: QUÉ REGLA DE ENTRADA SIRVE. Señales desde {DESDE.date()} hasta {ult.date()} ({anios:.1f} años).",
         "Entrada: apertura siguiente. Stop: mínimo de 20 ruedas. Vende la mitad en +2R (stop a la entrada), cierra todo en la rueda 20. Costo 0,15% por lado. Operaciones todavía abiertas: excluidas.",
         "Columnas: ops = operaciones; fechas = días distintos con señal (muchos ETFs dan señal el mismo día, esas operaciones no son independientes); R medio ± = ganancia media en múltiplos del riesgo, con margen de error 95% aprox.; R 2020-22 / 2023-26 = lo mismo por período (entre paréntesis, ops); $ por op. = R medio x $40.000.",
         "LÍMITES: (1) las reglas se eligieron mirando estos mismos datos (sesgo de selección); (2) solo ETFs que existen hoy (sesgo de supervivencia); (3) operaciones superpuestas y correlacionadas; (4) diferencias de menos de 15 puntos de ganadoras o R medio dentro del margen de error pueden ser casualidad; (5) no incluye impuestos ni el tipo de cambio de los CEDEARs.", ""]
    informe("TUS 14 ETFs", datos_tus, anios, L)
    informe("GRUPO AMPLIADO", datos_ext, anios, L)
    txt = "\n".join(L)
    open("data/investigacion_etfs.txt", "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
