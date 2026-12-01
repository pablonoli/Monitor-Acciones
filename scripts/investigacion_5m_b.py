"""Variantes: rupturas en velas de 1 hora, y 'comprar caidas' en 5m y 1h (acciones EE.UU. y cripto)."""
import json, time, urllib.request
import numpy as np, pandas as pd
import yfinance as yf
rng = np.random.default_rng(11)
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

fav = [t for t in json.load(open("data/favoritas.json")) if isinstance(t, str)]
extra = ["MSTR","COIN","SPY","QQQ","TSLA","NVDA","AMD","META","AMZN","GOOGL","MSFT","AAPL","NFLX","MELI","PLTR","MU","SMCI","AVGO"]
tick = sorted(set(fav + extra))

def yfdata(period, interval):
    acc = {}
    for i in range(0, len(tick), 30):
        ch = tick[i:i+30]
        try: d = yf.download(ch, period=period, interval=interval, group_by="ticker", threads=True, progress=False, auto_adjust=False)
        except Exception as e: P("fallo yf", e); continue
        for t in ch:
            try:
                x = d[t].dropna(subset=["Close"]).copy()
                if len(x) > 500: acc[t] = x
            except Exception: pass
    return acc

def binance(sym, interval, dias):
    paso = {"5m": 5, "1h": 60}[interval] * 60 * 1000
    fin = int(time.time()*1000); cur = fin - dias*86400*1000; filas = []
    while cur < fin:
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval={interval}&startTime={cur}&limit=1000"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r: k = json.loads(r.read().decode())
        if not k: break
        filas += k; cur = k[-1][0] + paso
        if len(k) < 1000: break
        time.sleep(0.12)
    df = pd.DataFrame(filas, columns=["t","Open","High","Low","Close","Volume","ct","qv","n","tb","tq","i"])
    df.index = pd.to_datetime(df.t, unit="ms")
    return df[["Open","High","Low","Close","Volume"]].astype(float)

N, TP_R, MINRISK = 20, 2.0, 0.0015
def señales(x, modo, z_min, vmult, sesion):
    c, h, l, v = x.Close, x.High, x.Low, x.Volume
    m = c.diff(); z = (m - m.rolling(50).mean()) / m.rolling(50).std()
    atr = (h - l).rolling(14).mean()
    if modo == "ruptura":
        techo = h.rolling(N).max().shift(1)
        cond = (c > techo) & (c.shift(1) <= techo.shift(1)) & (z > z_min)
        stop = l.rolling(N).min()
    else:  # comprar caidas dentro de tendencia alcista
        piso = l.rolling(N).min().shift(1)
        cond = (c < piso) & (c.shift(1) >= piso.shift(1)) & (z < -z_min)
        stop = c - 1.5 * atr
    cond &= c > c.rolling(200).mean()
    if vmult: cond &= v > vmult * v.rolling(20).mean()
    if sesion:
        dia = pd.Series(x.index.date, index=x.index); k = x.groupby(dia).cumcount(); n = x.groupby(dia)["Close"].transform("size")
        cond &= (k >= 6) & (k <= n - 13)
    return cond.values, stop.values

def simular(x, idx, stoparr, dayend, H, cost):
    o, h, l, c = x.Open.values, x.High.values, x.Low.values, x.Close.values
    if dayend:
        dias = np.array([d.toordinal() for d in x.index.date]); ult = np.r_[dias[1:] != dias[:-1], True]
    res = []; libre = -1
    for i in idx:
        if i <= libre or i + 1 >= len(x): continue
        e = o[i+1]; stop = stoparr[i]
        if not (stop < e): continue
        r = (e - stop) / e
        if r < MINRISK or r > 0.06: continue
        tp = e + TP_R*(e - stop); mitad = False; pnl = 0.0; cur = stop; j = i + 1; sal = None
        while j < len(x) and j <= i + 1 + H:
            if l[j] <= cur: sal = cur; break
            if (not mitad) and h[j] >= tp: pnl += 0.5*(tp - e); mitad = True; cur = e
            if dayend and ult[j]: sal = c[j]; break
            j += 1
        if sal is None: sal = c[min(j, len(x)-1)]
        pnl += (0.5 if mitad else 1.0)*(sal - e)
        bruto = pnl/e; libre = min(j, len(x)-1)
        res.append((x.index[i+1], bruto, r, bruto - cost))
    return res

def correr(nombre, datos, modo, z_min, vmult, sesion, dayend, H, cost):
    todos, azar = [], []
    for t, x in datos.items():
        cond, st = señales(x, modo, z_min, vmult, sesion)
        idx = np.where(cond)[0]
        todos += [(t,)+r for r in simular(x, idx, st, dayend, H, cost)]
        if len(idx):
            elig = np.where(((x.Close > x.Close.rolling(200).mean()).values) & ~np.isnan(st))[0]
            if sesion:
                dia = pd.Series(x.index.date, index=x.index); k = x.groupby(dia).cumcount().values; n = x.groupby(dia)["Close"].transform("size").values
                elig = elig[(k[elig] >= 6) & (k[elig] <= n[elig]-13)]
            for _ in range(5):
                ei = np.sort(rng.choice(elig, size=min(len(idx), len(elig)), replace=False))
                # al azar con el mismo tipo de stop (ATR) para comparar parejo
                st2 = (x.Close - 1.5*(x.High - x.Low).rolling(14).mean()).values if modo == "caida" else st
                azar += simular(x, ei, st2, dayend, H, cost)
    if not todos: P(f"\n{nombre}: sin operaciones"); return
    d = pd.DataFrame(todos, columns=["t","ts","bruto","riesgo","neto"]); g = d.neto
    pf = g[g>0].sum()/abs(g[g<0].sum()) if (g<0).any() else np.inf
    a = pd.DataFrame(azar, columns=["ts","bruto","riesgo","neto"]) if azar else None
    P(f"\n{nombre} | {modo} z>{z_min}, vol>{vmult}x | costo {cost*100:.2f}%")
    P(f"  Operaciones: {len(d)} | ganadoras: {(g>0).mean()*100:.0f}% | bruto prom {d.bruto.mean()*100:.3f}% | NETO prom {g.mean()*100:.3f}% | factor de ganancia {pf:.2f}")
    if a is not None and len(a): P(f"  Al azar: bruto {a.bruto.mean()*100:.3f}% | ventaja de la señal antes de costos: {(d.bruto.mean()-a.bruto.mean())*100:.3f}%")
    d = d.sort_values("ts"); m = len(d)//2
    P(f"  Mitades: {d.neto.iloc[:m].mean()*100:.3f}% / {d.neto.iloc[m:].mean()*100:.3f}% | riesgo medio {d.riesgo.mean()*100:.2f}%")

# ---- datos ----
a5 = yfdata("60d", "5m"); a1 = yfdata("730d", "1h")
P(f"Acciones 5m: {len(a5)} | 1h: {len(a1)}")
c5 = {s: binance(s, "5m", 365) for s in ("BTCUSDT","ETHUSDT","SOLUSDT")}
c1 = {s: binance(s, "1h", 1095) for s in ("BTCUSDT","ETHUSDT","SOLUSDT")}
P(f"Cripto 5m: {len(next(iter(c5.values())))} velas | 1h: {len(next(iter(c1.values())))} velas")

CS, CC = 0.004, 0.0025   # costo ida y vuelta acciones (venta del dia bonificada) / cripto
# 1) rupturas en 1 hora (swing de hasta ~24 velas)
for z, vm in ((2.5, 1.5), (1.5, 0)):
    correr("RUPTURAS 1h - acciones EE.UU. (2 años)", a1, "ruptura", z, vm, False, False, 24, CS)
    correr("RUPTURAS 1h - cripto (3 años)", c1, "ruptura", z, vm, False, False, 24, CC)
# 2) comprar caidas
for z, vm in ((2.5, 1.5), (1.5, 0)):
    correr("CAIDAS 5m - acciones EE.UU. (60 dias)", a5, "caida", z, vm, True, True, 24, CS)
    correr("CAIDAS 5m - cripto (1 año)", c5, "caida", z, vm, False, False, 24, CC)
    correr("CAIDAS 1h - acciones EE.UU. (2 años)", a1, "caida", z, vm, False, False, 24, CS)
    correr("CAIDAS 1h - cripto (3 años)", c1, "caida", z, vm, False, False, 24, CC)
open("data/investigacion_5m_b.txt", "w").write("\n".join(out) + "\n")
