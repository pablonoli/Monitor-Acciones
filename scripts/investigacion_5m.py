"""Rupturas en velas de 5 minutos: acciones de EE.UU. (subyacentes de CEDEARs, 60 dias) y cripto (Binance, 1 año).
Regla tipo 'circulo verde' en 5m, con costos y contra entradas al azar."""
import json, time, urllib.request, datetime as dt
import numpy as np, pandas as pd
import yfinance as yf
rng = np.random.default_rng(7)
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

# ---------------- datos ----------------
fav = json.load(open("data/favoritas.json"))
fav = [t for t in fav if isinstance(t, str)]
extra = ["MSTR", "COIN", "SPY", "QQQ", "TSLA", "NVDA", "AMD", "META", "AMZN", "GOOGL", "MSFT", "AAPL", "NFLX", "MELI", "PLTR", "MU", "SMCI", "AVGO"]
tick = sorted(set(fav + extra))
acc = {}
for i in range(0, len(tick), 30):
    ch = tick[i:i + 30]
    try:
        d = yf.download(ch, period="60d", interval="5m", group_by="ticker", threads=True, progress=False, auto_adjust=False)
    except Exception as e:
        P("fallo yf", e); continue
    for t in ch:
        try:
            x = d[t].dropna(subset=["Close"]).copy()
            if len(x) > 500: acc[t] = x
        except Exception: pass
P(f"Acciones con datos 5m: {len(acc)} de {len(tick)}")

def binance(sym, dias=365):
    fin = int(time.time() * 1000); ini = fin - dias * 86400 * 1000; filas = []
    cur = ini
    while cur < fin:
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=5m&startTime={cur}&limit=1000"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r: k = json.loads(r.read().decode())
        if not k: break
        filas += k; cur = k[-1][0] + 5 * 60 * 1000
        if len(k) < 1000: break
        time.sleep(0.12)
    df = pd.DataFrame(filas, columns=["t","Open","High","Low","Close","Volume","ct","qv","n","tb","tq","i"])
    df.index = pd.to_datetime(df.t, unit="ms")
    return df[["Open","High","Low","Close","Volume"]].astype(float)
cri = {}
for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
    try: cri[s] = binance(s); P(f"{s}: {len(cri[s])} velas")
    except Exception as e: P(f"{s} fallo {e}")

# ---------------- regla ----------------
N, H, TP_R, MINRISK = 20, 24, 2.0, 0.0015
def señales(x, z_min, vmult, cripto):
    c, h, l, v = x.Close, x.High, x.Low, x.Volume
    techo = h.rolling(N).max().shift(1)
    m = c.diff(); z = (m - m.rolling(50).mean()) / m.rolling(50).std()
    cond = (c > techo) & (c.shift(1) <= techo.shift(1)) & (z > z_min) & (c > c.rolling(200).mean())
    if vmult: cond &= v > vmult * v.rolling(20).mean()
    if not cripto:
        dia = pd.Series(x.index.date, index=x.index); k = x.groupby(dia).cumcount()
        n = x.groupby(dia)["Close"].transform("size")
        cond &= (k >= 6) & (k <= n - 13)
    return cond.values, l.rolling(N).min().values

def simular(x, idx, stoparr, cripto, cost):
    o, h, l, c = x.Open.values, x.High.values, x.Low.values, x.Close.values
    fin_dia = None
    if not cripto:
        dias = np.array([d.toordinal() for d in x.index.date]); ult = np.r_[dias[1:] != dias[:-1], True]
    res = []; libre = -1
    for i in idx:
        if i <= libre or i + 1 >= len(x): continue
        e = o[i + 1]; stop = stoparr[i]
        if not (stop < e): continue
        r = (e - stop) / e
        if r < MINRISK or r > 0.03: continue
        tp = e + TP_R * (e - stop); mitad = False; pnl = 0.0; cur_stop = stop; j = i + 1; sal = None
        while j < len(x) and j <= i + 1 + H:
            if l[j] <= cur_stop: sal = cur_stop; break
            if (not mitad) and h[j] >= tp: pnl += 0.5 * (tp - e); mitad = True; cur_stop = e
            if (not cripto) and ult[j]: sal = c[j]; break
            j += 1
        if sal is None: sal = c[min(j, len(x) - 1)]
        pnl += (0.5 if mitad else 1.0) * (sal - e)
        bruto = pnl / e; libre = min(j, len(x) - 1)
        res.append((x.index[i + 1], bruto, bruto / r, r, bruto - cost))
    return res

def correr(nombre, datos, cripto, cost, z_min, vmult):
    todos, azar = [], []
    for t, x in datos.items():
        cond, st = señales(x, z_min, vmult, cripto)
        idx = np.where(cond)[0]
        todos += [(t,) + r for r in simular(x, idx, st, cripto, cost)]
        if len(idx):
            elig = np.where(((x.Close > x.Close.rolling(200).mean()).values) & ~np.isnan(st))[0]
            if cripto is False:
                dia = pd.Series(x.index.date, index=x.index); k = x.groupby(dia).cumcount().values; n = x.groupby(dia)["Close"].transform("size").values
                elig = elig[(k[elig] >= 6) & (k[elig] <= n[elig] - 13)]
            for _ in range(5):
                ei = np.sort(rng.choice(elig, size=min(len(idx), len(elig)), replace=False))
                azar += [r for r in simular(x, ei, st, cripto, cost)]
    if not todos: P(f"{nombre}: sin operaciones"); return
    d = pd.DataFrame(todos, columns=["t", "ts", "bruto", "R", "riesgo", "neto"])
    g = d.neto; pf = g[g > 0].sum() / abs(g[g < 0].sum()) if (g < 0).any() else np.inf
    a = pd.DataFrame(azar, columns=["ts", "bruto", "R", "riesgo", "neto"]) if azar else None
    P(f"\n{nombre} | z>{z_min}, vol>{vmult}x | costo ida y vuelta {cost*100:.2f}%")
    P(f"  Operaciones: {len(d)} | ganadoras (neto): {(g>0).mean()*100:.0f}% | bruto prom {d.bruto.mean()*100:.3f}% | NETO prom {g.mean()*100:.3f}% | R neto prom {(g/d.riesgo).mean():.2f} | factor de ganancia {pf:.2f}")
    if a is not None and len(a): P(f"  Al azar (mismas reglas de salida): bruto prom {a.bruto.mean()*100:.3f}% | neto prom {a.neto.mean()*100:.3f}% -> ventaja de la señal: {(d.bruto.mean()-a.bruto.mean())*100:.3f}% por operacion antes de costos")
    d = d.sort_values("ts"); m = len(d) // 2
    P(f"  Primera mitad: neto {d.neto.iloc[:m].mean()*100:.3f}% ({m} ops) | segunda mitad: {d.neto.iloc[m:].mean()*100:.3f}% ({len(d)-m} ops)")
    P(f"  Riesgo medio por operacion (stop): {d.riesgo.mean()*100:.2f}% | operaciones por dia (promedio sobre {d.ts.dt.date.nunique()} dias con señal): {len(d)/max(1,d.ts.dt.date.nunique()):.1f}")
    # costo de equilibrio
    P(f"  Costo maximo para no perder: {d.bruto.mean()*100:.3f}% ida y vuelta")
    top = d.groupby("t").neto.agg(["count", "mean"]).sort_values("count", ascending=False).head(5)
    P("  Mas operados: " + ", ".join(f"{k}({int(r['count'])}, {r['mean']*100:.2f}%)" for k, r in top.iterrows()))

for z, vm in ((2.5, 1.5), (1.5, 0)):
    correr("CEDEARs (acciones EE.UU., 5m, 60 dias)", acc, False, 0.005, z, vm)
    correr("Cripto (BTC/ETH/SOL, 5m, 1 año)", cri, True, 0.0025, z, vm)
open("data/investigacion_5m.txt", "w").write("\n".join(out) + "\n")
