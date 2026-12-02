"""Busca arbitrajes en Binance con pesos: (1) triangulo ARS/USDT/BTC-ETH dentro del exchange,
(2) prima historica del USDT en pesos contra el dolar oficial, (3) spreads en vivo del libro."""
import json, urllib.request, time, statistics as S, datetime as dt, os
B = "https://data-api.binance.vision/api/v3"
out = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

def get(path):
    for i in range(3):
        try:
            req = urllib.request.Request(B + path, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            err = e; time.sleep(2)
    raise err

def klines(sym, interval, start_ms, end_ms=None):
    res = []; t = start_ms
    while True:
        q = f"/klines?symbol={sym}&interval={interval}&limit=1000&startTime={t}"
        if end_ms: q += f"&endTime={end_ms}"
        k = get(q)
        if not k: break
        res += k
        t = k[-1][0] + 1
        if len(k) < 1000: break
        time.sleep(0.15)
    return res

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]

# 0) pares con pesos
try:
    info = get("/exchangeInfo")
    ars = [s for s in info["symbols"] if "ARS" in (s["baseAsset"], s["quoteAsset"])]
    p("Pares con ARS en Binance:", [(s["symbol"], s["status"]) for s in ars])
    tradables = {s["symbol"] for s in info["symbols"] if s["status"] == "TRADING"}
except Exception as e:
    p("FALLA exchangeInfo", e); tradables = set(); ars = []

# 1) libro en vivo
try:
    bt = {x["symbol"]: x for x in get("/ticker/bookTicker")}
    p("\n=== Libro en vivo (bid / ask / spread %) ===")
    for sy in ["USDTARS", "BTCARS", "ETHARS", "BNBARS", "USDCARS", "USDCUSDT", "BTCUSDT", "ETHUSDT", "BNBUSDT", "FDUSDUSDT"]:
        x = bt.get(sy)
        if x:
            b, a = float(x["bidPrice"]), float(x["askPrice"])
            p(f"{sy}: bid {b} ask {a} spread {(a/b-1)*100:.3f}%")
except Exception as e:
    p("FALLA bookTicker", e); bt = {}

# 2) triangulo en vivo (libro): USDT->X->ARS->USDT y al reves
try:
    p("\n=== Triangulo en vivo con bid/ask (sin comisiones) ===")
    ua = bt["USDTARS"]; ubid, uask = float(ua["bidPrice"]), float(ua["askPrice"])
    for X in ["BTC", "ETH", "BNB"]:
        if X + "ARS" in bt and X + "USDT" in bt:
            xa = bt[X + "ARS"]; xu = bt[X + "USDT"]
            # A: USDT -> X (paga ask USDT) -> ARS (vende bid ARS) -> USDT (compra a ask USDTARS)
            A = (1 / float(xu["askPrice"])) * float(xa["bidPrice"]) / uask - 1
            # B: USDT -> ARS (vende bid USDTARS) -> X (compra ask ARS) -> USDT (vende bid USDT)
            Bq = ubid / float(xa["askPrice"]) * float(xu["bidPrice"]) - 1
            p(f"{X}: ruta A {A*100:+.3f}% | ruta B {Bq*100:+.3f}%  (hay que superar ~0.30% de comisiones)")
except Exception as e:
    p("FALLA triangulo en vivo", e)

# 3) triangulo historico con velas de 1 minuto (7 dias)
try:
    now = int(time.time() * 1000); start = now - 7 * 24 * 3600 * 1000
    ua = {k[0]: float(k[4]) for k in klines("USDTARS", "1m", start)}
    p(f"\nUSDTARS 1m: {len(ua)} velas")
    for X in ["BTC", "ETH", "BNB"]:
        if X + "ARS" not in tradables: p(f"{X}ARS no operable"); continue
        xa = {k[0]: float(k[4]) for k in klines(X + "ARS", "1m", start)}
        xu = {k[0]: float(k[4]) for k in klines(X + "USDT", "1m", start)}
        d = []
        for t in ua:
            if t in xa and t in xu:
                d.append(xa[t] / (xu[t] * ua[t]) - 1)
        if not d: p(X, "sin datos"); continue
        ad = [abs(x) * 100 for x in d]
        p(f"{X}: {len(d)} minutos | desvio |d| mediana {S.median(ad):.3f}% P90 {pct(ad,.9):.3f}% P99 {pct(ad,.99):.3f}% max {max(ad):.3f}% | "
          f">0.30%: {sum(x>.3 for x in ad)} | >0.50%: {sum(x>.5 for x in ad)} | >1%: {sum(x>1 for x in ad)}")
except Exception as e:
    p("FALLA triangulo historico", e)

# 4) prima del USDT en pesos contra dolar oficial (diario)
try:
    of = {x["fecha"]: x["venta"] for x in json.load(open("data/bonos/oficial.json"))}
    kd = klines("USDTARS", "1d", int(dt.datetime(2023, 1, 1).timestamp() * 1000))
    p(f"\nUSDTARS diario: {len(kd)} velas desde {dt.datetime.utcfromtimestamp(kd[0][0]/1000).date() if kd else None}")
    prem = []
    for k in kd:
        f = dt.datetime.utcfromtimestamp(k[0] / 1000).date().isoformat()
        if f in of and of[f] > 0:
            prem.append((f, (float(k[4]) / of[f] - 1) * 100))
    if prem:
        v = [x[1] for x in prem]
        p(f"Prima USDT vs oficial: {len(v)} dias | mediana {S.median(v):.2f}% P10 {pct(v,.1):.2f}% P90 {pct(v,.9):.2f}% max {max(v):.2f}% min {min(v):.2f}%")
        for lim in (2, 3, 5, 7): p(f"  dias con prima > {lim}%: {sum(x>lim for x in v)} ({100*sum(x>lim for x in v)/len(v):.0f}%)")
        for per, (a, b) in {"ultimos 30": (-30, None), "ultimos 90": (-90, None), "ultimos 180": (-180, None)}.items():
            w = v[a:]; p(f"  {per} dias: mediana {S.median(w):.2f}% min {min(w):.2f}% max {max(w):.2f}%")
        p("  ultimos 15 dias:", [f"{f[5:]}:{x:.1f}" for f, x in prem[-15:]])
        # rachas con prima > 3%
        run = best = 0
        for x in v:
            run = run + 1 if x > 3 else 0; best = max(best, run)
        p(f"  racha mas larga con prima > 3%: {best} dias seguidos")
except Exception as e:
    p("FALLA prima", e)

os.makedirs("data", exist_ok=True)
open("data/investigacion_cripto.txt", "w").write("\n".join(out))
