"""Vigila el mercado cada minuto hasta el cierre y registra las mejores diferencias entre instrumentos
(ciclo MEP, ciclo CCL, spread AL30/GD30, brecha MEP/CCL del AL30). Solo mide; no opera."""
import json, time, subprocess, datetime as dt, urllib.request
FIN = dt.datetime.utcnow().replace(hour=20, minute=3, second=0, microsecond=0)   # 17:03 hora argentina
OUT = "data/bonos_vigilancia.jsonl"
D9 = "https://data912.com/live/"

def get(n):
    req = urllib.request.Request(D9 + n, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

def mejor_ciclo(filas, tk, bid, ask, vol, vmin, extra=()):
    """Comprar dolares donde el ask es mas bajo y venderlos donde el bid es mas alto (instrumentos distintos)."""
    x = [f for f in filas if f.get(bid, 0) > 0 and f.get(ask, 0) > 0 and (f.get(vol) or 0) > vmin]
    if len(x) < 2: return None
    mejor = None
    lo = sorted(x, key=lambda f: f[ask])[:4]; hi = sorted(x, key=lambda f: -f[bid])[:4]
    for a in lo:
        for b in hi:
            if a[tk] == b[tk]: continue
            g = b[bid] / a[ask] - 1
            if mejor is None or g > mejor["g"]:
                mejor = {"g": round(g * 100, 4), "compra": a[tk], "ask": round(a[ask], 2), "vende": b[tk], "bid": round(b[bid], 2)}
    return mejor

def una_vuelta():
    t = dt.datetime.utcnow().isoformat(timespec="seconds")
    mep = get("mep"); ccl = get("ccl")
    r = {"t": t}
    r["mep_liq"] = mejor_ciclo(mep, "ticker", "bid", "ask", "v_usd", 1e5)
    r["mep_amp"] = mejor_ciclo(mep, "ticker", "bid", "ask", "v_usd", 1e4)
    r["mep_bonos"] = mejor_ciclo([f for f in mep if f.get("panel") == "bonds"], "ticker", "bid", "ask", "v_usd", 1e4)
    r["ccl_liq"] = mejor_ciclo(ccl, "ticker_ar", "CCL_bid", "CCL_ask", "ars_volume", 1e8)
    r["ccl_amp"] = mejor_ciclo(ccl, "ticker_ar", "CCL_bid", "CCL_ask", "ars_volume", 1e7)
    d = {f["ticker"]: f for f in mep}
    try:
        al, gd = d["AL30"], d["GD30"]
        # spread GD30/AL30 en MEP implicito (dolares): precio ars medio
        r["al30_mep"] = round(al["mark"], 2); r["gd30_mep"] = round(gd["mark"], 2)
        r["spr_gd_al"] = round((gd["ars_bid"] + gd["ars_ask"]) / (al["ars_bid"] + al["ars_ask"]) * 100 - 100, 3)
    except Exception: pass
    cb = [f for f in ccl if f.get("ticker_ar") in ("AL30", "GD30", "AAPL", "NVDA", "MSFT") ]
    r["ccl_marks"] = {f["ticker_ar"]: round(f["CCL_mark"], 1) for f in cb}
    return r

def subir():
    try:
        subprocess.run("git config user.name datos-bot && git config user.email datos-bot@users.noreply.github.com && git add data/bonos_vigilancia.jsonl && git commit -q -m 'Vigilancia bonos' && git pull -q --rebase origin ${GITHUB_REF_NAME} && git push -q", shell=True, check=False)
    except Exception: pass

n = 0
while dt.datetime.utcnow() < FIN:
    try:
        with open(OUT, "a") as f: f.write(json.dumps(una_vuelta()) + "\n")
    except Exception as e:
        with open(OUT, "a") as f: f.write(json.dumps({"t": dt.datetime.utcnow().isoformat(timespec="seconds"), "error": str(e)[:120]}) + "\n")
    n += 1
    if n % 25 == 0: subir()
    time.sleep(60)
subir()
