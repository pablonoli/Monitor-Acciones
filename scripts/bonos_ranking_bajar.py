"""Baja historia de todos los bonos/letras en vivo de data912 (y las ONs mas operadas)."""
import json, time, urllib.request, datetime as dt
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())
D9 = "https://data912.com"
live = {}
for n in ("arg_bonds", "arg_notes", "arg_corp"):
    live[n] = get(f"{D9}/live/{n}")
json.dump(live, open("data/bonos/live_todo.json", "w"))
syms = [(x["symbol"], "bono") for x in live["arg_bonds"]] + [(x["symbol"], "letra") for x in live["arg_notes"]]
corp = sorted(live["arg_corp"], key=lambda x: -(x.get("v") or 0))[:80]
syms += [(x["symbol"], "on") for x in corp]
corte = (dt.date.today() - dt.timedelta(days=420)).isoformat()
hist, fallas = {}, []
for s, tipo in syms:
    try:
        d = get(f"{D9}/historical/bonds/{s}")
        if isinstance(d, list) and d:
            hist[s] = [[r["date"], r["c"], r.get("v", 0)] for r in d if r["date"] >= corte]
        else:
            fallas.append(s)
    except Exception as e:
        fallas.append(s)
    time.sleep(0.15)
json.dump({"tipos": dict(syms), "hist": hist}, open("data/bonos/hist_todo.json", "w"))
msg = f"instrumentos: {len(syms)} | con historia: {len(hist)} | sin historia: {len(fallas)}\nsin historia: {fallas[:80]}\n"
open("data/investigacion_bonos_ranking_fetch.txt", "w").write(msg); print(msg)
