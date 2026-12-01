"""Baja series publicas para estudiar arbitrajes de bonos. Guarda crudo en data/bonos/ y un resumen."""
import json, os, urllib.request, sys

OUT = "data/bonos"
os.makedirs(OUT, exist_ok=True)
log = []

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

def guardar(nombre, url):
    try:
        d = get(url)
    except Exception as e:
        log.append(f"FALLA {nombre}: {url} -> {e}")
        return
    json.dump(d, open(f"{OUT}/{nombre}.json", "w"))
    if isinstance(d, list) and d:
        f0 = d[0]; f1 = d[-1]
        log.append(f"OK {nombre}: {len(d)} filas; campos={list(f0.keys())}")
        log.append(f"    primera={f0}")
        log.append(f"    ultima={f1}")
    else:
        log.append(f"OK {nombre}: tipo={type(d).__name__} {str(d)[:300]}")

AD = "https://api.argentinadatos.com/v1"
for n, u in [
    ("mep", f"{AD}/cotizaciones/dolares/bolsa"),
    ("ccl", f"{AD}/cotizaciones/dolares/contadoconliqui"),
    ("oficial", f"{AD}/cotizaciones/dolares/oficial"),
    ("inflacion", f"{AD}/finanzas/indices/inflacion"),
    ("uva", f"{AD}/finanzas/indices/uva"),
    ("plazofijo", f"{AD}/finanzas/tasas/plazoFijo"),
    ("rendimientos_bil", f"{AD}/finanzas/rendimientos/pesos"),
]:
    guardar(n, u)

D9 = "https://data912.com"
for t in ["AL30", "AL30D", "AL30C", "GD30", "GD30D", "GD30C", "GD35", "AL35", "AE38", "GD38", "GD41",
          "S30N6", "TX26", "TZXD6", "X29E7", "T15D5", "S16O6"]:
    guardar(f"b_{t}", f"{D9}/historical/bonds/{t}")
guardar("live_bonds", f"{D9}/live/arg_bonds")
guardar("live_notes", f"{D9}/live/arg_notes")
guardar("live_corp", f"{D9}/live/arg_corp")

open("data/investigacion_bonos_fetch.txt", "w").write("\n".join(log) + "\n")
print("\n".join(log))
