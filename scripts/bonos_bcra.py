"""Baja tasas historicas del BCRA (plazo fijo, TAMAR, BADLAR, caucion) desde 2021."""
import json, os, urllib.request, re
OUT = "data/bonos"; os.makedirs(OUT, exist_ok=True)
log = []

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

try:
    d = get("https://api.bcra.gob.ar/estadisticas/v3.0/monetarias?limit=1000")
    res = d.get("results", [])
    json.dump(res, open(f"{OUT}/bcra_vars.json", "w"))
    log.append(f"variables: {len(res)}")
    pat = re.compile(r"plazo fijo|tamar|badlar|cauci|pases|política monetaria", re.I)
    sel = [v for v in res if pat.search(v.get("descripcion", ""))]
    for v in sel:
        log.append(f"  id={v['idVariable']} | {v['descripcion'][:110]} | ult={v.get('ultFechaInformada')} {v.get('ultValorInformado')}")
    for v in sel[:25]:
        i = v["idVariable"]
        try:
            s = get(f"https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{i}?desde=2021-01-01&hasta=2026-12-02&limit=3000")
            rr = s.get("results", [])
            det = rr[0].get("detalle", rr) if rr and isinstance(rr[0], dict) and "detalle" in rr[0] else rr
            json.dump(det, open(f"{OUT}/bcra_{i}.json", "w"))
            log.append(f"  serie {i}: {len(det)} filas, ej={det[:1]} ... {det[-1:]}")
        except Exception as e:
            log.append(f"  serie {i} FALLA {e}")
except Exception as e:
    log.append(f"FALLA BCRA: {e}")
open("data/investigacion_bonos_bcra.txt", "w").write("\n".join(log) + "\n")
print("\n".join(log))
