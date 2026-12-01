"""Baja cotizaciones en vivo de acciones argentinas y ADRs para estudiar el CCL implicito."""
import json, urllib.request
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())
D9 = "https://data912.com"; log = []
for n in ("arg_stocks", "usa_adrs", "arg_cedears", "usa_stocks", "mep", "ccl", "arg_options"):
    try:
        d = get(f"{D9}/live/{n}")
        json.dump(d, open(f"data/bonos/live_{n}.json", "w"))
        log.append(f"OK {n}: {len(d) if hasattr(d,'__len__') else d}; ej={str(d[:1] if isinstance(d,list) else d)[:300]}")
    except Exception as e:
        log.append(f"FALLA {n}: {e}")
# historia de los ADR/acciones argentinas principales (local y ADR)
pares = ["GGAL","YPF","PAMP","BMA","BBAR","CEPU","EDN","LOMA","SUPV","TEO","TGS","CRESY","IRS","TXR","ALUA","TECO2","TGSU2","YPFD","BYMA","CVH","MELI"]
for s in pares:
    for nombre, url in (("arg", f"{D9}/historical/stocks/{s}"), ("usa", f"{D9}/historical/stocks/{s}")):
        pass
for s in pares:
    try:
        d = get(f"{D9}/historical/stocks/{s}")
        json.dump(d, open(f"data/bonos/hs_{s}.json", "w"))
        log.append(f"hist {s}: {len(d) if isinstance(d,list) else d}")
    except Exception as e:
        log.append(f"hist {s} FALLA {e}")
open("data/investigacion_bonos_adr_fetch.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))
