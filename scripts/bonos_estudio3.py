"""Estudio 3: tasa en pesos (BADLAR como referencia de tasa fija) vs dolar MEP (carry trade) y vs inflacion/UVA (CER)."""
import json, pandas as pd, numpy as np
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def ser(path, f="fecha", v="valor"):
    d = pd.DataFrame(json.load(open(path))); d[f] = pd.to_datetime(d[f]); return d.set_index(f)[v].sort_index()
badlar = ser("data/bonos/bcra_7.json") / 100          # TNA
mep = pd.DataFrame(json.load(open("data/bonos/mep.json"))); mep["fecha"] = pd.to_datetime(mep["fecha"]); mep = mep.set_index("fecha").sort_index()
uva = ser("data/bonos/uva.json"); infl = ser("data/bonos/inflacion.json")
days = pd.date_range("2021-01-04", "2026-11-27")
rate = badlar.reindex(days).ffill()
buy = mep.compra.reindex(days).ffill(); sell = mep.venta.reindex(days).ffill()
P("=== 3a) Carry trade: vender dolares (MEP), 30 dias en pesos a tasa BADLAR, volver a comprar dolares ===")
H = 30
res = []
for t in days[:-H]:
    x = t + pd.Timedelta(days=H)
    if x not in sell.index: continue
    r = (1 + rate[t] * H / 365) * buy[t] / sell[x] - 1     # vendo al precio comprador, recompro al vendedor
    res.append((t, r))
c = pd.Series(dict(res))
P(f"Ventanas de 30 dias: {len(c)} ({c.index[0].date()} a {c.index[-1].date()}) | tasa BADLAR hoy: {badlar.iloc[-1]*100:.1f}% TNA (~{badlar.iloc[-1]*30/365*100:.2f}% por 30 dias)")
P(f"Resultado en DOLARES por 30 dias: promedio {c.mean()*100:.2f}% | mediana {c.median()*100:.2f}% | ganancia en {(c>0).mean()*100:.0f}% de las veces | peor {c.min()*100:.1f}% | mejor {c.max()*100:.1f}% | P10 {c.quantile(.1)*100:.1f}%")
for y, g in c.groupby(c.index.year): P(f"  entrando en {y}: prom {g.mean()*100:5.2f}% | gana {(g>0).mean()*100:3.0f}% | peor {g.min()*100:5.1f}%")
# stop de seguridad: el MEP sube mas que la tasa
big = (c < -0.05).mean() * 100
P(f"Veces que se perdio mas de 5% en dolares en 30 dias: {big:.0f}%")
# ultimos 12 meses
c12 = c["2025-11-27":]
P(f"Ultimos 12 meses de entradas: prom {c12.mean()*100:.2f}% | gana {(c12>0).mean()*100:.0f}% | peor {c12.min()*100:.1f}%")

P("\n=== 3b) Tasa fija en pesos vs inflacion (a ~mensual) ===")
inf = infl["2021-01-01":]
m = pd.DataFrame({"infl": inf / 100})
m["tasa"] = [ (1 + badlar[(badlar.index.year==i.year)&(badlar.index.month==i.month)].mean()*30/365) - 1 for i in m.index ]
m["real"] = (1 + m.tasa) / (1 + m.infl) - 1
m["ok"] = m.real > 0
P(f"Meses: {len(m)} | tasa BADLAR supero a la inflacion en {m.ok.mean()*100:.0f}% | real mensual promedio {m.real.mean()*100:.2f}%")
for y, g in m.groupby(m.index.year): P(f"  {y}: inflacion prom {g.infl.mean()*100:.1f}%/mes | tasa prom {g.tasa.mean()*100:.1f}%/mes | real prom {g.real.mean()*100:5.2f}% | tasa gano {g.ok.mean()*100:3.0f}%")
P(f"  Ultimos 6 meses: inflacion {m.infl.iloc[-6:].round(4).tolist()} | tasa {m.tasa.iloc[-6:].round(4).tolist()}")
# CER (UVA) vs tasa fija a 30 dias moviles
u = uva.reindex(days).ffill()
cer30 = (u.shift(-H) / u - 1).dropna()
fix30 = (1 + rate * H / 365) - 1
d = pd.DataFrame({"cer": cer30, "fija": fix30}).dropna()
d["dif"] = d.fija - d.cer
P(f"\nVentanas 30 dias: tasa fija (BADLAR) vs UVA (aprox. CER sin sobretasa): la tasa fija gana {(d.dif>0).mean()*100:.0f}% | dif prom {d.dif.mean()*100:.2f}% | peor {d.dif.min()*100:.2f}% | mejor {d.dif.max()*100:.2f}%")
for y, g in d.groupby(d.index.year): P(f"  {y}: tasa fija gana {(g.dif>0).mean()*100:3.0f}% | dif prom {g.dif.mean()*100:5.2f}%")
open("data/investigacion_bonos_resultados_3.txt", "w").write("\n".join(out) + "\n")
