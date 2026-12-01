"""Estudio de arbitrajes con bonos: (1) AL30 vs GD30, (2) brecha MEP vs CCL con AL30."""
import json, pandas as pd, numpy as np
def b(t):
    d = pd.DataFrame(json.load(open(f"data/bonos/b_{t}.json"))); d["date"] = pd.to_datetime(d["date"]); return d.set_index("date")
A, G, AD, AC = b("AL30"), b("GD30"), b("AL30D"), b("AL30C")
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

# ---------- 1) AL30 vs GD30 (pesos) ----------
df = pd.DataFrame({"al": A.c, "gd": G.c}).dropna()
df["s"] = df.gd / df.al - 1          # cuanto mas caro es el GD30 que el AL30
P("=== 1) AL30 vs GD30 ===")
P(f"Datos: {df.index[0].date()} a {df.index[-1].date()} ({len(df)} ruedas)")
P(f"Spread hoy: {df.s.iloc[-1]*100:.2f}% | promedio 2026: {df.s['2026'].mean()*100:.2f}% | mediana total: {df.s.median()*100:.2f}%")
for y, g in df.s.groupby(df.index.year): P(f"  {y}: prom {g.mean()*100:5.1f}%  min {g.min()*100:5.1f}%  max {g.max()*100:5.1f}%")

def swap_bt(df, W, k, kout, cost):
    z = (df.s - df.s.rolling(W).mean()) / df.s.rolling(W).std()
    pos = None; trades = []; ent = None
    # senal en t, ejecucion en cierre de t+1
    idx = df.index
    for i in range(W, len(df) - 1):
        zi = z.iloc[i]
        if pos is None and zi > k: pos, ent = "AL", i + 1     # GD30 caro: pasar a AL30
        elif pos is None and zi < -k: pos, ent = "GD", i + 1  # GD30 barato: pasar a GD30
        elif pos == "AL" and zi < kout: trades.append(("AL", ent, i + 1)); pos = None
        elif pos == "GD" and zi > -kout: trades.append(("GD", ent, i + 1)); pos = None
    res = []
    for p, e, x in trades:
        s0, s1 = df.s.iloc[e], df.s.iloc[x]
        # tener AL30 en vez de GD30 gana si el spread baja; tener GD30 en vez de AL30 gana si sube
        gross = (1 + s0) / (1 + s1) - 1 if p == "AL" else (1 + s1) / (1 + s0) - 1
        net = (1 + gross) * (1 - cost) ** 4 - 1   # 2 patas al entrar + 2 al salir (vender uno, comprar otro)
        res.append((idx[e], idx[x], p, (x - e), gross, net))
    return res

for cost in (0.0015, 0.003):
    P(f"\n-- Regla: entrar si z>1 (spread alto -> tener AL30) o z<-1 (-> tener GD30); salir cuando z vuelve a 0; ventana 120 ruedas; costo {cost*100:.2f}% por pata --")
    r = swap_bt(df, 120, 1.0, 0.0, cost)
    if r:
        t = pd.DataFrame(r, columns=["ent", "sal", "tengo", "ruedas", "bruto", "neto"])
        P(f"  Operaciones: {len(t)} | ganadoras netas: {(t.neto>0).mean()*100:.0f}% | neto promedio por op: {t.neto.mean()*100:.2f}% | mediana: {t.neto.median()*100:.2f}% | peor: {t.neto.min()*100:.2f}% | duracion prom: {t.ruedas.mean():.0f} ruedas")
        P(f"  Bruto promedio: {t.bruto.mean()*100:.2f}% | acumulado neto (compuesto, vs seguir con el otro bono): {((1+t.neto).prod()-1)*100:.1f}%")
        for lab, a, bb in (("2021-2023", "2021", "2023"), ("2024-2026", "2024", "2026")):
            tt = t[(t.ent >= a) & (t.ent < str(int(bb) + 1))]
            if len(tt): P(f"    {lab}: {len(tt)} ops, neto prom {tt.neto.mean()*100:.2f}%, ganadoras {(tt.neto>0).mean()*100:.0f}%")
        if cost == 0.003:
            P("  Ultimas 6 operaciones:")
            for _, x in t.tail(6).iterrows(): P(f"    {x.ent.date()} -> {x.sal.date()} tengo {x.tengo} {x.ruedas} ruedas bruto {x.bruto*100:.2f}% neto {x.neto*100:.2f}%")

# evento: spread alto (percentil 80 movil 250 ruedas) -> cambio a 20/40 ruedas
P("\n-- Evento: dias con spread por encima de su percentil 80 de las ultimas 250 ruedas --")
q = df.s.rolling(250).quantile(0.8)
ev = df[(df.s > q)].copy()
for h in (20, 40):
    fut = df.s.shift(-h).reindex(ev.index)
    ch = (1 + ev.s) / (1 + fut) - 1   # ganancia de tener AL30 en vez de GD30
    ch = ch.dropna()
    P(f"  A {h} ruedas: ganancia media de tener AL30 vs GD30 {ch.mean()*100:.2f}% | mediana {ch.median()*100:.2f}% | positivos {(ch>0).mean()*100:.0f}% | n={len(ch)}")
z_now = (df.s.iloc[-1] - df.s.rolling(120).mean().iloc[-1]) / df.s.rolling(120).std().iloc[-1]
P(f"Hoy: spread {df.s.iloc[-1]*100:.2f}%, z (120 ruedas) = {z_now:.2f}; percentil historico (250r): {(df.s.iloc[-250:] < df.s.iloc[-1]).mean()*100:.0f}%")

# ---------- 2) brecha MEP vs CCL con AL30 ----------
P("\n=== 2) Brecha CCL vs MEP (AL30D / AL30C) ===")
d = pd.DataFrame({"D": AD.c, "C": AC.c, "vD": AD.v, "vC": AC.v}).dropna()
d = d[(d.vD > 1e6) & (d.vC > 1e6)]
d["gap"] = d.D / d.C - 1   # cuanto mas caro sale el dolar CCL que el MEP (= ganancia de pasar dolares del exterior al pais)
P(f"Ruedas utiles: {len(d)} ({d.index[0].date()} a {d.index[-1].date()})")
P(f"Hoy: {d.gap.iloc[-1]*100:.2f}% | prom total {d.gap.mean()*100:.2f}% | mediana {d.gap.median()*100:.2f}% | P10 {d.gap.quantile(.1)*100:.2f}% | P90 {d.gap.quantile(.9)*100:.2f}%")
for y, g in d.gap.groupby(d.index.year): P(f"  {y}: prom {g.mean()*100:5.2f}%  min {g.min()*100:5.2f}%  max {g.max()*100:5.2f}%  ({len(g)} ruedas)")
# caso A: tengo dolares en el exterior; entro cuando brecha alta, salgo cuando baja
P("\n-- A) Tengo dolares en el exterior: entro (CCL->MEP) cuando la brecha esta alta, y salgo (MEP->CCL) cuando baja --")
for cost in (0.0015, 0.003):
    for thr_in, thr_out in ((0.04, 0.02), (0.03, 0.015)):
        pos = False; trades = []
        for i in range(len(d) - 1):
            g = d.gap.iloc[i]
            if not pos and g > thr_in: pos, e = True, i + 1
            elif pos and (g < thr_out or i - e > 60): trades.append((e, i + 1)); pos = False
        res = []
        for e, x in trades:
            g0, g1 = d.gap.iloc[e], d.gap.iloc[x]
            gross = (1 + g0) / (1 + g1) - 1     # gano g0 al entrar, pierdo g1 al volver
            net = (1 + gross) * (1 - cost) ** 4 - 1
            res.append((d.index[e], d.index[x], x - e, g0, g1, gross, net))
        if res:
            t = pd.DataFrame(res, columns=["ent", "sal", "dias", "g0", "g1", "bruto", "neto"])
            P(f"  entro >{thr_in*100:.1f}% / salgo <{thr_out*100:.1f}% / costo {cost*100:.2f}% por pata: {len(t)} ciclos | neto prom {t.neto.mean()*100:.2f}% | ganadores {(t.neto>0).mean()*100:.0f}% | peor {t.neto.min()*100:.2f}% | duracion prom {t.dias.mean():.0f} ruedas | compuesto {((1+t.neto).prod()-1)*100:.1f}%")
# caso B: tengo dolares en el pais y los quiero afuera: costo de esperar
P("\n-- B) Tengo dolares en el pais y quiero pasarlos al exterior (CCL): lo que cuesta segun el momento --")
P(f"  Costo hoy: {d.gap.iloc[-1]*100:.2f}% | ultimos 60 dias: min {d.gap.iloc[-60:].min()*100:.2f}% prom {d.gap.iloc[-60:].mean()*100:.2f}% max {d.gap.iloc[-60:].max()*100:.2f}%")
# velocidad de reversion
x = d.gap
rho = x.autocorr(1)
P(f"  Autocorrelacion diaria de la brecha: {rho:.3f} -> vida media aprox {np.log(.5)/np.log(max(rho,1e-6)):.0f} ruedas")
open("data/investigacion_bonos_resultados_1_2.txt", "w").write("\n".join(out) + "\n")
