"""v3, п.6: точная таблица «гибрид против прямой» по всем сценариям экстраполяции (06/14_*.py):
для каждого семейства -- δ̄ и δ_max, флаги «гибрид хуже по δ̄ / по δ_max». Запуск: python3 20_extrap_hybrid_vs_direct.py"""
import pandas as pd
from common import *

rows = []
for p in ("A", "C"):
    E = pd.read_csv(f"{TAB}/extrapolation_{p}.csv")
    for sc in E.scenario.unique():
        for fam in ("DT", "RF", "GB", "MLP"):
            d = E[(E.scenario == sc) & (E.model == fam) & (E.variant == "direct")].iloc[0]
            h = E[(E.scenario == sc) & (E.model == fam) & (E.variant == "hybrid")].iloc[0]
            nr = E[(E.scenario == sc) & (E.model == "NR")].iloc[0]
            rows.append(dict(point=p, scenario=sc, model=fam, NR_MRE=nr.MRE, NR_MaxRE=nr.MaxRE, direct_MRE=d.MRE, hybrid_MRE=h.MRE,
                             direct_MaxRE=d.MaxRE, hybrid_MaxRE=h.MaxRE, hybrid_worse_MRE=bool(h.MRE > d.MRE),
                             hybrid_worse_MaxRE=bool(h.MaxRE > d.MaxRE)))
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/extrapolation_hybrid_vs_direct.csv", index=False, float_format="%.4g")
save_json(D.to_dict(orient="records"), "extrapolation_hybrid_vs_direct.json")
pd.set_option("display.width", 250)
print(D.round(3).to_string())
