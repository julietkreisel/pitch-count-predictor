import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
from sim import F, pa_pool, simulate
d = pd.read_csv('model_rows.csv'); s = pd.read_csv('starts_clean.csv')
fin = s.set_index(['gid','pitcher']).pitches
tr, te = d[d.season == 2024], d[d.season == 2025]
m = smf.logit(F, tr).fit(disp=0, maxiter=300); pool = pa_pool(tr)
out = {}
for name, part in [('2024', tr), ('2025', te)]:
    ck = part[(part.inning.isin([4,5,6])) & (part.leadoff == 1) & (part.pulled == 0)].copy().reset_index(drop=True)
    ck['final'] = [fin[(g,p)] for g,p in zip(ck.gid, ck.pitcher)]
    sims, _ = simulate(m, pool, ck.drop(columns='pulled'), S=300)
    out[name] = (ck, sims)
def cov(ck, sims, q):
    lo, hi = np.percentile(sims, q, 1), np.percentile(sims, 100-q, 1)
    return ((ck.final >= lo) & (ck.final <= hi)).mean()
for q in [10, 12, 14, 16, 18]:
    print(q, 'cov 2024', round(cov(*out['2024'], q),3), 'cov 2025', round(cov(*out['2025'], q),3))
# by inning
ck, sims = out['2025']
for i in [4,5,6]:
    k = ck.inning == i; print('inning', i, 'cov10', round(cov(ck[k], sims[k.values], 10),3), 'MAE', round((sims[k.values].mean(1)-ck.final[k]).abs().mean(),1))
