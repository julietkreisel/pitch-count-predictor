import pandas as pd, numpy as np, statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
d = pd.read_csv('model_rows.csv')
base = "pulled ~ bs(pitches, df=5, lower_bound=0, upper_bound=140)"
f1 = base + " + C(tto) + runs_c + inn_runs_c + C(outs) + leadoff + rundiff_c + leash + p_per_bf + inning"
f2 = f1 + " + C(teamseason)"
res = {}
for name, f in [('pitch count only', base), ('+ TTO, runs, game state', f1), ('+ manager/team hook', f2)]:
    p = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d.gid):
        m = smf.logit(f, d.iloc[tr]).fit(disp=0, maxiter=200)
        p[te] = m.predict(d.iloc[te])
    res[name] = (log_loss(d.pulled, p), roc_auc_score(d.pulled, p))
    print(name, res[name])
m = smf.logit(f2, d).fit(disp=0, maxiter=300)
import pickle; pickle.dump(m, open('model.pkl','wb'))
print(m.summary2().tables[1].loc[[i for i in m.params.index if 'teamseason' not in i]].round(3))
