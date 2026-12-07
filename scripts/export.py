import json, numpy as np, pandas as pd, patsy, warnings; warnings.filterwarnings('ignore')
import predictor as P
m, pool, pt = P.load('model_rows_slim.csv.gz', 'pitchers.csv')
grid = pd.DataFrame(dict(pitches=np.arange(0,141), tto=1, runs_c=0, inn_runs_c=0, outs=0, leadoff=0, rundiff_c=0, leash=0, p_per_bf=0, inning=0))
pp = m.predict(grid).to_numpy()
spline = (np.log(pp/(1-pp)) - m.params['Intercept']).round(4).tolist()
pr = m.params
coef = dict(b0=pr['Intercept'], tto=[0, pr.filter(like='tto').iloc[0], pr.filter(like='tto').iloc[1], pr.filter(like='tto').iloc[2]],
            outs=[0, pr.filter(like='outs').iloc[0], pr.filter(like='outs').iloc[1]],
            runs=pr['runs_c'], innRuns=pr['inn_runs_c'], leadoff=pr['leadoff'], diff=pr['rundiff_c'], leash=pr['leash'], ppb=pr['p_per_bf'], inning=pr['inning'])
coef = {k: (round(v,5) if not isinstance(v,list) else [round(x,5) for x in v]) for k,v in coef.items()}
rng = np.random.default_rng(3)
pools = {}
for o in (0,1,2):
    a = pool[o][rng.choice(len(pool[o]), 3000, replace=False)]
    pools[o] = [[round(float(x[0]),1), int(x[1]), int(x[2])] for x in a]
p = pt.sort_values('season').groupby('pitcher').tail(1).sort_values('name')
pitchers = [[r['name'], r.team, int(r.season), round(r.usual_pitches,1), r.pitches_per_batter] for _, r in p.iterrows()]
# check: JS-style linear predictor equals statsmodels for a sample
d = pd.read_csv('model_rows_slim.csv.gz').sample(2000, random_state=1)
def lin(r):
    return (coef['b0'] + spline[min(140,int(r.pitches))] + coef['tto'][int(r.tto)-1] + coef['outs'][int(r.outs)] + coef['runs']*r.runs_c
            + coef['innRuns']*r.inn_runs_c + coef['leadoff']*r.leadoff + coef['diff']*r.rundiff_c + coef['leash']*r.leash + coef['ppb']*r.p_per_bf + coef['inning']*r.inning)
js = 1/(1+np.exp(-d.apply(lin, axis=1))); print('max diff', float((js - m.predict(d)).abs().max()))
json.dump(dict(spline=spline, coef=coef, pools=pools, pitchers=pitchers), open('model.json','w'), separators=(',',':'))
print(len(pitchers)); import os; print(os.path.getsize('model.json'))
