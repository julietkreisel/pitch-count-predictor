# Same as prep.py, but "leash" and pitches-per-batter use ONLY starts before this game (no peeking ahead).
import pandas as pd, numpy as np
d = pd.read_csv('decisions.csv'); s = pd.read_csv('starts.csv')
s['date'] = s.gid.str[3:11]; s['ps'] = s.pitcher + s.season.astype(str)
g = s.groupby('ps').agg(n=('gid','size'), med=('pitches','median'))
s = s.join(g, on='ps')
keep = (s.n >= 8) & (s.med >= 60)                       # GUESS: removes openers / bulk setups
s['injury_like'] = (s.pitches < 45) & (s.runs <= 2)     # Juliet: keep injury-like exits out
s = s[keep].sort_values(['pitcher','season','date','gid']).copy()
# prior-only averages; injury exits don't count toward a pitcher's usual workload
s['P_ok'] = np.where(s.injury_like, 0, s.pitches); s['BF_ok'] = np.where(s.injury_like, 0, s.bf); s['n_ok'] = (~s.injury_like).astype(int)
grp = s.groupby('ps')
prior_P = grp.P_ok.cumsum() - s.P_ok; prior_BF = grp.BF_ok.cumsum() - s.BF_ok; prior_n = grp.n_ok.cumsum() - s.n_ok
# Previous season's numbers for this pitcher (if any), else league average, used as a starting guess
last = s[~s.injury_like].groupby(['pitcher','season']).agg(lP=('pitches','mean'), lppb=('pitches', 'sum'), lbf=('bf','sum')).reset_index()
last['lppb'] = last.lppb / last.lbf; last['season'] += 1
s = s.merge(last[['pitcher','season','lP','lppb']], on=['pitcher','season'], how='left')
LP, LPPB = s[~s.injury_like].pitches.mean(), s[~s.injury_like].pitches.sum() / s[~s.injury_like].bf.sum()
s['lP'] = s.lP.fillna(LP); s['lppb'] = s.lppb.fillna(LPPB)
# GUESS: blend = treat the starting guess as worth 3 starts
K = 3
s['leash'] = (prior_P.values + K * s.lP) / (prior_n.values + K)
s['p_per_bf'] = (prior_BF.values * 0 + (prior_P.values + K * 22 * s.lppb)) / (prior_BF.values + K * 22)
s = s[~s.injury_like].copy()
s['teamseason'] = s.team + s.season.astype(str)
d = d.merge(s[['gid','pitcher','leash','p_per_bf','teamseason','ps']], on=['gid','pitcher'])
d['tto'] = np.minimum(d.bf // 9 + 1, 4); d['runs_c'] = d.runs.clip(upper=7)
d['inn_runs_c'] = d.inning_runs.clip(upper=4); d['rundiff_c'] = d.rundiff.clip(-6, 6)
d.to_csv('model_rows.csv', index=False); s.to_csv('starts_clean.csv', index=False)
print(len(d), len(s), s[['leash','p_per_bf']].describe().round(2))
