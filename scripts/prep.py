import pandas as pd, numpy as np
d = pd.read_csv('decisions.csv'); s = pd.read_csv('starts.csv')
d['pitches_after'] = d.groupby(['gid','pitcher']).pitches.shift(-1)
# per-pitcher-season stats
s['ps'] = s.pitcher + s.season.astype(str)
g = s.groupby('ps').agg(n=('gid','size'), med=('pitches','median'), P=('pitches','sum'), BF=('bf','sum'))
s = s.join(g, on='ps')
# GUESS: openers / bulk-guy setups and tiny samples removed
keep = (s.n >= 8) & (s.med >= 60)
# GUESS: very short exits with little damage are probably injuries, not manager decisions
s['injury_like'] = (s.pitches < 45) & (s.runs <= 2)
s = s[keep & ~s.injury_like].copy()
# leave-one-out leash (avg pitches in his OTHER starts that season) and pitches per batter
s['leash'] = (s.P - s.pitches) / (s.n - 1)
s['p_per_bf'] = (s.P - s.pitches) / (s.BF - s.bf)
s['teamseason'] = s.team + s.season.astype(str)
d = d.merge(s[['gid','pitcher','leash','p_per_bf','teamseason','ps']], on=['gid','pitcher'])
d['tto'] = np.minimum(d.bf // 9 + 1, 4)
d['runs_c'] = d.runs.clip(upper=7)
d['inn_runs_c'] = d.inning_runs.clip(upper=4)
d['rundiff_c'] = d.rundiff.clip(-6, 6)
d.to_csv('model_rows.csv', index=False); s.to_csv('starts_clean.csv', index=False)
print(len(d), len(s), d.pulled.mean())
print(d.groupby('tto').pulled.mean())
