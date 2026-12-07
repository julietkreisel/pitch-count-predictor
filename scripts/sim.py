import pandas as pd, numpy as np, statsmodels.formula.api as smf
rng = np.random.default_rng(7)
F = ("pulled ~ bs(pitches, df=5, lower_bound=0, upper_bound=140) + C(tto, levels=[1,2,3,4]) + runs_c + inn_runs_c"
     " + C(outs, levels=[0,1,2]) + leadoff + rundiff_c + leash + p_per_bf + inning")
d = pd.read_csv('model_rows.csv')
LEAGUE_PPA = 3.9

def pa_pool(d):
    d = d.sort_values(['gid','pitcher','bf'])
    n = d.groupby(['gid','pitcher']).shift(-1)
    ok = n.pitches.notna() & (n.bf == d.bf + 1)
    same = n.inning == d.inning
    pool = pd.DataFrame(dict(outs=d.outs, dp=(n.pitches - d.pitches) / d.p_per_bf * LEAGUE_PPA,
                             dr=n.runs - d.runs, new_outs=np.where(same, n.outs, 3)))[ok]
    pool = pool[(pool.dp >= 0.5) & (pool.dp < 16) & (pool.dr >= 0) & (pool.new_outs >= pool.outs)]
    return {o: pool[pool.outs == o][['dp','dr','new_outs']].to_numpy() for o in (0,1,2)}

def simulate(m, pool, st, S=300, max_steps=40):
    """st: DataFrame of current states (one row each). Returns S simulated final pitch counts per row."""
    N = len(st); rep = st.loc[st.index.repeat(S)].reset_index(drop=True)
    for c in ['pitches','bf','runs','inning_runs','outs','leadoff','inning','rundiff']: rep[c] = rep[c].astype(float)
    alive = np.ones(len(rep), bool)
    for step in range(max_steps):
        rep['tto'] = np.minimum(rep.bf // 9 + 1, 4).astype(int); rep['runs_c'] = rep.runs.clip(upper=7)
        rep['inn_runs_c'] = rep.inning_runs.clip(upper=4); rep['rundiff_c'] = rep.rundiff.clip(-6, 6)
        rep['outs'] = rep.outs.astype(int)
        idx = np.where(alive)[0]
        if len(idx) == 0: break
        p = m.predict(rep.iloc[idx]).to_numpy()
        if step == 0 and 'force_first' in rep: p = np.where(rep.force_first.iloc[idx], 1.0, p)
        pulled = rng.random(len(idx)) < p
        alive[idx[pulled]] = False
        idx = idx[~pulled]
        # play a PA for those still in
        outs = rep.outs.to_numpy()[idx]
        for o in (0,1,2):
            j = idx[outs == o]
            if len(j) == 0: continue
            draws = pool[o][rng.integers(0, len(pool[o]), len(j))]
            rep.loc[j, 'pitches'] += np.maximum(1, np.round(draws[:,0] * rep.p_per_bf.to_numpy()[j] / LEAGUE_PPA))
            rep.loc[j, 'runs'] += draws[:,1]; rep.loc[j, 'inning_runs'] += draws[:,1]; rep.loc[j, 'rundiff'] -= draws[:,1]
            rep.loc[j, 'bf'] += 1
            endhalf = draws[:,2] >= 3
            rep.loc[j, 'outs'] = np.where(endhalf, 0, draws[:,2])
            rep.loc[j, 'leadoff'] = endhalf.astype(float)
            rep.loc[j, 'inning'] += endhalf
            rep.loc[j, 'inning_runs'] = np.where(endhalf, 0, rep.inning_runs.to_numpy()[j])
        alive[idx[(rep.inning.to_numpy()[idx] > 9)]] = False  # complete game
    ip = (rep.inning - 1 + rep.outs / 3).to_numpy()
    return rep.pitches.to_numpy().reshape(N, S), ip.reshape(N, S)

if __name__ == '__main__':
    tr, te = d[d.season == 2024], d[d.season == 2025]
    m = smf.logit(F, tr).fit(disp=0, maxiter=300)
    pool = pa_pool(tr)
    s = pd.read_csv('starts_clean.csv')
    fin = s.set_index(['gid','pitcher']).pitches
    ck = te[(te.inning == 5) & (te.leadoff == 1)].copy()
    ck['final'] = [fin[(g,p)] for g,p in zip(ck.gid, ck.pitcher)]
    ck = ck.reset_index(drop=True)
    sims, sims_ip = simulate(m, pool, ck.drop(columns='pulled'))
    ck['pred_ip'] = np.where(ck.pulled == 1, 4.0, sims_ip.mean(1))
    ck['pred_sim'] = np.where(ck.pulled == 1, ck.pitches, sims.mean(1))  # if he was already pulled, it's known
    ck['lo'] = np.percentile(sims, 10, 1); ck['hi'] = np.percentile(sims, 90, 1)
    # baselines: his usual pitch count; Juliet's original formula assuming max=100 (pitches through 9 is not a final count,
    # so we use "innings he can go at 100" -> final = 100 if he'd last past where he is, which is always 100)
    ck['pred_leash'] = np.maximum(ck.leash, ck.pitches)
    # pace extrapolation: current pitches per inning * leash-inning
    for c in ['pred_sim','pred_leash']:
        e = ck[c] - ck.final
        print(f"{c:12s} MAE {e.abs().mean():5.1f}  bias {e.mean():+5.1f}")
    e = 100 - ck.final; print(f"fixed 100     MAE {e.abs().mean():5.1f}  bias {e.mean():+5.1f}")
    inn = ck.pulled == 0
    print('80% band coverage', ((ck.final >= ck.lo) & (ck.final <= ck.hi))[inn].mean(), 'n', len(ck))
    ck.to_csv('checkpoint_eval_2025.csv', index=False)
    # --- Juliet's original formula (known-pitcher version, max = 100) vs actual innings
    pr = d[d.pulled == 1].copy(); pr['ip'] = pr.inning - 1 + pr.outs / 3
    ipf = pr.set_index(['gid','pitcher']).ip
    ck['final_ip'] = [ipf.get((g,p), 9.0) for g,p in zip(ck.gid, ck.pitcher)]
    s['ps'] = s.pitcher + s.season.astype(str)
    s = s.merge(pr[['gid','pitcher','ip']], on=['gid','pitcher'], how='left').fillna({'ip': 9})
    pip = (s.groupby('ps').pitches.sum() / s.groupby('ps').ip.sum())
    ck['pip'] = (ck.pitcher + ck.season.astype(str)).map(pip)
    pace = ck.pitches / 4; avg = ck.pip; mx = 100
    res = ((pace * (avg - pace) * (4 / 5.0) - mx) / -1.0 + ck.pitches - (avg - pace))
    ck['juliet_ip'] = mx / (res / 9)
    still = ck.pulled == 0
    for c in ['pred_ip', 'juliet_ip']:
        e = (ck[c] - ck.final_ip)[still]; print(f"{c:10s} innings MAE {e.abs().mean():.2f} bias {e.mean():+.2f}")
    for c in ['pred_sim','pred_leash']:
        e = (ck[c] - ck.final)[still]; print(f"still-in only {c:12s} MAE {e.abs().mean():5.1f}")
    ck.to_csv('checkpoint_eval_2025.csv', index=False)
