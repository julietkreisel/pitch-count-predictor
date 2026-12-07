# Pitch Count Predictor v2: an in-game "when will he be pulled?" model
# Data: every MLB start in 2024-2025 from Retrosheet event files (retrosheet.org via github.com/chadwickbureau/retrosheet)
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings("ignore")

ROWS = "model_rows_slim.csv.gz"     # one row per batter a starter was about to face (plus the moment he was pulled)
PITCHERS = "pitchers.csv"           # each starter's usual pitch count and pitches per batter, by season
LEAGUE_PPA = 3.9
FORMULA = ("pulled ~ bs(pitches, df=5, lower_bound=0, upper_bound=140) + C(tto, levels=[1,2,3,4]) + runs_c"
           " + inn_runs_c + C(outs, levels=[0,1,2]) + leadoff + rundiff_c + leash + p_per_bf + inning")

def load(rows=ROWS, pitchers=PITCHERS):
    d = pd.read_csv(rows)
    model = smf.logit(FORMULA, d).fit(disp=0, maxiter=300)
    d = d.sort_values(["gid", "pitcher", "bf"])
    n = d.groupby(["gid", "pitcher"]).shift(-1)
    ok = n.pitches.notna() & (n.bf == d.bf + 1)
    pool = pd.DataFrame(dict(outs=d.outs, dp=(n.pitches - d.pitches) / d.p_per_bf * LEAGUE_PPA, dr=n.runs - d.runs,
                             new_outs=np.where(n.inning == d.inning, n.outs, 3)))[ok]
    pool = pool[(pool.dp >= .5) & (pool.dp < 16) & (pool.dr >= 0) & (pool.new_outs >= pool.outs)]
    pool = {o: pool[pool.outs == o][["dp", "dr", "new_outs"]].to_numpy() for o in (0, 1, 2)}
    return model, pool, pd.read_csv(pitchers)

def _features(df):
    df["tto"] = np.minimum(df.bf // 9 + 1, 4).astype(int)
    df["runs_c"] = df.runs.clip(upper=7); df["inn_runs_c"] = df.inning_runs.clip(upper=4)
    df["rundiff_c"] = df.rundiff.clip(-6, 6); df["outs"] = df.outs.astype(int)
    return df

def predict(model, pool, pitches, bf, inning, outs, runs, inning_runs, rundiff, usual_pitches, pitches_per_batter,
            sims=2000, seed=1):
    """Chance he's pulled before the next batter, plus simulated final pitch count and innings."""
    rng = np.random.default_rng(seed)
    st = pd.DataFrame(dict(pitches=[float(pitches)], bf=[float(bf)], inning=[float(inning)], outs=[outs],
                           runs=[float(runs)], inning_runs=[float(inning_runs)], rundiff=[float(rundiff)],
                           leadoff=[1.0 if outs == 0 and inning_runs == 0 else 0.0],
                           leash=[usual_pitches], p_per_bf=[pitches_per_batter]))
    p_now = float(model.predict(_features(st.copy())).iloc[0])
    rep = st.loc[st.index.repeat(sims)].reset_index(drop=True)
    alive = np.ones(sims, bool)
    for _ in range(45):
        idx = np.where(alive)[0]
        if not len(idx): break
        p = model.predict(_features(rep.iloc[idx].copy())).to_numpy()
        out = rng.random(len(idx)) < p
        alive[idx[out]] = False; idx = idx[~out]
        o_now = rep.outs.to_numpy()[idx].astype(int)
        for o in (0, 1, 2):
            j = idx[o_now == o]
            if not len(j): continue
            dr = pool[o][rng.integers(0, len(pool[o]), len(j))]
            rep.loc[j, "pitches"] += np.maximum(1, np.round(dr[:, 0] * pitches_per_batter / LEAGUE_PPA))
            rep.loc[j, ["runs", "inning_runs"]] += dr[:, 1:2]
            rep.loc[j, "rundiff"] -= dr[:, 1]; rep.loc[j, "bf"] += 1
            end = dr[:, 2] >= 3
            rep.loc[j, "outs"] = np.where(end, 0, dr[:, 2]); rep.loc[j, "leadoff"] = end * 1.0
            rep.loc[j, "inning"] += end; rep.loc[j, "inning_runs"] = np.where(end, 0, rep.inning_runs.to_numpy()[j])
        alive[idx[rep.inning.to_numpy()[idx] > 9]] = False
    # The raw 10th-90th range held the real answer 86% of the time (too wide), so we use the 14th-86th,
    # which held it 80% of the time in 2024 and 79% in 2025.
    fp = rep.pitches.to_numpy(); ip = rep.inning.to_numpy() - 1 + rep.outs.to_numpy() / 3
    ip = np.minimum(ip, 9)
    return dict(p_pulled_now=p_now, final_pitches=fp.mean(), low=np.percentile(fp, 14), high=np.percentile(fp, 86),
                final_innings=ip.mean())

def ip_text(x):
    whole = int(x + 1e-9); thirds = int(round((x - whole) * 3))
    if thirds == 3: whole, thirds = whole + 1, 0
    return f"{whole}.{thirds}"

def ask(prompt, cast=float):
    while True:
        try: return cast(input(prompt + " "))
        except ValueError: print("  Please type a number.")

def run(model, pool, pitchers):
    season = pitchers.season.max()
    while True:
        name = input("\nPitcher name (or 'exit'): ").strip()
        if name.lower() == "exit": print("Goodbye!"); break
        hit = pitchers[pitchers.name.str.lower().str.contains(name.lower())].sort_values("season")
        if len(hit):
            row = hit.iloc[-1]
            usual, ppb = row.usual_pitches, row.pitches_per_batter
            print(f"  {row['name']} ({row.team} {row.season}): usually throws {usual:.0f} pitches, {ppb:.2f} per batter")
        else:
            print("  Not in the 2024-25 starter list.")
            usual = ask("  About how many pitches does he usually throw in a start?")
            pip = ask("  His average pitches per inning (like the original version)?")
            ppb = pip / 4.3   # GUESS: about 4.3 batters come up in an average inning
        pitches = ask("How many pitches has he thrown?")
        bf = ask("How many batters has he faced?", int)
        inning = ask("What inning is it (the inning he'd pitch next)?", int)
        outs = ask("Outs in the inning right now (0, 1 or 2)?", int)
        runs = ask("Runs he's allowed so far?")
        inn_runs = ask("Runs he's allowed THIS inning?")
        diff = ask("His team's lead (negative if behind)?")
        r = predict(model, pool, pitches, bf, inning, outs, runs, inn_runs, diff, usual, ppb)
        print(f"\n  Chance he's pulled before the next batter: {r['p_pulled_now']*100:.0f}%")
        print(f"  Expected final pitch count: {r['final_pitches']:.0f} (80% of the time between {r['low']:.0f} and {r['high']:.0f})")
        print(f"  Expected to finish after about {ip_text(r['final_innings'])} innings")

if __name__ == "__main__":
    run(*load())
