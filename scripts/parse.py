"""Parse Retrosheet event files into one row per decision point for each starting pitcher.
A decision point = the moment before each batter the starter might face (plus the point where he was removed)."""
import sys, glob, re, csv, os
PITCH = set("BCFHIKLMOPQRSTUVXY")
NONPA = ("SB","CS","PO","WP","PB","BK","DI","OA","NP","FLE")

def runs_on_play(ev):
    play, _, adv = ev.partition(".")
    base = re.split(r"[/.]", play)[0]
    r = 0
    advs = adv.split(";") if adv else []
    batter_explicit = any(a.startswith("B") for a in advs)
    for a in advs:
        m = re.match(r"([B123])([-X])H(.*)", a)
        if not m: continue
        if m.group(2) == "-" : r += 1
        elif "E" in m.group(3) and not re.search(r"\(\d*E\d*\)\(", m.group(3)): r += 1  # error negates out
    if (base.startswith("HR") or re.match(r"H\d*$", base)) and not batter_explicit:
        r += 1
    return r

def npitches(s):
    return sum(1 for c in s if c in PITCH)

rows, starts = [], []
for path in sorted(glob.glob(sys.argv[1] + "/*.EV?")):
    season = os.path.basename(path)[:4]
    for game in open(path, encoding="latin-1").read().split("\nid,")[0:]:
        lines = game.strip().splitlines()
        gid = lines[0].replace("id,", "")
        info = {}; starter = {}; cur = {}; teams = {}
        for L in lines:
            f = next(csv.reader([L]))
            if f[0] == "info": info[f[1]] = f[2] if len(f) > 2 else ""
            if f[0] == "start" and f[5] == "1":
                starter[int(f[3])] = f[1]; cur[int(f[3])] = f[1]
        if len(starter) < 2: continue
        teams = {0: info.get("visteam"), 1: info.get("hometeam")}
        st = {s: dict(pitches=0, bf=0, runs=0, outs=0, inning_runs=0, removed=False, half_bf=0, last_batter=None, last_seq="", last_nonpa=False, cur_inn=None)
              for s in (0, 1)}
        score = {0: 0, 1: 0}
        outs_in_half = 0; half_key = None
        for L in lines:
            f = next(csv.reader([L]))
            if f[0] == "sub" and f[5] == "1":
                t = int(f[3]); cur[t] = f[1]
                if f[1] != starter[t] and not st[t]["removed"]:
                    s = st[t]; s["removed"] = True
                    mid = bool(half_key and half_key[1] == 1-t)
                    rows.append(dict(gid=gid, season=season, team=teams[t], opp=teams[1-t], pitcher=starter[t],
                        inning=(s["cur_inn"] or 0) + (0 if mid else 1), outs=min(2,outs_in_half) if mid else 0, leadoff=int(not mid or s["half_bf"]==0),
                        pitches=s["pitches"], bf=s["bf"], runs=s["runs"], inning_runs=s["inning_runs"] if mid else 0,
                        rundiff=score[t]-score[1-t], pulled=1))
            if f[0] != "play": continue
            inn, half, batter, cnt, seq, ev = int(f[1]), int(f[2]), f[3], f[4], f[5], f[6]
            t = 1 - half  # pitching team
            s = st[t]
            if (inn, half) != half_key:
                half_key = (inn, half); outs_in_half = 0; s["inning_runs"] = 0; s["half_bf"] = 0; s["cur_inn"] = inn
            if ev == "NP":
                continue
            r = runs_on_play(ev)
            seq_clean = seq.replace("??", "")
            new_pa = not (s["last_batter"] == batter and s["last_nonpa"])
            if cur[t] == starter[t] and not s["removed"]:
                if new_pa:
                    rows.append(dict(gid=gid, season=season, team=teams[t], opp=teams[1-t], pitcher=starter[t], inning=inn,
                        outs=min(2,outs_in_half), leadoff=int(s["half_bf"]==0), pitches=s["pitches"], bf=s["bf"], runs=s["runs"], inning_runs=s["inning_runs"],
                        rundiff=score[t]-score[1-t], pulled=0))
                    s["bf"] += 1; s["half_bf"] += 1
                    add = npitches(seq_clean)
                else:
                    prev = npitches(s["last_seq"]); add = max(0, npitches(seq_clean) - prev)
                s["pitches"] += add
                s["runs"] += r; s["inning_runs"] += r
            score[half] += r
            # outs
            base = ev.split(".")[0]
            o = 0
            if not base.startswith(NONPA) or base.startswith(("CS","PO","POCS")):
                pass
            # approximate outs count from event: count of out markers
            ev_outs = len(re.findall(r"[B123]X[123H](?![^()]*E)", ev))  # runner outs in advances
            pl = re.split(r"[/.]", ev)[0]
            if re.match(r"^\d", pl): ev_outs += max(1, len(re.findall(r"\(([B123])\)", pl)) + (0 if re.search(r"\([B123]\)$", pl) is None else 0) + (1 if not re.search(r"\(B\)", pl) and re.search(r"\(\d\)", pl) else 0))
            elif pl.startswith(("K",)) and "B-" not in ev and "BX" not in ev: ev_outs += 1
            elif pl.startswith(("CS","POCS","PO")) and "E" not in pl: ev_outs += 1
            elif pl.startswith(("FC",)) : pass
            outs_in_half = min(2, outs_in_half + ev_outs) if outs_in_half + ev_outs < 3 else 3
            s["last_batter"] = batter; s["last_seq"] = seq_clean; s["last_nonpa"] = base.startswith(NONPA)
        for t in (0, 1):
            s = st[t]
            starts.append(dict(gid=gid, season=season, team=teams[t], opp=teams[1-t], pitcher=starter[t],
                pitches=s["pitches"], bf=s["bf"], runs=s["runs"], complete=int(not s["removed"])))
w = csv.DictWriter(open(sys.argv[2] + "/decisions.csv", "w"), fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
w = csv.DictWriter(open(sys.argv[2] + "/starts.csv", "w"), fieldnames=starts[0].keys()); w.writeheader(); w.writerows(starts)
print(len(rows), len(starts))
