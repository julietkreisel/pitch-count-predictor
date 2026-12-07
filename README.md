# Pitch Count Predictor

When will the starting pitcher come out, and how many pitches will he have thrown?

This started as a freshman-year statistics project: a Repl script that compared a pitcher's season pitches per inning with his pace in tonight's game. Version 2 learns from **every MLB start in 2024 and 2025** (about 9,700 starts and 200,000 "should we pull him now?" moments) using Retrosheet play-by-play data.

**Try it:** open the web page (`docs/index.html`, also published with GitHub Pages) and tap in the game as it happens.

## How it works

1. **Chance of a pull before each batter.** A logistic regression uses the pitch count, times through the order, runs allowed (in the game and in this inning), outs, whether it's the first batter of an inning, the score, the pitcher's usual pitch count, and his pitches per batter.
2. **Play out the rest of the game.** From the current situation, the model simulates the rest of the start 2,000 times, batter by batter, using real 2024–25 plate appearances. The results give an expected final pitch count, a likely range, and expected innings.

## Does it work?

Trained on 2024 only and tested on 2025 starts that were still going at the start of the 5th inning (3,789 starts):

| Method | Avg. miss, final pitches | Avg. miss, innings |
|---|---|---|
| His usual pitch count | 7.2 | n/a |
| Original v1 formula (max 100) | n/a | 1.19 |
| **v2 model** | **6.6** | **0.58** |

The 80% range held the real answer 79–80% of the time.

## What ends a start

- Runs **this inning** matter far more than runs earlier in the game: each one roughly doubles the odds of a pull.
- 58% of pulls happen between innings.
- Times through the order matters mostly because it tracks pitch count.
- Once a pitcher's usual workload is known, the team or manager adds nothing measurable.

## Files

| Path | What it is |
|---|---|
| `docs/index.html` | The interactive web page (self-contained) |
| `pitch_count_predictor_v2.ipynb` | Notebook version (upload the two data files to Colab first) |
| `predictor.py` | The same model as a command-line script: `python predictor.py` from inside `data/` |
| `data/model_rows_slim.csv.gz` | One row per decision point, 2024–25 |
| `data/pitchers.csv` | Each starter's usual pitch count and pitches per batter |
| `data/team_hook.csv` | Team-season hook ranking |
| `data/checkpoint_eval_2025.csv` | Every 2025 test prediction next to what happened |
| `scripts/` | How the data was parsed (`parse.py`), cleaned (`prep2.py`), fit (`fit.py`), tested (`sim.py`, `calib.py`) and exported for the page (`export.py`) |

Raw data: Retrosheet event files from `github.com/chadwickbureau/retrosheet` (`seasons/2024`, `seasons/2025`).

## Known guesses

- Openers removed: starters with fewer than 8 starts or a usual start under 60 pitches.
- Likely injury exits removed: under 45 pitches with 2 or fewer runs.
- Team stands in for the manager.
- In simulations every pitcher allows runs at the league rate; only his pitches per batter is personal.
- For a pitcher not in the list, pitches per inning ÷ 4.3 is used as pitches per batter.

---

The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at www.retrosheet.org.
