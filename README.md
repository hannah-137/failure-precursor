# failure-precursor

![t_stop demo](docs/t_stop_3panel.gif)

*Left: no brake → the box falls. Middle: brake exactly at t_stop → saved. Right: brake 0.05 s later → falls anyway.*

A board carries a box. If the board moves too fast, the box falls off.
This project learns to **see the fall coming before it happens**.
It follows the [PREFAIL paper (IROS 2026)](https://arxiv.org/abs/2607.16921), but in a much simpler world.

---

## 1. The World — `assets/tray_scene.xml`

This file *is* the world. All other code just reads names from here.

```xml
<option gravity="0 0 -9.8"/>
<geom name="floor" type="plane" size="3 3 0.1"/>

<body name="board" pos="0 0 0.4">
  <joint name="board_x" type="slide" axis="1 0 0" damping="5"/>
  <geom  name="board_top" type="box" size="0.20 0.15 0.01" friction="0.4 ..."/>
</body>

<body name="cube" pos="0 0 0.55">
  <freejoint/>
  <geom name="cube_geom" type="box" size="0.025 0.025 0.025" mass="0.1"/>
</body>

<motor name="board_motor" joint="board_x" gear="50"/>
```

| code | meaning |
| --- | --- |
| `pos="0 0 0.4"` | board is 0.4 m high, so its top face is at **0.41 m** |
| `type="slide" axis="1 0 0"` | board slides on x only → **1 DOF** |
| `size="0.20 0.15 0.01"` | this is **half** length. Real board = 0.40 x 0.30 x 0.02 m |
| `pos="0 0 0.55"` | cube starts in the air, so we sim 1 s first to let it land (**settle phase**). It rests at 0.435 m |
| `<freejoint/>` | cube is free: it can slide, tip, and fall |
| `friction="0.4 ..."` | first number = sliding friction. We randomize it later |
| `gear="50"` | `ctrl = 1.0` → **50 N** of push on the board |

**Failure** = cube center drops below **0.300 m**.

**One object has three names.** Board = `board` (body) / `board_x` (joint) /
`board_top` (geom). Pick by what you want: `body` = where and how heavy,
`joint` = how fast, `geom` = shape and friction.

**One step = 0.002 s (500 Hz).** So a 4 s episode = 2000 steps.

**vs the paper:** the paper uses a UR5 arm with 6 joints. We use one sliding
board. On purpose — the paper's key idea is the **labeling**, and that part
does not depend on the robot.

---

## 2. One Episode — `src/env.py`

`BoardEnv` is the handle we use to run the world.

```
1. Put the cube 11 cm above the board, in the air.
2. Wait 1 second. The cube drops and sits still on the board.   <- reset()
3. Wait 0.5 more seconds. Nothing moves.
4. Start pushing the board sideways. Push harder and harder.    <- step()
5. The board gets fast. The cube slides backward on the board.
6. If the cube slides off the edge and falls  -> FAILURE        <- cube_fell()
   If it stays on for 4 seconds              -> SUCCESS
```

**We never touch the cube. We only push the board.**

The cube just sits there. Only **friction** holds it. When the board speeds up,
the cube wants to stay where it is, and that gap is the **slip**.

> Like standing in a bus. The bus starts fast, you fall backward. Hold the
> strap tight (high friction) and you are fine. Hold it loose and you fall.

So the number we care about most is `rel_pos`: **how far the cube has slid
from the middle of the board.** If it keeps growing, the fall is coming.

The model never sees the board or the cube directly. It only sees these
numbers, and it must say "this one is going to fall" *before* it happens.

---

## 3. Collecting Data — `src/data_collection.py`

**Goal:** run 3000 episodes, each with different settings, so we get a mix of
failures and successes. This is the raw material for training.

| # | function | what it does |
| --- | --- | --- |
| 0 | (constants) | `FORCE_RANGE` and 5 more random ranges, all at the top of the file |
| 1 | `run_episode` | runs **one** episode, in the 8 steps below |
| 1-1 | └ pick 4 randoms | push force, friction, cube mass, ramp time — new every time |
| 1-2 | └ write to `model` | put the new friction and mass into `model` (**before `reset`!**) |
| 1-3 | └ `reset` | let the cube land on the board |
| 1-4 | └ force profile | wait 0.5 s → push harder and harder → hold at max |
| 1-5 | └ record | save 6 numbers, one row per step |
| 1-6 | └ catch the fall | if the cube drops, stop now and save the time as `fail_time` |
| 1-7 | └ catch a win | if it holds on for 4 s, mark it a success |
| 1-8 | └ return | records + failed? + `fail_time` + the 4 random values |
| 2 | `collect` | calls `run_episode` 3000 times |
| 3 | `scripts/01_collect_data.py` | saves it all to `data/trajectories.npz` |

A pair `(a, b)` is a **range** → random every episode. A single number is fixed.

| constant | value | goes to |
| --- | --- | --- |
| `FORCE_RANGE` | `(0.2, 1.6)` | force profile — `gear=50`, so **10 to 80 N** |
| `FRICTION_RANGE` | `(0.2, 0.8)` | `model` — 0.2 slippery, 0.8 grippy |
| `CUBE_MASS_RANGE` | `(0.05, 0.3)` | `model` — **50 to 300 g** |
| `ACCEL_PHASE_SEC` | `(0.3, 1.5)` | force profile — 0.3 s sharp, 1.5 s smooth |
| `MAX_EPISODE_SEC` | `4.0` | fixed — hold this long and it is a success |
| `IDLE_SEC` | `0.5` | fixed — a sure **safe** window at the start |

**Why randomize?** With the same force and friction every time, the model just
memorizes "this setting = fall". Spreading the settings makes it learn the
**slipping itself**.

Each episode returns 4 things:

| key | what | used by |
| --- | --- | --- |
| `records` | one row per step, up to 2000: `time` = seconds since the push phase began, `rel_x`/`rel_y` = how far the cube slid off centre, `vel_x`/`vel_y` = how fast it is sliding, `contact` = total contact force | training input |
| `failed` | true / false | labeling |
| `fail_time` | when the cube dropped (`None` if it held on) | start point of the backtrack |
| `params` | the 4 randoms we drew: `force_mag` (how hard), `accel_sec` (how fast we ramp up), `friction`, `cube_mass` | **replay** |

**`params` matters most.** Because the sim is deterministic, those 4 numbers
let us **replay the exact same episode** later. Section 4 stands on this.

---

## 4. Finding `t_stop` — `src/backtracking.py`

**Goal:** for each failed episode, find **the last moment where hitting the
brake would still have saved the cube**. We call it `t_stop`. This is the key
idea of the paper.

| # | function | what it does |
| --- | --- | --- |
| 0 | (constants) | search step, brake strength, and 3 more |
| 1 | `_apply_params` | put the 4 saved random values back into `model` |
| 2 | `replay_with_estop` | runs **one** replay with a brake, in the 4 steps below |
| 2-1 | └ set up | write the params, then `reset` |
| 2-2 | └ before the brake | push exactly like the original run |
| 2-3 | └ after the brake | push against the board's own speed until it stops |
| 2-4 | └ verdict | did the cube fall? return true / false |
| 3 | `find_t_stop` | step back from `t_fail` by 0.05 s, repeat 2, return the **first time it survives** |
| 4 | `scripts/02_compute_tstop.py` | run 3 on all 1228 failures, save to `data/tstop.npz` |

The whole idea in three lines:

```
Replay the same episode again and again, each time braking a bit earlier.
At some point the cube stops falling.
That border is t_stop.
```

- **Result:** 3000 episodes → 1228 failures, and all 1228 found a `t_stop`. The gap `t_fail - t_stop` is **0.25 s at the median** (0.10 - 1.55) — that is all the warning time a model gets.
- **vs the paper:** the paper bisects; we scan back in fixed 0.05 s steps, which drops the "braking earlier is always safer" assumption.
- **Fixed:** board friction was switched off, and MuJoCo takes the **max** of the two geoms, so a board fixed at 0.4 erased the bottom third of `FRICTION_RANGE` (failures 36.7% → **40.9%** once re-enabled). `MAX_ITERS` 40 → 80 (only 22% headroom was left). A comment wrongly credited `LAMBDA_SEC` to the paper.
- **Still open:** `find_t_stop` returns `0.0` when it finds nothing, but the rest of the code means "n/a" by `-1.0`, so `labeling.py` would draw a wrong curve. 0 cases today.
- **Checked and clear:** no cube is mid-fall at the last recorded step — all 1772 successes end touching the board with slip < 1e-4 m/s, and the latest failure lands at 2.63 s.

---

## 5. Drawing the Risk Curve — `src/labeling.py`

So far we only know **two moments**: `t_stop` and `t_fail`. But the model has to
answer "how risky is it *right now*" at every step. So we join the dots into a
curve — one curve per episode, the same length as its `records`.

| # | function | what it does |
| --- | --- | --- |
| 0 | (constants) | `BASE_OFFSET_SEC = 1.0`, `TIME_COL = 0` |
| 1 | `label_trajectory` | draws the curve for **one** episode, in the 4 steps below |
| 1-1 | └ easy case | an episode that held on is **0.0 the whole way** |
| 1-2 | └ pin 3 points | `(t_base, 0.0)`, `(t_stop, 0.5)`, `(t_fail, 1.0)` |
| 1-3 | └ join them | a PCHIP (monotone Hermite) spline fills the gaps |
| 1-4 | └ outside | before `t_base` it is 0, after `t_fail` it is 1 |
| 2 | `label_dataset` | runs 1 on all 3000 episodes |
| 3 | `scripts/03_label_check.py` | plots a few curves so you can eyeball them |

```
risk 1.0 ┤                        ╱   t_fail  (it fell)
         │                    ╱
risk 0.5 ┤─ ─ ─ ─ ─ ─ ─ ─ ╱       t_stop  (last chance)
         │            ╱
risk 0.0 ┤────────╱
         └──────────────────────────────
              t_base
```

**0.5 is the line that matters.** The moment the model's output crosses 0.5 is
its "brake now" call, and it has to land **before** `t_stop` to count.

Only 2 points are real measurements; the rest is drawn in. That is on purpose —
0/1 labels teach nothing about risk *building up*, while a smooth curve does.
The paper argues the same and also uses a Hermite spline.

- **Why PCHIP:** it is monotone, so the curve never dips. A plain cubic spline overshoots and would let risk fall back down, which makes no sense for danger that is building.
- **Fixed:** `t_base` used to clamp at `0.0`, so for any episode with `t_stop < 1.0 s` — most of them, the median is 0.9 s — risk started rising at t=0, inside the idle window where the board has not moved yet. Identical inputs, different targets. It now clamps at `IDLE_SEC`, so **everything before 0.5 s is 0**.
- **vs the paper:** the paper pins its 0 anchor at `t_0` (episode start), giving a long gentle ramp; ours starts at `max(0.5, t_stop - 1.0)`, so the ramp is shorter and steeper.
- **Not reproduced:** the paper's Table III compares Hermite / Bézier / Linear / Step labels and shows Hermite wins. We only built Hermite, so that claim is untested on our data.
- **Known gap:** a successful episode is labelled 0 all the way through, even the 4% that slid over 100 mm before settling. The paper does the same — `t_stop` only exists for failures.

---

## 6. Cutting It Into Samples — `src/features.py`

A model cannot read a whole episode — it must answer from **what it has seen so
far**. So we slide a window along and make one question per step:

```
input  = the last 0.25 s      answer = the risk on the very next row
rows   0..124  ->  risk[125]
rows   1..125  ->  risk[126]
rows   2..126  ->  risk[127]   ... and so on
```

| # | function | what it does |
| --- | --- | --- |
| 0 | (constants) | `WINDOW_SEC 0.25` → `WINDOW_STEPS 125`, `STRIDE 5` → `STEPS_KEPT 25`, and which columns to read |
| 1 | `input_dim` | 25 rows x 4 numbers = **100** — the model's input size |
| 2 | `make_samples` | slices one episode into windows, thins by `STRIDE`, flattens each to one row of 100 |
| 3 | `build_dataset` | runs 2 over a list of episodes and stacks the result |

- **Why thin by 5:** rows 0.002 s apart are nearly identical. Keeping 1 in 5 gives 0.01 s spacing — same information, one fifth the size.
- **`time` is left out on purpose.** With it, the model would memorise "1.2 s means danger" instead of reading the actual state.
- **Split by episode, never by sample.** Neighbouring rows of one episode are almost the same data; splitting by row would leak the test set into training and inflate the score.
- **Cost of flattening:** the MLP sees 100 loose numbers and is not told they are a time series. A CNN would keep that structure — which is what the paper uses.
- **Untested:** the `contact` feature set (adds contact force) is defined but never run; `04_train.py` is hard-coded to `baseline`.

---

## 7. The Model — `src/model.py`

100 numbers in, one risk out. The whole file is 19 lines.

```
100  →  Linear(100,64) → ReLU → Linear(64,64) → ReLU → Linear(64,1) → Sigmoid  →  risk
```

| # | function | what it does |
| --- | --- | --- |
| 1 | `__init__` | stacks the layers. `Linear` mixes numbers, `ReLU` keeps it from collapsing into one straight line, `Sigmoid` squeezes the output into [0,1] |
| 2 | `forward` | runs a batch through and drops the trailing dim so it matches the labels' shape |

- **~10,000 parameters.** The paper's ResNet152 branch has over 60 million.
- **This is where we differ most from the paper.** No past risk, no relative motion from ICP, no camera — just position and absolute velocity.
- **Beats the rule baseline.** Precision **0.682** vs **0.480** for a
  one-line rule (`|rel_x| > 150 mm`). Full table in §9.
- The first version scored 0.410 and lost to the rule. The fix was training,
  not architecture: balanced batches, BCE+MSE loss, and an 8:1:1 split (§8).
- **Next lever: past risk** — the paper's biggest ablation term
  (0.995 → 0.314 in their setup).

---

## 8. Training — `src/train.py`

| # | function | what it does |
| --- | --- | --- |
| 0 | (constants) | `RISK_THRESHOLD = 0.5` is the one that matters — the same 0.5 that labels `t_stop`, splits the batches, and fires the alarm |
| 1 | `split_trajectories` | shuffles the 3000 episodes into **2400 / 300 / 300** |
| 2 | `_balanced_sampler` | forces each batch to ~half high-risk, half low-risk |
| 3 | `_loss_fn` | `ALPHA * BCE + (1 - ALPHA) * MSE` — the paper's Eq. 4 |
| 4 | `train_model` | build → normalise → 30 epochs → restore the best |
| 5 | `scripts/04_train.py` | saves weights, normalisation stats, and all three index sets |

```
2400 episodes -> 3,220,268 samples (100 numbers in, 1 risk out)
             -> batches of 256, resampled to 50/50
             -> scored by BCE + MSE, 30 epochs
             -> keep epoch 6, the best on validation
```

- **The 87.7% problem.** Almost nine in ten samples sit at risk < 0.01, because successful episodes run the full 2000 rows while failures stop early. A model that always answers 0 is right most of the time, so it learned to answer late. `_balanced_sampler` gives each rare high-risk sample a weight of `1/n_high`, so the two groups draw with equal total probability — the sample is seen ~9 times per epoch instead of once.
- **Why two losses on one output.** The label construction pins risk = 0.5 exactly at `t_stop`, so "risk ≥ 0.5" and "past `t_stop`" are the same event. That lets one number be read as a regression target and a classification target at once. MSE cares about distance and is too forgiving near the boundary; BCE cares about which side and is too forgiving far from it.
- **Why 8:1:1.** The old split used the test set both to pick the best epoch and to score it, which quietly inflates the result. Validation now picks; test is untouched until evaluation.
- **What it bought:** precision 0.410 → **0.682**, late detections (FP-2) 57% → 16%, best epoch 3 → 6. The model now beats the rule baseline for the first time.
- **What it cost:** false alarms 3.8% → 15.8%. Seeing rare danger nine times as often made the model eager. `ALPHA` and past risk are the levers to trade some of that back.
- **Three seeds, not one.** `SPLIT_SEED` fixes which episodes go where and `SAMPLER_SEED` fixes the batch draw, but weight init was left free, so repeat runs on identical data drifted by a trajectory or two. `INIT_SEED` closes that — two runs now print byte-identical logs.
- **`ALPHA = 0.5` is a guess** — the paper never states its value. Its ablation shows BCE alone gives precision 0.574 / eta 0.990 and MSE alone 0.980 / 0.855, so the two pull in opposite directions and the mix is worth sweeping.

---

## 9. Scoring — `src/evaluate.py`

For each of the 300 held-out episodes: predict a risk curve, find where it first
crosses 0.5, and ask whether that lands before `t_stop`.

| # | function | what it does |
| --- | --- | --- |
| 1 | `predict_trajectory` | slides the same window along one episode and returns `(times, risk)` |
| 2 | `first_crossing` | the first time risk reaches 0.5 — the "brake now" call. `None` if it never does |
| 3 | `warning_metrics` | miss rate, false alarm rate, and **lead time** = alarm − `t_stop` in seconds |
| 4 | `paper_metrics` | the five outcomes, then precision / accuracy / recall and eta |
| 5 | `rule_first_crossing`, `fit_rule_threshold` | the baseline: alarm when `|rel_x|` passes a threshold |
| 6 | `scripts/05_evaluate.py` | runs both, prints both, saves the plots |

### The five outcomes

| | episode | model | |
| --- | --- | --- | --- |
| **TP** | fell | warned **before** `t_stop` | ✅ |
| **TN** | held on | stayed quiet | ✅ |
| **FN** | fell | never warned | ❌ missed |
| **FP-1** | held on | warned | ❌ false alarm |
| **FP-2** | fell | warned **after** `t_stop` | ❌ too late to brake |

**Splitting FP is the paper's point.** FP-1 means too eager, FP-2 means too slow —
opposite problems needing opposite fixes, and a single false-positive rate hides
which one you have.

**A caveat worth stating.** The positive class here is a *timely* warning, not
just "this will fail". A correct-but-late detection lands in FP-2, where plain
classification would call it a TP. That is a defensible choice — a warning that
cannot prevent the fall costs an intervention and buys nothing — but it means
this precision is not comparable to a precision reported elsewhere.

**eta = alarm time / `t_stop`**, averaged over true positives only. 1.0 means the
alarm fired at the last moment that still works, wasting the least task time.
Because it ignores the failures caught late, a high eta on its own means nothing —
read it next to precision.

### Results on 300 held-out episodes

| | Precision | Accuracy | Recall | eta | TP | TN | FN | FP-1 | FP-2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **PREFAIL (ours)** | **0.682** | **0.840** | 1.000 | 0.909 | 103 | 149 | 0 | 28 | 20 |
| rule baseline | 0.480 | 0.783 | 1.000 | 0.956 | 60 | 175 | 0 | 2 | 63 |
