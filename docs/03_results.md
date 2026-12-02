# 3. Reading the results

## 3.1 What is in the output folder

`outputs/car_stap_lab/bin<N>_Raw_0/`

| File | What it is |
|---|---|
| `results.json` | every number, one entry per test condition |
| `targets_truth.json` | the answer key: where the 12 fake cars are and how fast they move |
| `<condition>_sinr_loss_roc.png` | one picture per test condition (see 3.6) |
| `results_v<N>.json` | only if present: results in an older format, kept aside automatically. Do not use them (v1: MDV 30-50% too good; v2-v3: detector scoring artifacts, see 3.4) |

A test condition is named `<road>_cnr<strength>_nt<training bins>_<policy>`, for example
`clean_cnr30_nt128_contaminated` = smooth road, clutter 1000x the noise, 128 training range bins,
fake cars left in the training data.

## 3.2 The words, in plain English

**The task.** The radar sees the road (clutter) and cars (targets). The road is huge and bright;
a car is small. The road and a car only look different by their speed relative to the radar. Each
STAP method is a filter that tries to remove the road and keep the cars.

| Word | Plain meaning |
|---|---|
| **clutter** | echo from the road, verges, signs: everything that is not moving by itself |
| **CNR** | how much stronger the clutter is than the radar's own noise. 20 dB = 100x, 30 dB = 1000x, 40 dB = 10000x |
| **training data** | the nearby range bins a method looks at to learn what the clutter looks like before filtering the bin it is testing |
| **clean / contaminated training** | whether the fake cars are removed from that training data (clean, best case) or left in (contaminated, what happens in real life: you do not know where the cars are) |
| **notch** | the speeds a method cannot see because it removes them along with the road |
| **MDV** (minimum detectable velocity) | how different a car's speed must be from the road's before the method can see it. **Smaller is better.** 6 m/s = a car must move about 22 km/h faster or slower than the road appears to move |
| **Pd** (probability of detection) | the fraction of the fake cars found. **Higher is better.** 0.78 = 78 of 100 |
| **false alarm** | the detector says "car" where there is none |
| **Pfa** (false-alarm rate) | the fraction of empty cells wrongly called a car. 1x10^-3 = 1 in 1000 |
| **CFAR** | the real detector: in each cell it compares the filter output to the average of the cells around it, and calls "car" if it is more than a set factor higher. The factor is chosen to give a target false-alarm rate |
| **ideal (clairvoyant) detector** | a detector that is told the true noise level, which a real radar cannot know. Its Pd is a best case |
| **fair Pd** | Pd of the real detector with its threshold set so that every method has exactly the same measured false-alarm rate (1 in 1000). **This is the number to compare methods with** |
| **ghost** | a false "car" at the distance of a real (here: fake) car but at the wrong speed: the filter lets some of a strong car leak into other speeds |
| **real object** | something actually in your recording (e.g. the car ahead): the detector finding it is correct, so it is not counted as a false alarm |

## 3.3 The methods

| Method | What it does |
|---|---|
| `nonadaptive` | no learning: a plain beam and speed filter. The baseline every other method must beat |
| `mvdr` | learns the full clutter picture (64 numbers per cell) and builds the best filter for it. Strongest, but needs the most training data |
| `nscm` | MVDR, but every training cell is first scaled to the same brightness, so a few bright cells cannot dominate |
| `efa` | MVDR on a small piece: 3 neighbouring speeds x 4 antennas = 12 numbers. Needs much less training data |
| `jdl` | MVDR on 3 nearby directions x 3 nearby speeds = 9 numbers. Same idea as EFA, different piece |
| `pc` | finds the few strongest clutter patterns and removes only those |

## 3.4 How to read the numbers (and what not to conclude)

1. **Compare MDV first.** It is the most reliable number: it does not depend on the detector.
2. **Then compare the fair Pd** (`cfar.0.001.matched_pd`): every method gets the same measured
   false-alarm rate, so the one that finds more cars is genuinely better. Also look at `ghost_rate`:
   MVDR, NSCM and PC make about 10x more ghosts next to strong cars than EFA and JDL.

   How the false alarms are counted (each point was a measured problem in the first version):
   * a fake car's echo spreads over about +-8 speed steps; none of that is counted as a false alarm;
   * detections at a fake car's distance but another speed are ghosts, counted separately;
   * real objects in the recording (found on the recording alone, before anything is added) are
     true detections, not false alarms;
   * fake cars next to each other in distance have very different speeds, so one never hides
     another (in the first version they hid each other by up to 13 dB).

   With this, on the smooth and spiky roads the textbook detector (set for 1 in 1000) really gives
   1 in 1000 to 1 in 10000 for every learning method: it works. The no-learning baseline leaves road
   echo behind and gets 1 in 100 to 1 in 700. On the messy road every method gets 1 in 20 to 1 in
   100: those are genuine false alarms on the bright guard-rail-like points and the clutter step.
3. **Pd values move in steps of about 0.01** (120 fake-car sightings per condition), so differences of
   0.01-0.02 are noise. The 1-in-1000 threshold is set from about 45,000 empty cells (about 45 false
   alarms) for most methods, but only about 11,000 (about 11) for JDL, which tests 4x fewer speeds,
   so JDL's fair Pd is less precise.
4. **MDV moves in steps of about 0.45 m/s** (the speeds tested are 0.9 m/s apart; JDL can only test
   16 speeds, so its steps are 1.8 m/s). Smaller differences cannot be seen.
5. **MDV = 29 m/s means "blind"**: the method removed every speed. `mdv_all_blind: true` says so
   explicitly.
6. **Clutter strength is an average over 30-100 m.** Near bins are about 8 dB stronger, far ones about
   8 dB weaker.

## 3.5 `results.json`, the fields that matter

Per test condition (`runs.<condition>`):

| Field | Meaning |
|---|---|
| `scenario`, `cnr_db`, `num_training`, `training_policy` | which condition this is |
| `measured_cnr_db` | clutter strength actually achieved (should equal `cnr_db`) |
| `spikiness.power_moment` | how uneven the clutter brightness is (1 = even; bigger = spikier) |
| `backend`, `precision`, `evaluate_seconds` | where and how fast it ran |
| `test_frames_abs`, `test_range_m` | which frames and distances were tested |
| `evaluation.methods.<method>` | the scores, below |

Per method (`evaluation.methods.<method>`):

| Field | Meaning |
|---|---|
| `mdv_mps.5db`, `mdv_mps.3db` | MDV in m/s (5 dB = the headline number; 3 dB = a stricter version) |
| `mdv_all_blind` | true = the method is blind at every speed |
| `cfar.0.001.matched_pd` | **fair Pd**: cars found at a measured false-alarm rate of exactly 1 in 1000 (same for every method) |
| `cfar.0.001.pd`, `cfar.0.001.pfa_empirical` | the textbook detector set for 1 in 1000: cars found, and false-alarm rate actually measured. Same for `cfar.0.01` |
| `cfar.0.001.threshold_raise_db` | how much the textbook threshold has to be raised (+) or can be lowered (-) to get exactly 1 in 1000 |
| `cfar.0.001.ghost_rate` | fraction of cells at a fake car's distance (but not its speed) that fire |
| `cfar.0.001.real_object_detections` | detections on real objects of the recording (correct, not false alarms) |
| `cfar_roc` | the curve in the right-hand plot |
| `pd_at_pfa_0.001` | Pd of the ideal detector at a true 1-in-1000 false-alarm rate (best case) |
| `sinr_loss_db` | per speed tested: how much worse than a perfect noise-only radar (0 dB = perfect, -20 dB = 100x worse). This is the curve in the plot |
| `mean_sinr_loss_clear_db` | the same, averaged over speeds away from the notch |
| `per_target_output_sinr_db` | how strongly each fake car stands out after filtering |
| `weight_seconds_per_bin` | compute time per range bin |

## 3.6 The plot (`<condition>_sinr_loss_roc.png`)

* **Left: SINR loss vs speed.** One line per method. The dip is the notch around the road's speed. A
  narrower, shallower dip is better. Its half-width at -5 dB is the MDV.
* **Right: the real detector.** Fraction of fake cars found (up) against measured false-alarm rate
  (along). The dotted line is 1 in 1000: where each curve crosses it is the fair Pd. Higher is better.

## 3.7 bin0 so far (smooth road, clutter 1000x noise, fake cars left in the training data)

| Method | MDV (m/s) | Fair Pd (all at 1 false alarm in 1000) | Ghosts next to strong cars |
|---|---|---|---|
| nonadaptive | 18.1 | 0.17 | 1 in 780 |
| efa | 8.6 | 0.84 | 1 in 500 |
| pc | 11.3 | 0.73 | 1 in 40 |
| mvdr | 6.3 | 0.86 | 1 in 56 |
| nscm | 8.2 | 0.95 | 1 in 65 |
| jdl | 7.2 | 0.85 | 1 in 830 |

What it says (all 30 test conditions):
* **NSCM finds the most cars in almost every smooth/spiky condition** (fair Pd 0.88-1.00).
* **Narrowest notch (lowest MDV):** MVDR with realistic training; NSCM with clean training.
* **EFA and JDL are almost as good and, on the smooth and spiky roads, make about 10x fewer ghosts**
  than MVDR, NSCM and PC.
* **PC is the most hurt by fake cars in the training data** (fair Pd 0.83 -> 0.73, MDV 5.9 -> 11.3
  m/s at 30 dB).
* **Spiky clutter changes little.**
* **The messy road is hard:** at 1000x clutter the best (MVDR, JDL) find about 56% of the cars with
  realistic training; at 10000x every method is blind (MDV 29 m/s).
