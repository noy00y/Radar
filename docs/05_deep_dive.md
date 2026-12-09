# 5. Deep dive: everything this repo does, the math behind it, and how to read the results

This is the long version of [0. What this repo does](00_what_this_repo_does.md). It walks through
the whole project in order -- physics, math, code, results -- and explains every table the scripts
print. Formulas are written in plain text (`x^H` = conjugate transpose, `R^-1` = matrix inverse,
`dB` = 10 log10 of a power ratio: +3 dB = x2, +10 dB = x10, +20 dB = x100).

Contents

1. The problem in one paragraph
2. From radio waves to numbers (FMCW radar)
3. The snapshot, the steering vector and the clutter ridge
4. STAP: the optimal filter and how we approximate it
5. The six methods, one by one
6. Contaminated training data and self-nulling (why the AI is needed)
7. The hybrid test bench: real data + fake road + fake cars
8. The survey and the highway world (how "realistic but stronger" is built)
9. How the benchmark runs
10. The metrics, exactly as computed
11. Reading `summary.md` (step 5 results)
12. The AI censor: what it is, what it should improve, what it cannot
13. Reading `comparison.md` (step 6 results)
14. The live test (step 7)
15. Ego speed
16. Engineering: GPU, caching, resuming, versions, tests
17. Limits and open questions

---

## 1. The problem in one paragraph

A radar on a moving car receives echoes from everything. Stationary things (road, barriers,
poles, gantries) are **clutter**; because we drive forward, all of it appears to rush towards us,
each piece at a speed set by its direction. Moving cars are **targets**. A car whose apparent
speed is close to the clutter's at the same angle is buried in it. **STAP** (Space-Time Adaptive
Processing) learns the clutter's structure across antennas (space) and chirps (time) from the data
and cancels it. It needs clean learning data; other cars in that data make it cancel cars too.
This repo measures how well six STAP methods work on our dashboard radar on a highway, how much
cars in the learning data hurt, whether a simple AI can pick clean learning data, and finally runs
the chosen method on the real drives.

---

## 2. From radio waves to numbers (FMCW radar)

**Hardware**: TI IWR1843BOOST (77 GHz, 4 receive antennas, one transmitter used) + DCA1000EVM
(streams raw samples). Waveform in `configs/radar_capture_vehicle_highway.yaml`.

### 2.1 Range: frequency of the beat tone

Each **chirp** is a tone sweeping upward at `S` = 11.0 MHz/us for 29.5 us. An echo from range `R`
returns after `tau = 2R/c`, so it is a copy of the chirp shifted by `tau`. Mixing transmitted and
received signals leaves the **beat tone** at

```text
f_b = S * tau = 2 S R / c        =>   R = c f_b / (2 S)
```

The ADC takes 240 complex samples at 10 MHz (24 us). An FFT of these samples (**fast time**) turns
beat frequency into **range bins**. Resolution `c / (2B)` with `B = S x 24 us = 264 MHz` is
0.57 m; the FFT is padded to 256 points, so bins are every 0.53 m. The 10 MHz sample rate limits
the range to 136 m; we process 8-115 m.

Code: `src/radar_stap/adc_loader.py` (decodes the DCA1000 file: 16-bit I/Q, per-chirp RX layout),
`capture.range_fft` (window + FFT), `capture.load_capture_file`.

### 2.2 Speed: phase change from chirp to chirp

Between two chirps (period `T_c` = 33.5 us) an object at radial speed `v` moves `v T_c`; the round
trip changes by `2 v T_c`, so the echo phase advances by

```text
delta_phi = 4 pi v T_c / lambda          (lambda = c / 77 GHz = 3.9 mm)
```

An FFT across the 16 chirps of a frame (**slow time**) turns this phase rate into **Doppler bins**:

```text
speed resolution       lambda / (2 N T_c) = 3.6 m/s      (N = 16 chirps)
max unambiguous speed  lambda / (4 T_c)   = +-29 m/s     (104 km/h)
```

A speed beyond +-29 m/s produces a phase step beyond +-pi, which is indistinguishable from a
smaller one: it **wraps** (aliases) to the other end of the axis. Our drives are at ~30 m/s, so the
clutter straight ahead (-30 m/s) shows up at about +28 m/s. Using two transmitters in turns would
double `T_c` and halve this limit (14.5 m/s) -- one of the reasons we use one transmitter.

Code: `capture.doppler_fft`, `stap.SpaceTimeModel.doppler_grid / velocity_of`.

### 2.3 Angle: phase change from antenna to antenna

The 4 receive antennas are half a wavelength apart. An echo from angle `theta` reaches each next
antenna with extra phase `pi sin(theta)`. With 4 antennas the beam is coarse, roughly 30 deg.

### 2.4 One frame

Every 20 ms the radar sends 16 chirps (0.54 ms of chirping, the rest idle). After the range FFT, a
frame is a cube **range bins x 16 chirps x 4 antennas**. A 60 s recording is 3000 frames.

---

## 3. The snapshot, the steering vector and the clutter ridge

### 3.1 Snapshot

Take one range bin of one frame: 16 chirps x 4 antennas = **64 complex numbers**. Stack them into a
vector `x` of dimension `D = 64`: the **space-time snapshot**. Everything STAP does happens on these
vectors, one range bin at a time. Code: `stap_lab.to_snapshots(cube, cc, rx_calibration)` returns
all snapshots `(frames, range bins, 64)`; it applies the per-channel calibration (section 8.1).

### 3.2 Steering vector

A single ideal target at angle `theta` and radial speed `v` produces a snapshot proportional to its
**steering vector**

```text
s(theta, v) = b(v) (x) a(theta)        (Kronecker product)
a(theta)[m] = exp(j pi m sin(theta))           m = 0..3   (antennas)
b(v)[l]     = exp(j 4 pi v l T_c / lambda)     l = 0..15  (chirps)
```

i.e. a known pattern of 64 phases. Code: `stap.SpaceTimeModel.steering(direction, nu_grid)`. The
filters are tested for **64 Doppler hypotheses** (speed steps of 0.9 m/s across the +-29 m/s span);
`jdl` uses the 16-point grid.

### 3.3 The clutter ridge

A stationary patch at angle `theta` (from straight ahead) and small elevation `epsilon` approaches at

```text
v_clutter = -v_car cos(theta) cos(epsilon)
```

Each angle has its own clutter speed. Plotted on an angle x speed map, all clutter lies along a
curve: the **clutter ridge**. A moving car is a point off that curve. Separating them needs angle and
speed **jointly**, which is exactly what a 64-dimensional space-time filter can do and a
beam-only or Doppler-only filter cannot.

Forward-looking makes it harder: near straight ahead `cos(theta)` hardly changes, so the mainbeam
clutter piles up around `-v_car` (where oncoming and stopped cars are). Close to the radar
`epsilon` changes quickly with range, so the clutter speed depends on range (non-stationary): the
reason processing starts at 8 m.

### 3.4 Clutter covariance

The clutter is many random scatterers along the ridge. Its statistics over many range bins are
described by the **covariance matrix**

```text
R = E[ x x^H ]        (64 x 64, Hermitian, positive definite)
```

Its large eigenvalues/eigenvectors span the "clutter subspace" (the directions in 64-dim space where
the clutter lives); the rest is receiver noise (`sigma^2 I`). For our geometry the clutter subspace
has only a modest number of dimensions, because 4 antennas and 16 chirps resolve only so many
(angle, speed) cells on the ridge.

---

## 4. STAP: the optimal filter and how we approximate it

### 4.1 The optimal filter

A space-time filter is a weight vector `w`: output `y = w^H x`. For a target `a s` in interference
`n` (clutter + noise, covariance `R`), the output **SINR** (signal to interference-plus-noise ratio) is

```text
SINR(w) = |a|^2 |w^H s|^2 / (w^H R w)
```

Maximising it gives the classic result

```text
w_opt = R^-1 s / (s^H R^-1 s)          (scaled so w^H s = 1: "distortionless")
SINR_opt = |a|^2 s^H R^-1 s
```

Intuition: `R^-1` "whitens" the interference: it shrinks the directions where clutter is strong
and leaves noise-only directions alone, so the filter puts deep **nulls** on the clutter ridge and
passes the look direction. This filter is also called **MVDR** (minimum variance distortionless
response): of all filters with `w^H s = 1`, it has the least output interference power. All six
methods in this repo are scaled to `w^H s = 1` (`stap.normalize_distortionless`), so their outputs
are directly comparable.

### 4.2 SINR loss

The best possible case is noise only: `SINR = |a|^2 D / sigma^2`. The **SINR loss** of a filter at
each speed is how far it falls short of that:

```text
loss(v) = SINR(w, v) / (|a|^2 D / sigma^2)         (0 dB = as good as no clutter)
```

Near the clutter speed the loss dips deeply (the **notch**): a target there is cancelled along with
the clutter. Away from it a good filter is close to 0 dB.

### 4.3 Estimating R: training data

`R` is unknown. It is estimated from **training snapshots** `x_k` from other range bins of the same
frame(s), assumed to hold the same kind of clutter and no target:

```text
R_hat = (1/L) sum_k x_k x_k^H                       (sample covariance)
```

Our settings (`stap:` in the capture config):

* training bins: the nearest **128** range bins around the test bin, skipping **4 guard bins** on
  each side (a car spans ~2 bins; the guard keeps the test cell's own car out) --
  `stap.select_training_bins`;
* training frames: the test frame and its two neighbours (**3 frames**; the scene moves about one
  range bin per frame at 50 Hz, so the clutter is still similar). Corrupt neighbours are skipped;
* **forward-backward averaging**: for one transmitter with evenly spaced antennas and chirps, `R`
  has a symmetry (persymmetry) that lets every snapshot be used twice (`R_fb = (R + J R^* J)/2`).

Total `L` = 128 x 3 x 2 = **768** samples for `D = 64` unknowns per dimension.

**How many samples are enough?** (Reed-Mallett-Brennan): with `L` clean Gaussian samples, the
average SINR of the estimated MVDR filter relative to the optimum is `(L - D + 2)/(L + 1)`. At
`L = 2D` this is about one half: **3 dB** loss. At our 768 it is ~0.92 (0.4 dB). With fewer
samples than `D`, `R_hat` cannot even be inverted.

**Diagonal loading**: `R_hat + delta I`, with `delta` = the noise floor (mean of the smallest 25% of
eigenvalues; `loading_mode: noise_eig_relative`, `loading_value: 1`). It stops the inverse from
blowing up the noise-like directions, which are poorly estimated, and makes every method stable.

Code: `covariance.py` (sample covariance, forward-backward, loading), `stap.py` (the methods),
`batched.run_adaptive_frames` (all test cells and frames at once; section 16).

---

## 5. The six methods, one by one

All six return a distortionless weight `w` for every (range bin, frame, speed hypothesis). Look
direction: straight ahead (0 deg). Code: `stap.build_method(name, ...)`; JDL in
`stap_lab.JointDomainLocalized`.

### 5.1 `nonadaptive`: the reference

```text
w = (t . s) / sum(t)        t = taper (Hann in time, rectangular in space)
```

A fixed beam + Doppler filter: just "look in this direction at this speed". It learns nothing, so it
is immune to bad training data (clean and contaminated give identical numbers -- a built-in sanity
check). Its weakness: the taper's sidelobes let strong clutter from other angles/speeds leak in, and
its notch is wide. Typical result: MDV ~17 m/s, worst Pd once clutter is strong.

### 5.2 `mvdr`: full-rank sample-matrix inversion

```text
w = R_hat^-1 s / (s^H R_hat^-1 s)
```

The textbook optimum with `R` estimated (section 4). Adapts all 64 degrees of freedom: deepest and
narrowest notch (best MDV). Weaknesses: needs ~2D = 128 clean samples, costs a 64x64 solve per
range bin, and every training snapshot counts in proportion to its **power** -- one very bright
snapshot (a near car) can dominate `R_hat`.

### 5.3 `nscm`: normalized sample covariance

```text
R_nscm = (1/L) sum_k  x_k x_k^H / (x_k^H x_k / D)          then MVDR with R_nscm
```

Each training snapshot is divided by its own power first, so every snapshot gets an equal vote on
the *shape* of the interference, whatever its brightness. It is the standard estimator for
**compound-Gaussian** (spiky) interference, where the power varies wildly from cell to cell but the
shape is the same. Cost: it throws away true power information, which adds estimation noise and
widens the notch (worse MDV than MVDR).

### 5.4 `pc`: principal components (eigencanceller)

```text
R_hat = U Lambda U^H ;   U_k = eigenvectors whose eigenvalue > threshold x noise floor
w ∝ (I - U_k U_k^H) s
```

Find the k dominant directions (the clutter subspace) and project them out of the look vector. It
needs far fewer samples than MVDR (only the dominant subspace must be estimated). Weakness: it
trusts the *strongest* directions to be clutter. A bright car in the training data becomes one of
those directions and gets projected out together with every target that resembles it.

### 5.5 `efa`: adjacent-bin post-Doppler (extended factored approach)

For each speed hypothesis: Doppler-filter each antenna's 16 chirps into **3 adjacent Doppler bins**,
then run MVDR on the resulting 3 x 4 = **12**-dimensional vector (`w = T w~`, `T` the Doppler
filters). Rationale: after Doppler filtering, the clutter that matters for one speed lives only at
the few angles whose clutter speed falls in those bins, so a small adaptive problem suffices.
Needs ~24 samples instead of ~128, solves 12x12 systems. Weakness: less freedom, so a wider notch
and less suppression of strong clutter far from the look speed.

### 5.6 `jdl`: joint domain localized

Transform the snapshot to angle-Doppler (2D DFT: beams x Doppler bins), keep a **3 x 3 block** of
beams x Doppler bins around the look direction, and run MVDR in that **9**-dimensional space. Needs
~18 samples. Requires the Doppler grid to equal the 16 DFT bins. Weakness like EFA: less freedom.

### 5.7 Summary of the trade-off

| method | adaptive dims | samples for ~3 dB | sensitive to bright training cells | expected strength |
|---|---|---|---|---|
| nonadaptive | 0 | 0 | no | none -- reference |
| mvdr | 64 | ~128 | yes (power-weighted) | best notch when training is clean |
| nscm | 64 | ~128 | much less (power-normalised) | robust to bright cells / spiky clutter |
| pc | k (rank) | few | very (strongest = removed) | low sample need |
| efa | 12 | ~24 | moderate | cheap, small sample need |
| jdl | 9 | ~18 | moderate | cheapest, smallest sample need |

---

## 6. Contaminated training data and self-nulling (why the AI is needed)

Training bins are supposed to be target-free. On a highway they are not: other cars sit in the 128
neighbouring range bins. What happens:

1. **Other cars become "clutter".** A car in the training window adds its own term
   `|a_c|^2 s_c s_c^H` to `R_hat`. The filter then puts a null at that car's (angle, speed). Any car
   in the test cell with a similar angle and speed is cancelled too. On a highway, cars in the same
   lane move at similar speeds, so this is common.
2. **Mismatch makes even the test car's own leakage harmful.** If the car's exact angle and speed
   matched the steering vector exactly, a copy of it in `R_hat` would (by the matrix inversion
   lemma) not change the MVDR weight direction. In practice the car sits between speed hypotheses,
   off the look angle within the beam, and spans neighbouring range bins; with an estimated `R_hat`
   these mismatches make the filter partly null the car itself. This is **self-nulling**.
3. **Brighter is worse for power-weighted estimators.** In `R_hat` a car's term scales with its
   power. Our fake cars get 40 dB stronger per tenfold decrease in distance (radar equation), so a car
   at 10 m is ~28 dB (~600x) brighter than one at 50 m and dominates the estimate. MVDR and PC feel
   this fully; NSCM caps every snapshot's vote; reduced-dimension EFA/JDL sit in between.

The cure is **censoring**: detect training snapshots that probably contain a car and leave them out
of `R_hat`. The benchmark measures the two extremes -- **clean** (fake cars removed from the
training data: perfect censoring) and **contaminated** (fake cars left in: no censoring) -- and the
AI step measures how far a censor gets from one towards the other.

---

## 7. The hybrid test bench: real data + fake road + fake cars

### 7.1 Why not just use the real recordings?

The survey (section 8) found the real road echo is **6-15 dB below the noise** of a single cell on
the dashboard mount, and unmeasurable beyond 70 m. With so little clutter all methods look alike,
and there is no answer key (we do not know where the real cars are). A test must have both strong
enough clutter to separate the methods and known targets to score them.

### 7.2 What is added

In `src/radar_stap/inject.py`, for each chunk of frames:

```text
data(frame) = real(frame)  +  g * clutter(frame)  +  a * cars(frame)
```

* `real`: the recording itself -- real receiver noise, real channel imperfections, real road, real
  cars, windshield leakage;
* `clutter`: a simulated road for our exact waveform, mount (1.13 m, tilted up 1.5 deg), motion
  (forward at 30 m/s, small crab angle, speed wobble, dash vibration) and antennas (with the real
  channel errors applied on top);
* `cars`: 12 simulated cars (section 8.4) with their exact range, angle and speed recorded every
  frame (`truth_frames`).

The three components are stored **separately**. Because radar processing is linear, scaling a
component after the fact is exact. That is how one simulation serves every condition:

* clutter strength: `g = sqrt(10^(CNR_dB/10) / CNR_measured)` sets the measured clutter-to-noise
  ratio over the test range (10-100 m); `g = 0` gives "real only";
* car strength: cars are simulated once at -21 dB and rescaled to -18 and -15 dB (`amp` in
  `car_stap_lab.py`);
* clean vs contaminated: the filters learn from `real + g clutter` (clean) or from the full data
  (contaminated); both are scored on the full data.

### 7.3 How the fake road is made

`inject.build_clutter_field` places thousands of point scatterers over the road (uniform in range
and azimuth, random complex amplitudes), plus continuous barriers and evenly spaced poles (and, on
the hard highway, gantries and a brighter stretch). Each frame, the radar moves forward;
`inject.geometry_reweight` recomputes every scatterer's antenna-pattern and range weighting at the
new position (so the road does not fade as we drive), `inject.fast_synthesize` computes each
scatterer's echo through the chirp/sampling model (on the GPU with CuPy), and wind motion (ICM),
vibration phase and channel errors are applied. Each chunk uses a new random road (seeded per
chunk, so it is reproducible).

---

## 8. The survey and the highway world (how "realistic but stronger" is built)

### 8.1 Calibration

The 4 receive channels differ slightly in gain and phase. The survey takes the strongest single-object
returns and finds the per-channel correction that makes them look most like ideal steering vectors
(fit on even frames, scored on odd frames). The **in-car** estimate (focus 0.975) beat the
living-room corner-reflector values (0.968) and no correction (0.964) on all 12 recordings, so it is
the calibration in the capture config.

### 8.2 What the survey measured (`scripts/survey.py`, `src/radar_stap/survey.py`)

On every non-corrupt frame, counting **everything that reflects as one** (road, barriers, signs,
real cars, leakage):

* echo vs noise by range, per channel: about -6 to -8 dB at 0-50 m, -12 at 50-60, -15 at 60-70,
  nothing measurable beyond;
* patchiness: % of (range, speed, beam) cells more than 6 / 10 dB above the noise (noise alone
  gives 1.8% / 0.005%), by range;
* strong stationary objects and real cars: ~2 strong returns per frame, median ~19 dB above noise;
  frame-to-frame flicker of real cars ~2.5 dB.

### 8.3 The highway world (`scripts/build_highway_world.py` -> `configs/highway_world.yaml`)

A loop: build a fake highway on pure noise -> run the **same survey** -> compare with the real
numbers -> adjust -> repeat. It fits the range profile (knots every 10 m), the patch strength and
barrier strength (median barrier 7 m left, guard rail 9 m right), with poles every 50 m and the
real speed of 30 m/s. Profile error ~1 dB on the fit, 1.7 dB on new random roads
(`--check-only`). The file also stores the measured "realistic" level and the stress levels.

Two road types:

* `highway`: the fitted world;
* `highway_hard`: the fitted world **plus** gantries/bridges every 150 m (30 dB), a +10 dB brighter
  road from 60 m (clutter edge), wind motion 0.3 m/s, vibration 0.1 mm, residual channel errors
  (6 deg / 0.4 dB) that drift (2 deg/s, 0.1 dB/s) -- sized from the living-room vs in-car
  calibration difference. These are **assumptions**, not measurements (`highway_world.HARD`).

Four strengths: **real only** (no fake road), **20, 35, 50 dB** clutter-to-noise.

### 8.4 The fake traffic (`src/radar_stap/traffic.py`)

Per chunk, 12 cars spread over the test range (10-100 m): 2 ahead in our lane, 4 in adjacent lanes,
2 slower, 2 oncoming, 2 stopped. Each moves at its own speed every frame (so range and Doppler change),
follows the radar equation (strength set at 50 m, **40 dB per decade** of range), and flickers like
the real cars: log-normal in dB, 3 dB spread, correlated from frame to frame (AR(1), 0.65), which
matches the measured 2.5 dB frame-to-frame change. Three strengths: -21, -18 (about a median real
car), -15 dB at 50 m. The cars are only **scored** while within +-12 deg of the look direction
(inside the beam) and in range. Honest note: with 12 cars this is busier and brighter near the radar
than the real drives (~8 dB more echo at 10-30 m in the survey check).

---

## 9. How the benchmark runs (`scripts/car_stap_lab.py`)

```text
for each recording (12):
  for each chunk of 100 frames (30 per recording):
    new random traffic (same on both roads), new random road per road type
    inject: real + clutter + cars, kept separately           (cached on disk, section 16)
    for each road (2) x clutter strength (4):
      clean policy:        learn once from real + clutter            -> score at 3 car strengths
      contaminated policy: learn from real + clutter + cars, per car strength -> score
      for each method (6): filter every test cell of every frame, run CFAR, count
    add the counts to running totals (progress.json)
  write results.json + plots
```

* **conditions**: 2 roads x 4 strengths x 3 car strengths x 2 policies = **48**, x 6 methods;
* **every non-corrupt frame** is tested (35,866 of 36,000; 134 had a lost chirp);
* **exact merging**: each chunk adds raw counts and power sums (`stap_lab.EvalAccumulator`), so the
  result over 30 chunks or 12 recordings is identical to one giant run -- no averaging of averages;
* **resumable**: progress is saved after every chunk; settings are fingerprinted, so a changed
  setting restarts the file instead of mixing data;
* `scripts/summarize_results.py` merges the 12 recordings' totals into `summary.md` and
  `all_conditions.csv` (one row per condition x method: 48 x 6 = 288 rows).

---

## 10. The metrics, exactly as computed (`stap_lab.py`, `_method_metrics`)

### 10.1 SINR loss curve and MDV

For each speed hypothesis `j`, the average output power of the filter on clutter + noise only is
`P_int[j]`. With distortionless weights the noise-only optimum would be `sigma^2 / D`, so

```text
SINR loss[j] = sigma^2 / (D * P_int[j])
```

**MDV** (minimum detectable velocity) = half-width of the notch where the loss is worse than
-5 dB (also stored at -3 dB), on the circular speed axis. Lower = can see cars closer to the
clutter speed. Grid step is 0.9 m/s, so differences below ~1 m/s are one grid step.

### 10.2 CFAR detection

**CA-CFAR** (cell-averaging constant false-alarm rate): for each output cell, compare its power with
the average of 16 cells on each side in range (2 guard cells skipped):

```text
T = |y_cell|^2 / mean(|y_ref|^2)        detect if T > alpha(n, Pfa),
alpha = n (Pfa^(-1/n) - 1)              (exact for exponential noise, n reference cells)
```

### 10.3 Which cells count as what

* **target cells**: the (range bin, speed bin) where each fake car really is in that frame, if it is
  scored (in beam, in range);
* **excluded**: +-2 range bins around each car (its echo spreads) and **real objects** -- cells that a
  strict CFAR (1e-4) finds on the real-data-only output, grown by +-1 bin / +-2 speed steps. A real
  car ahead is a true detection, so it must not be counted as a false alarm;
* **target-free cells**: everything else. These measure false alarms.

### 10.4 Fair Pd (the main number)

The nominal CFAR threshold gives different *actual* false-alarm rates for different methods
(adaptive filtering changes the output statistics). Comparing Pd at different false-alarm rates is
unfair, so:

```text
thr_m   = 99.9th percentile of T over this method's own target-free cells   (empirical Pfa = 1e-3)
fair Pd = fraction of target cells with T > thr_m
```

**Every method is held to exactly the same false-alarm rate (1 in 1000 target-free cells)**, then we
ask what fraction of fake-car cells it detects. A car cell is one car in one frame, so fair Pd
is "fraction of car-frames detected".

### 10.5 Ghost rate

A strong car also leaks into *other speeds* of its own range (full-dimension adaptive filters have
higher speed sidelobes). **Ghost rate** = fraction of cells in a car's range rows (+-2 bins) but
outside its speed band that the nominal CFAR flags. These are false detections "at the right
distance, wrong speed". They are kept out of the fair-Pd false-alarm set and reported separately.

### 10.6 Other columns

`real_objects` (detections on real objects), `pd_nominal` / `pfa_nominal` (at the nominal CFAR
threshold), `ms_per_bin` (weight computation time per range bin), the spread of fair Pd between
recordings (min, max, std) -- small spread = the result does not depend on which drive.

---

## 11. Reading `summary.md` (step 5 results, 12 recordings, 35,866 frames)

### 11.1 Sanity checks the numbers pass

* `nonadaptive` clean = contaminated (0.61 / 0.61): it learns nothing, so it must not change;
* Pd falls as clutter strength rises (real 0.88 -> 50 dB 0.41 for nonadaptive) and rises with car
  strength; the hard highway is worse than the normal one for every method;
* spread between recordings is 0.01-0.04: no single drive dominates.

### 11.2 Table 1: overall

| method | fair Pd | MDV (m/s) | ghost rate |
|---|---|---|---|
| nonadaptive | 0.61 | 17.4 | 0.013 |
| efa | 0.68 | 10.4 | 0.017 |
| jdl | 0.69 | 10.3 | 0.033 |
| pc | 0.67 | 9.3 | 0.075 |
| mvdr | 0.75 | 8.0 | 0.071 |
| nscm | 0.75 | 12.1 | 0.069 |

All adaptive methods beat the reference; MVDR and NSCM lead on Pd, MVDR on MDV. Averages over very
different conditions, so read the breakdowns.

### 11.3 Table 4: by clutter strength -- where STAP earns its keep

| method | real only | 20 dB | 35 dB | 50 dB |
|---|---|---|---|---|
| nonadaptive | 0.88 | 0.63 | 0.53 | 0.41 |
| mvdr | 0.89 | 0.76 | 0.71 | 0.66 |
| nscm | 0.93 | 0.78 | 0.69 | 0.62 |

With the real road only, there is almost nothing to cancel: everyone is at ~0.9 (matches the survey:
real clutter is below the noise). As the road gets stronger, the fixed filter collapses (0.41) and the
adaptive ones hold up (MVDR 0.66): this is the STAP benefit, and it grows with clutter.

### 11.4 Table 2/6: clean vs contaminated -- the cost of cars in the learning data

Gap (clean - contaminated), averaged over roads and car strengths:

| method | real only | 20 dB | 35 dB | 50 dB |
|---|---|---|---|---|
| pc | 0.18 | 0.22 | 0.25 | 0.27 |
| mvdr | 0.07 | 0.08 | 0.10 | 0.11 |
| nscm | 0.00 | 0.02 | 0.06 | 0.10 |
| efa | 0.07 | 0.09 | 0.10 | 0.10 |
| jdl | 0.07 | 0.07 | 0.08 | 0.08 |

* **PC is wrecked by contamination** (0.78 -> 0.55), and its contaminated Pd does not improve with
  stronger cars (0.55 / 0.55 / 0.56): a brighter car becomes a dominant eigenvector and is removed
  -- self-nulling exactly as in 5.4/6;
* **NSCM barely cares at low clutter** (gap 0.00 at real only): power normalisation caps the bright
  near cars' influence (section 6, point 3);
* the gap grows with clutter for every method: with more clutter to cancel, every degree of freedom
  wasted on a car costs more.

### 11.5 Table 3/7: by road type

Hard highway costs every method 0.08-0.17 Pd and several m/s of MDV (MVDR 5.6 -> 10.5 m/s): the
clutter edge, gantries, wind motion and drifting channel errors break the assumption that
neighbouring bins hold the same clutter, so the learned notch fits less well.

### 11.6 Table 8: ghosts

Adaptive filters make ~5x more ghosts than nonadaptive, and *clean* training makes slightly more
than contaminated. Both say the same thing: a filter that keeps the car well (rather than nulling
it) also keeps its speed sidelobes. Ghosts are a property of good, full-dimension adaptation; the
small-dimension EFA has the fewest.

### 11.7 Table 9: who wins

NSCM is best in 54% of (recording x condition) cases, MVDR 40%, PC 6%. NSCM wins where bright cars
are the main problem (real only, 20 dB); MVDR wins where strong clutter is (35-50 dB, hard highway).

### 11.8 Why NSCM did better than in the earlier (schema 7) run

The old run used 12 parked cars straight ahead, all at the same strength. There MVDR beat NSCM
everywhere (e.g. contaminated 0.93 vs 0.90 on the smooth road). The new traffic moves, flickers and
follows the 40 dB/decade law, so the learning data now contains a few extremely bright snapshots:
the case NSCM is designed for. The direction of this result is solid; its size is probably
inflated, because our traffic is brighter near the radar than the real drives.

---

## 12. The AI censor (step 6): what it is, what it should improve, what it cannot

### 12.1 The candidates (`src/radar_stap/censor.py`)

**GIP (generalised inner product), the classical rule.** For each snapshot, against the local
covariance of ~64 neighbouring bins:

```text
GIP(x) = x^H R_local^-1 x / D          (about 1 for an ordinary snapshot)
```

A snapshot that fits the clutter model scores ~1; one with an extra target scores high. For
target-free Gaussian data `D * GIP` follows a Gamma(D, 1) distribution, which gives the textbook
threshold (`gip`, false-alarm rate 1e-3). `gip_tuned` uses a threshold set on training data by the
same rule as the AI's (same share of car-free snapshots removed), so the comparison is fair.
Weakness: the local `R` is itself contaminated by the cars, and a car that is not much brighter than
the clutter barely raises the GIP.

**AI.** A gradient-boosted decision-tree classifier (`HistGradientBoostingClassifier`,
`scripts/censor_train.py`) predicting "does this training snapshot contain a car?" from 67 features
computed from the received data only (`censor.snapshot_features`):

* `[0:64]` the snapshot's power at each of the 64 tested speeds (look direction), in dB above the
  average of the nearby range bins -- a car is a local peak at its own speed; the road is about the
  same in neighbouring bins and cancels;
* `[64]` total power above the local average;
* `[65]` GIP relative to the frame's median GIP;
* `[66]` the largest of the 64 per-speed excesses.

Labels come free from the answer key (which snapshots hold a fake car). Training: examples from every
5th chunk of every recording; validation on one held-back recording. Threshold: the score above
which it removes a chosen share of **car-free** validation snapshots. Never more than **25%** of a
frame's training snapshots are removed (`censor.apply_cap`), so training never runs out.

**Oracle.** Removes exactly the snapshots the answer key says hold a car: the best any censor could
do. If even the oracle does not reach the clean ceiling, censoring is not the limit.

**Fair testing.** Recordings are split in two halves; a model trained on one half is only tested on
the other (`car_stap_lab.py` refuses otherwise). `scripts/run_ai_experiment.py` runs: collect
examples -> train two models -> evaluate (main: GIP tuned + AI; then oracle; then textbook GIP) ->
`scripts/compare_censoring.py` builds `comparison.md` after every recording.

### 12.2 The headline number

```text
gap closed = (Pd with censor - Pd contaminated) / (Pd clean - Pd contaminated)
```

0% = no better than not censoring, 100% = as good as perfect selection, below 0 = harmful.

### 12.3 What the AI is expected to improve

* **Fair Pd of the adaptive methods in the contaminated case**, towards their clean ceiling. Room
  to improve = the gap in 11.4: biggest for **PC** (0.18-0.27), then MVDR/EFA (~0.1), least for NSCM
  at low clutter;
* **MDV** of MVDR/PC (cars no longer carve extra nulls near the clutter speed);
* practically: let **MVDR** (best notch) also be robust to traffic, removing NSCM's advantage.

### 12.4 What it cannot improve

* **nonadaptive**: it does not learn, so there is nothing to censor;
* the **clean ceiling** itself: losses caused by the clutter (strong road, hard highway) remain;
* **ghosts**: a better-adapted filter keeps cars and their sidelobes, so ghosts move *up* towards
  the clean level;
* **real cars**: it was trained on *our simulated* cars. It is tested on other recordings, but the
  cars there come from the same simulator. Whether it spots real cars as well is not measured by
  this benchmark.

### 12.5 Costs

Removing car-free snapshots wastes training data. With 768 samples for 64 unknowns, losing 8% moves
the Reed-Mallett-Brennan loss from 0.37 to 0.40 dB -- negligible. Removing 25% would still be fine.

---

## 13. Reading `comparison.md` (first result: 1 recording, bin6)

### 13.1 Main table

| method | ceiling | floor | GIP tuned | AI | GIP gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| pc | 0.80 | 0.57 | 0.61 | 0.78 | 19% | 92% |
| mvdr | 0.81 | 0.72 | 0.74 | 0.80 | 23% | 93% |
| nscm | 0.78 | 0.74 | 0.75 | 0.77 | 32% | 83% |

The AI recovers ~85-95% of the loss; the classical GIP ~20-30%. Same pattern at every car strength
and on both roads (hard highway slightly lower, 81-90%). With the AI, MVDR (0.80) beats
uncensored NSCM (0.74): prediction 12.3 holds.

### 13.2 Why: table 6 (what was removed)

| selection | snapshots removed | car snapshots removed | car-free removed |
|---|---|---|---|
| GIP tuned | 7.6% | 17.7% | 4.8% |
| AI | 22.0% | 73.4% | 8.0% |

The AI finds four times as many car snapshots for a small extra cost in car-free ones. GIP misses
most cars because the cars are spread over speeds and many are not much brighter than the local
clutter, and because its local covariance is itself contaminated. The AI looks at the per-speed
profile relative to neighbours, which is exactly how a car differs from the road. At 22% on average
it is close to the 25% cap, so in busy frames it is limited by the cap.

### 13.3 MDV and ghosts

MVDR MDV 9.5 -> 7.5 m/s with the AI (ceiling 6.7); PC 12.1 -> 9.5. NSCM's MDV gets slightly worse
(13.7 -> 14.7, about one grid step). Ghost rates rise towards the ceiling's (MVDR 0.065 -> 0.078;
ceiling 0.082): expected (12.4).

### 13.4 How much to trust it yet

One recording. The report alternates halves, so the next recording comes from the other half;
read it seriously from ~4 recordings, finally at 12. The oracle stage (not run yet) will show the
upper bound for "car snapshots removed".

---

## 14. The live test (step 7): `car_stap_lab.py --live`

Real recordings only, nothing added (`replay_file`):

```text
ego speed (offline, section 15)
 -> STAP in 5 look directions (-30, -15, 0, +15, +30 deg), chosen method (+ optional censor)
 -> CA-CFAR at 1e-5 per cell, keep local maxima
 -> merge the same object seen in neighbouring beams (within 1.5 m, 4 m/s, 30 deg)
 -> tracker: link detections frame to frame (gaps up to 5 frames), confirm after 3 hits,
    use the measured range rate to undo the Doppler wrap
 -> world radial speed = measured + ego speed x cos(angle): "stationary-compatible" (< 3 m/s) or
    "moving candidate"
 -> detections.csv, candidate_tracks.csv, ego_speed.json, summary.json
```

There is **no answer key** for real cars, so this step cannot report Pd or misses -- only candidate
tracks to inspect (and compare with what a driver would expect: cars ahead, oncoming traffic).
That is why fake cars live in steps 5-6 and not here. The 1e-5 is per cell, not a calibrated scene
false-alarm rate.

---

## 15. Ego speed (`frame_select.py`, `ego_speed.py`)

**v1 (ridge)**: for each candidate speed, average the angle-speed map along that speed's predicted
clutter ridge (`-v cos(theta)`, wrapped); pick the best. With the road only 1-3 dB above the noise
it is fooled by pacing cars and leakage near 0 m/s, and cannot separate 30 m/s from its wrapped
twin.

**v2 (ridge + range migration + continuity)**, opt-in (`select_frames.py --speed-v2`):

* **range migration**: stationary objects get closer by `v cos(theta) x lag x 20 ms` over 25 frames;
  range does not wrap and pacing cars do not migrate, so this resolves the wrap and the leakage;
* **continuity**: speed changes by at most 0.25 m/s per frame (12.5 m/s^2); a Viterbi search finds
  the best path over the whole drive;
* reports **unknown** when the evidence is weak (sharp winner and at least 0.5 dB raw ridge energy).

Tested on simulated data (up to 40 m/s); not yet on the real drives. The benchmark does not need it
(its fake road is at a fixed 30 m/s); the live test uses it to label tracks.

---

## 16. Engineering: GPU, caching, resuming, versions, tests

* **GPU batching** (`batched.run_adaptive_frames`): every test cell of every frame in a chunk is solved
  at once. Each snapshot's `x x^H` is computed once per frame; the sum over a cell's 128 training bins
  comes from running (prefix) sums over range, so neighbouring cells share work; only the small
  solves run per cell, in single precision on the GPU. Measured: ~4 min per 100-frame chunk, ~24 h
  for all 12 recordings.
* **Snapshot cache** (`--snapshot-cache`): per chunk, `chunkNNN_real.npy` (the real snapshots) and
  `chunkNNN_<road>.npz` (fake road, fake cars, settings, car positions per frame). Step 6 reuses it
  instead of simulating again. A `signature.json` refuses a cache made with different settings.
* **Resuming**: progress after every chunk; changing settings restarts the affected file.
* **Versions**: results carry a schema number (now 10); old results are moved aside, never mixed.
  `tests/code_manifest.json` fingerprints every code file; `tests/test_versions.py` fails on a
  half-synced copy and names the stale files.
* **Tests** (`tests/`, 212 with a GPU): physics checks (targets land in the right range/speed cell,
  clutter Doppler matches the geometry), estimator checks (Viterbi = brute force, noise gives
  "unknown"), traffic statistics (flicker 2.5 dB), exact chunk merging, resume without double
  counting, and a small end-to-end run of steps 5-6 on synthetic recordings.

---

## 17. Limits and open questions

* Real clutter is weak on the dashboard; the strong clutter is simulated (fitted to real statistics,
  not to every detail of the scene).
* Hard-highway settings are informed assumptions; traffic is denser and brighter near the radar than
  real, which likely flatters NSCM and enlarges the contamination gap the AI closes.
* The AI is trained and tested on simulated cars; its performance on real cars is unmeasured. A
  real-car check would need labelled frames (e.g. synchronised video).
* 4 antennas x 16 chirps: coarse angle (~30 deg) and speed (3.6 m/s) resolution limit everything;
  conclusions are about this radar.
* The v2 ego-speed estimator is unvalidated on the real drives; the live test has no ground truth.

See also: [0. What this repo does](00_what_this_repo_does.md), [2. The pipeline](02_pipeline.md),
[3. Reading the results](03_results.md), [4. Code map](04_code_map.md).
