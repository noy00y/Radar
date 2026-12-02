# 4. Code map (only what the pipeline uses)

## 4.1 The data flow

```text
scripts/select_frames.py
  frame_select.scan_file        per frame: lost chirps? car speed estimate
  -> frame_manifest.json

scripts/car_stap_lab.py
  pick_start                    a run of clean frames from the manifest
  adc_loader.load_capture_file  .bin -> frames x chirps x RX x samples (real data, never modified)
  inject.inject                 + simulated road clutter (forward-moving car) + 12 fake cars
  stap_lab.to_snapshots         range FFT, channel calibration -> one 64-number snapshot per range bin
  stap.build_method             the methods (nonadaptive, mvdr, nscm, efa, pc); stap_lab.JointDomainLocalized = jdl
  stap_lab.evaluate             learn the clutter from training bins, filter, score:
      batched.run_adaptive_batched_components   mvdr / nscm / efa / pc, many range bins at once, GPU (CuPy) or CPU
      per-bin loop                              nonadaptive, jdl (small, stays on CPU)
      circular_mdv, ca_cfar                     MDV and the real detector
  -> results.json + plots
```

## 4.2 Files (`src/radar_stap/` unless noted)

| File | Contains | Touch it when |
|---|---|---|
| `scripts/car_stap_lab.py` | the experiment: options, scenarios, training policy, saving, plots | changing what is tested |
| `scripts/select_frames.py`, `frame_select.py` | frame checks and the manifest | new recordings |
| `inject.py` | simulated clutter and fake cars added to real data (`Impairments` = road settings) | changing the road model |
| `stap.py` | the STAP methods, `build_method`, training-bin selection | changing a method |
| `stap_lab.py` | `evaluate` (all scoring), JDL, `ca_cfar`, `circular_mdv` | changing a metric |
| `batched.py`, `backend.py` | the same methods for many range bins at once, NumPy or CuPy | GPU work |
| `covariance.py` | covariance estimate, loading, forward-backward averaging | |
| `capture.py`, `config.py` | reading the YAML config | adding a config key |
| `adc_loader.py`, `range_processing.py`, `datacube.py` | decoding the `.bin`, range FFT, building snapshots | |

Other modules (`simulator.py`, `experiments.py`, `pipeline.py`, `cli.py` with `radar.py process` /
`simulate` / `calibrate`) belong to the earlier simulation and calibration work and are not used by
this pipeline.

## 4.3 Tests

`python -m pytest -q`. The ones guarding this pipeline: `tests/test_car_lab.py` (frame checks,
injection, NSCM, MDV wrap-around, CFAR false-alarm rate, batched = per-bin for all four GPU
methods) and `tests/test_batched.py` (GPU = CPU, runs only with CuPy).

## 4.4 Words used in the code

| Word | Meaning |
|---|---|
| frame / CPI | 16 consecutive chirps processed together |
| range bin | one distance cell (0.57 m wide) |
| snapshot | everything one range bin holds in one frame: 4 antennas x 16 chirps = 64 numbers (`D = 64`) |
| covariance `R` | 64 x 64 summary of "what clutter looks like", learned from training bins |
| steering vector `s` | what a car at a given direction and speed would look like in a snapshot |
| Doppler hypothesis | one speed the filter tests (`--doppler-hypotheses`) |
| loading | small number added to `R` so it can be inverted safely |
| forward-backward | trick that doubles the training data for this antenna layout |
| guard bins | bins right next to the test bin, left out of training so a car does not train against itself |
