# STAP results summary

* Recordings combined: 12 (bin0_Raw_0, bin10_Raw_0, bin11_Raw_0, bin1_Raw_0, bin2_Raw_0, bin3_Raw_0, bin4_Raw_0, bin5_Raw_0, bin6_Raw_0, bin7_Raw_0, bin8_Raw_0, bin9_Raw_0)
* Frames tested: 35866 (corrupt frames left out: 134)
* Test conditions: 48; methods: nonadaptive, efa, jdl, pc, mvdr, nscm
* fair Pd = fraction of fake cars found when every method is held to the SAME false-alarm rate (1e-3)
* MDV = slowest speed difference from the road a method can still see (5 dB rule; lower is better)
* ghost rate = false detections at a fake car's distance but the wrong speed (lower is better)

### 1. Overall (average over all conditions, all recordings combined)

| method | fair Pd | MDV (m/s) | ghost rate | Pd spread between recordings (std) | ms per bin |
|---|---|---|---|---|---|
| nonadaptive | 0.61 | 17.4 | 0.0129 | 0.014 | 0.00 |
| efa | 0.68 | 10.4 | 0.0171 | 0.013 | 0.12 |
| jdl | 0.69 | 10.3 | 0.0331 | 0.015 | 0.02 |
| pc | 0.67 | 9.3 | 0.0749 | 0.018 | 0.07 |
| mvdr | 0.75 | 8.0 | 0.0707 | 0.014 | 0.06 |
| nscm | 0.75 | 12.1 | 0.0689 | 0.010 | 0.06 |

### 2. Fair Pd by training data

| method | clean | contaminated |
|---|---|---|
| nonadaptive | 0.61 | 0.61 |
| efa | 0.72 | 0.63 |
| jdl | 0.73 | 0.65 |
| pc | 0.78 | 0.55 |
| mvdr | 0.80 | 0.71 |
| nscm | 0.78 | 0.73 |

### 3. Fair Pd by road type

| method | highway | highway_hard |
|---|---|---|
| nonadaptive | 0.70 | 0.53 |
| efa | 0.75 | 0.60 |
| jdl | 0.76 | 0.61 |
| pc | 0.71 | 0.63 |
| mvdr | 0.80 | 0.71 |
| nscm | 0.83 | 0.68 |

### 4. Fair Pd by clutter strength (dB)

| method | real only | 20.0 | 35.0 | 50.0 |
|---|---|---|---|---|
| nonadaptive | 0.88 | 0.63 | 0.53 | 0.41 |
| efa | 0.86 | 0.68 | 0.63 | 0.54 |
| jdl | 0.88 | 0.68 | 0.64 | 0.56 |
| pc | 0.82 | 0.67 | 0.63 | 0.56 |
| mvdr | 0.89 | 0.76 | 0.71 | 0.66 |
| nscm | 0.93 | 0.78 | 0.69 | 0.62 |

### 5. Fair Pd by fake-car strength (dB)

| method | -21.0 | -18.0 | -15.0 |
|---|---|---|---|
| nonadaptive | 0.57 | 0.62 | 0.65 |
| efa | 0.64 | 0.68 | 0.71 |
| jdl | 0.65 | 0.69 | 0.72 |
| pc | 0.66 | 0.67 | 0.68 |
| mvdr | 0.73 | 0.76 | 0.77 |
| nscm | 0.71 | 0.76 | 0.79 |

### 6. Training data x car strength (fair Pd)

| method | clean -21 | clean -18 | clean -15 | contaminated -21 | contaminated -18 | contaminated -15 |
|---|---|---|---|---|---|---|
| nonadaptive | 0.57 | 0.62 | 0.65 | 0.57 | 0.62 | 0.65 |
| efa | 0.69 | 0.73 | 0.75 | 0.60 | 0.64 | 0.66 |
| jdl | 0.69 | 0.73 | 0.76 | 0.62 | 0.66 | 0.68 |
| pc | 0.76 | 0.79 | 0.80 | 0.55 | 0.55 | 0.56 |
| mvdr | 0.77 | 0.80 | 0.82 | 0.69 | 0.71 | 0.73 |
| nscm | 0.74 | 0.78 | 0.81 | 0.69 | 0.74 | 0.77 |

### 7. MDV (m/s) by road type

| method | highway | highway_hard |
|---|---|---|
| nonadaptive | 17.2 | 17.7 |
| efa | 8.2 | 12.6 |
| jdl | 7.4 | 13.3 |
| pc | 6.8 | 11.8 |
| mvdr | 5.6 | 10.5 |
| nscm | 9.4 | 14.8 |

### 8. Ghost rate by training data

| method | clean | contaminated |
|---|---|---|
| nonadaptive | 0.0129 | 0.0129 |
| efa | 0.0176 | 0.0167 |
| jdl | 0.0356 | 0.0306 |
| pc | 0.0787 | 0.0711 |
| mvdr | 0.0785 | 0.0629 |
| nscm | 0.0747 | 0.0630 |

### 9. How often each method is best (fair Pd), per recording and condition

| method | wins | share |
|---|---|---|
| nonadaptive | 0 | 0% |
| efa | 0 | 0% |
| jdl | 0 | 0% |
| pc | 32 | 6% |
| mvdr | 231 | 40% |
| nscm | 313 | 54% |
