# Training-data selection: does it help?

* fair Pd = cars found at the same false-alarm rate for every method (0.001)
* gap closed = how much of the drop from 'cars in the learning data' is recovered
  (0% = no help, 100% = as good as perfect selection, below 0% = it made things worse)
* each table uses exactly the same recordings and conditions in every column

## Main comparison

* Recordings (5): bin0_Raw_0.bin, bin1_Raw_0.bin, bin6_Raw_0.bin, bin7_Raw_0.bin, bin8_Raw_0.bin
* Conditions: 24

### 1. Fair Pd, all conditions

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.61 | 0.61 | - | - | - | - |
| efa | 0.72 | 0.63 | - | - | - | - |
| jdl | 0.72 | 0.65 | - | - | - | - |
| pc | 0.78 | 0.55 | 0.60 | 0.77 | 19% | 96% |
| mvdr | 0.80 | 0.71 | 0.73 | 0.79 | 23% | 98% |
| nscm | 0.77 | 0.73 | 0.74 | 0.76 | 31% | 82% |

### 2. Fair Pd, fake-car strength -21 dB

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.57 | 0.57 | - | - | - | - |
| efa | 0.68 | 0.59 | - | - | - | - |
| jdl | 0.68 | 0.62 | - | - | - | - |
| pc | 0.76 | 0.55 | 0.58 | 0.75 | 17% | 97% |
| mvdr | 0.77 | 0.68 | 0.70 | 0.77 | 20% | 96% |
| nscm | 0.73 | 0.69 | 0.70 | 0.72 | 28% | 77% |

### 2. Fair Pd, fake-car strength -18 dB

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.61 | 0.61 | - | - | - | - |
| efa | 0.73 | 0.63 | - | - | - | - |
| jdl | 0.73 | 0.65 | - | - | - | - |
| pc | 0.78 | 0.55 | 0.60 | 0.77 | 19% | 96% |
| mvdr | 0.80 | 0.71 | 0.73 | 0.80 | 23% | 98% |
| nscm | 0.78 | 0.73 | 0.75 | 0.77 | 31% | 82% |

### 2. Fair Pd, fake-car strength -15 dB

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.65 | 0.65 | - | - | - | - |
| efa | 0.75 | 0.66 | - | - | - | - |
| jdl | 0.76 | 0.68 | - | - | - | - |
| pc | 0.80 | 0.56 | 0.61 | 0.79 | 20% | 95% |
| mvdr | 0.82 | 0.73 | 0.75 | 0.82 | 25% | 100% |
| nscm | 0.80 | 0.76 | 0.78 | 0.80 | 35% | 87% |

### 3. Fair Pd, road highway

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.70 | 0.70 | - | - | - | - |
| efa | 0.79 | 0.72 | - | - | - | - |
| jdl | 0.79 | 0.73 | - | - | - | - |
| pc | 0.81 | 0.61 | 0.66 | 0.81 | 24% | 100% |
| mvdr | 0.83 | 0.76 | 0.79 | 0.83 | 36% | 104% |
| nscm | 0.83 | 0.82 | 0.83 | 0.83 | 66% | 82% |

### 3. Fair Pd, road highway_hard

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.52 | 0.52 | - | - | - | - |
| efa | 0.65 | 0.54 | - | - | - | - |
| jdl | 0.65 | 0.57 | - | - | - | - |
| pc | 0.75 | 0.50 | 0.53 | 0.73 | 14% | 93% |
| mvdr | 0.76 | 0.65 | 0.67 | 0.76 | 15% | 94% |
| nscm | 0.71 | 0.64 | 0.66 | 0.70 | 23% | 82% |

### 4. MDV (m/s, lower is better)

| method | perfect (ceiling) | none (floor) | GIP tuned | AI |
|---|---|---|---|---|
| nonadaptive | 17.6 | 17.6 | - | - |
| efa | 9.6 | 11.4 | - | - |
| jdl | 9.5 | 11.5 | - | - |
| pc | 8.5 | 10.3 | 10.4 | 9.5 |
| mvdr | 7.5 | 8.6 | 8.5 | 7.9 |
| nscm | 10.9 | 12.2 | 13.6 | 14.6 |

### 5. Ghost rate (lower is better)

| method | perfect (ceiling) | none (floor) | GIP tuned | AI |
|---|---|---|---|---|
| nonadaptive | 0.0127 | 0.0127 | - | - |
| efa | 0.0175 | 0.0165 | - | - |
| jdl | 0.0351 | 0.0303 | - | - |
| pc | 0.0775 | 0.0700 | 0.0695 | 0.0772 |
| mvdr | 0.0774 | 0.0619 | 0.0624 | 0.0750 |
| nscm | 0.0736 | 0.0620 | 0.0626 | 0.0721 |

### 6. What the selection removed (test frames, average)

| selection | learning snapshots removed | car snapshots removed | car-free snapshots removed |
|---|---|---|---|
| GIP tuned | 7.6% | 17.8% | 4.9% |
| AI | 22.2% | 73.1% | 8.6% |

### 7. Consistency: on how many recordings is it better (fair Pd, all conditions)?

| method | GIP tuned > none (floor) | AI > none (floor) | AI > GIP tuned |
|---|---|---|---|
| pc | 5 / 5 | 5 / 5 | 5 / 5 |
| mvdr | 5 / 5 | 5 / 5 | 5 / 5 |
| nscm | 5 / 5 | 5 / 5 | 5 / 5 |
