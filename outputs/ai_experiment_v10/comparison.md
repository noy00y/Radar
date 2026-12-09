# Training-data selection: does it help?

* fair Pd = cars found at the same false-alarm rate for every method (0.001)
* gap closed = how much of the drop from 'cars in the learning data' is recovered
  (0% = no help, 100% = as good as perfect selection, below 0% = it made things worse)
* each table uses exactly the same recordings and conditions in every column

## Main comparison

* Recordings (8): bin0_Raw_0.bin, bin1_Raw_0.bin, bin2_Raw_0.bin, bin3_Raw_0.bin, bin6_Raw_0.bin, bin7_Raw_0.bin, bin8_Raw_0.bin, bin9_Raw_0.bin
* Conditions: 24

### 1. Fair Pd, all conditions

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.61 | 0.61 | - | - | - | - |
| efa | 0.72 | 0.63 | - | - | - | - |
| jdl | 0.73 | 0.65 | - | - | - | - |
| pc | 0.79 | 0.56 | 0.60 | 0.78 | 19% | 94% |
| mvdr | 0.80 | 0.71 | 0.73 | 0.80 | 23% | 96% |
| nscm | 0.77 | 0.73 | 0.74 | 0.77 | 31% | 81% |

### 2. Fair Pd, fake-car strength -21 dB

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.57 | 0.57 | - | - | - | - |
| efa | 0.69 | 0.60 | - | - | - | - |
| jdl | 0.69 | 0.62 | - | - | - | - |
| pc | 0.77 | 0.55 | 0.59 | 0.76 | 17% | 95% |
| mvdr | 0.78 | 0.69 | 0.70 | 0.77 | 20% | 94% |
| nscm | 0.74 | 0.69 | 0.70 | 0.73 | 28% | 76% |

### 2. Fair Pd, fake-car strength -18 dB

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.62 | 0.62 | - | - | - | - |
| efa | 0.73 | 0.64 | - | - | - | - |
| jdl | 0.73 | 0.66 | - | - | - | - |
| pc | 0.79 | 0.56 | 0.60 | 0.78 | 19% | 94% |
| mvdr | 0.80 | 0.71 | 0.73 | 0.80 | 23% | 96% |
| nscm | 0.78 | 0.74 | 0.75 | 0.77 | 31% | 82% |

### 2. Fair Pd, fake-car strength -15 dB

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.65 | 0.65 | - | - | - | - |
| efa | 0.75 | 0.66 | - | - | - | - |
| jdl | 0.76 | 0.68 | - | - | - | - |
| pc | 0.81 | 0.56 | 0.61 | 0.79 | 20% | 94% |
| mvdr | 0.82 | 0.73 | 0.75 | 0.82 | 25% | 98% |
| nscm | 0.81 | 0.77 | 0.78 | 0.80 | 35% | 87% |

### 3. Fair Pd, road highway

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.70 | 0.70 | - | - | - | - |
| efa | 0.79 | 0.72 | - | - | - | - |
| jdl | 0.80 | 0.74 | - | - | - | - |
| pc | 0.82 | 0.61 | 0.66 | 0.82 | 24% | 98% |
| mvdr | 0.83 | 0.77 | 0.79 | 0.83 | 36% | 102% |
| nscm | 0.83 | 0.82 | 0.83 | 0.83 | 66% | 83% |

### 3. Fair Pd, road highway_hard

| method | perfect (ceiling) | none (floor) | GIP tuned | AI | GIP tuned gap closed | AI gap closed |
|---|---|---|---|---|---|---|
| nonadaptive | 0.53 | 0.53 | - | - | - | - |
| efa | 0.66 | 0.54 | - | - | - | - |
| jdl | 0.66 | 0.57 | - | - | - | - |
| pc | 0.76 | 0.50 | 0.54 | 0.73 | 15% | 91% |
| mvdr | 0.77 | 0.65 | 0.67 | 0.76 | 15% | 93% |
| nscm | 0.72 | 0.64 | 0.66 | 0.70 | 23% | 81% |

### 4. MDV (m/s, lower is better)

| method | perfect (ceiling) | none (floor) | GIP tuned | AI |
|---|---|---|---|---|
| nonadaptive | 17.4 | 17.4 | - | - |
| efa | 9.5 | 11.9 | - | - |
| jdl | 9.7 | 11.5 | - | - |
| pc | 8.3 | 10.7 | 10.6 | 9.2 |
| mvdr | 7.4 | 8.7 | 8.7 | 7.9 |
| nscm | 11.9 | 12.2 | 14.4 | 15.0 |

### 5. Ghost rate (lower is better)

| method | perfect (ceiling) | none (floor) | GIP tuned | AI |
|---|---|---|---|---|
| nonadaptive | 0.0127 | 0.0127 | - | - |
| efa | 0.0175 | 0.0165 | - | - |
| jdl | 0.0353 | 0.0303 | - | - |
| pc | 0.0780 | 0.0705 | 0.0701 | 0.0776 |
| mvdr | 0.0784 | 0.0625 | 0.0631 | 0.0757 |
| nscm | 0.0745 | 0.0626 | 0.0632 | 0.0727 |

### 6. What the selection removed (test frames, average)

| selection | learning snapshots removed | car snapshots removed | car-free snapshots removed |
|---|---|---|---|
| GIP tuned | 7.6% | 17.7% | 4.9% |
| AI | 22.1% | 73.2% | 8.4% |

### 7. Consistency: on how many recordings is it better (fair Pd, all conditions)?

| method | GIP tuned > none (floor) | AI > none (floor) | AI > GIP tuned |
|---|---|---|---|
| pc | 8 / 8 | 8 / 8 | 8 / 8 |
| mvdr | 8 / 8 | 8 / 8 | 8 / 8 |
| nscm | 8 / 8 | 8 / 8 | 8 / 8 |
