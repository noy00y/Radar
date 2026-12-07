# Survey of the real recordings

All levels are per receive channel, in dB relative to the measured noise of one (range, speed) cell.
'none' = nothing measurable above the noise.

## 0. ALL echoes together vs noise (every non-corrupt frame, no speed needed)

Everything that reflects (road, barriers, poles, signs, cars, windshield leakage) counted as one. 'Echo' = its power per receive channel over the noise. 'Cells' = (range, speed, beam) cells where a car could be; the % of them where echoes stand >= 6 / 10 dB over the noise (noise alone: 1.8% / 0.005%). May read up to ~1 dB low (see survey.py).

| recording | frames used / total | noise dB | echo median dB | echo p10 / p90 dB | cells >= 6 dB | cells >= 10 dB |
|---|---|---|---|---|---|---|
| bin0_Raw_0.bin | 2982 / 3000 | 44.4 | -10.6 | -15.2 / -4.0 | 3.02% | 0.35% |
| bin1_Raw_0.bin | 2988 / 3000 | 44.2 | -9.9 | -15.7 / 4.3 | 2.72% | 0.29% |
| bin2_Raw_0.bin | 2993 / 3000 | 44.2 | -9.7 | -19.6 / -1.2 | 2.66% | 0.31% |
| bin3_Raw_0.bin | 2982 / 3000 | 44.2 | -9.1 | -17.4 / -2.2 | 2.80% | 0.37% |
| bin4_Raw_0.bin | 3000 / 3000 | 44.2 | -8.0 | -13.0 / -3.9 | 2.76% | 0.36% |
| bin5_Raw_0.bin | 2993 / 3000 | 44.4 | -11.9 | -20.6 / -6.9 | 2.50% | 0.19% |
| bin6_Raw_0.bin | 2992 / 3000 | 44.5 | -10.3 | -18.2 / -5.4 | 2.58% | 0.24% |
| bin7_Raw_0.bin | 2976 / 3000 | 44.5 | -7.4 | -13.1 / 1.0 | 2.97% | 0.50% |
| bin8_Raw_0.bin | 2999 / 3000 | 44.5 | -6.5 | -11.1 / -2.4 | 2.83% | 0.43% |
| bin9_Raw_0.bin | 2979 / 3000 | 44.4 | -10.4 | -16.7 / -5.1 | 2.59% | 0.23% |
| bin10_Raw_0.bin | 2998 / 3000 | 44.5 | -4.6 | -11.7 / 3.3 | 3.09% | 0.59% |
| bin11_Raw_0.bin | 2984 / 3000 | 44.7 | -7.3 | -10.8 / -3.9 | 3.11% | 0.48% |

Echo by range (dB over noise):

| recording | 0-10 m | 10-20 m | 20-30 m | 30-40 m | 40-50 m | 50-60 m | 60-70 m | 70-80 m | 80-90 m | 90-100 m | 100-110 m | 110-120 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bin0_Raw_0.bin | -4.3 | -2.0 | -5.2 | -7.5 | -10.7 | -14.1 | -18.3 | none | none | none | none | none |
| bin1_Raw_0.bin | -7.8 | -6.3 | -7.7 | -5.8 | -7.0 | -10.3 | -14.6 | none | none | none | none | none |
| bin2_Raw_0.bin | -5.8 | -5.6 | -7.1 | -7.7 | -9.3 | -12.8 | -15.6 | none | none | none | none | none |
| bin3_Raw_0.bin | -7.1 | -6.8 | -5.8 | -4.6 | -7.9 | -11.4 | -16.0 | none | none | none | none | none |
| bin4_Raw_0.bin | -6.5 | -6.5 | -6.1 | -5.2 | -6.3 | -12.4 | -15.4 | none | none | none | none | none |
| bin5_Raw_0.bin | -7.2 | -7.1 | -8.3 | -8.3 | -7.1 | -10.0 | -15.6 | none | none | none | none | none |
| bin6_Raw_0.bin | -6.7 | -5.8 | -7.3 | -7.7 | -9.2 | -12.4 | -14.4 | none | none | none | none | none |
| bin7_Raw_0.bin | -6.6 | -6.3 | -6.9 | -4.4 | -7.9 | -10.5 | -13.2 | none | none | none | none | none |
| bin8_Raw_0.bin | -5.8 | -4.5 | -6.5 | -5.1 | -6.2 | -12.6 | -17.0 | none | none | none | none | none |
| bin9_Raw_0.bin | -6.2 | -6.1 | -7.6 | -6.8 | -8.9 | -12.9 | -14.7 | none | none | none | none | none |
| bin10_Raw_0.bin | -7.0 | -6.2 | -7.7 | -4.9 | -5.7 | -9.6 | -12.8 | none | none | none | none | none |
| bin11_Raw_0.bin | -4.7 | -0.8 | -4.8 | -4.9 | -8.9 | -11.6 | -13.7 | none | none | none | none | none |

% of cells >= 10 dB over noise, by range:

| recording | 0-10 m | 10-20 m | 20-30 m | 30-40 m | 40-50 m | 50-60 m | 60-70 m | 70-80 m | 80-90 m | 90-100 m | 100-110 m | 110-120 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bin0_Raw_0.bin | 1.16 | 2.00 | 0.65 | 0.23 | 0.15 | 0.11 | 0.10 | 0.16 | 0.05 | 0.02 | 0.01 | 0.01 |
| bin1_Raw_0.bin | 0.04 | 0.31 | 0.22 | 1.19 | 0.94 | 0.25 | 0.09 | 0.03 | 0.01 | 0.01 | 0.00 | 0.01 |
| bin2_Raw_0.bin | 2.18 | 1.25 | 0.52 | 0.38 | 0.39 | 0.25 | 0.08 | 0.05 | 0.04 | 0.03 | 0.02 | 0.01 |
| bin3_Raw_0.bin | 1.24 | 0.54 | 1.18 | 1.07 | 0.51 | 0.24 | 0.07 | 0.03 | 0.04 | 0.04 | 0.03 | 0.02 |
| bin4_Raw_0.bin | 0.49 | 0.55 | 0.94 | 0.92 | 0.88 | 0.23 | 0.10 | 0.04 | 0.04 | 0.02 | 0.01 | 0.01 |
| bin5_Raw_0.bin | 0.26 | 0.28 | 0.18 | 0.26 | 0.66 | 0.36 | 0.08 | 0.06 | 0.06 | 0.03 | 0.03 | 0.01 |
| bin6_Raw_0.bin | 0.91 | 0.72 | 0.51 | 0.37 | 0.30 | 0.21 | 0.14 | 0.07 | 0.03 | 0.02 | 0.02 | 0.01 |
| bin7_Raw_0.bin | 1.91 | 1.23 | 0.86 | 1.34 | 0.68 | 0.41 | 0.25 | 0.17 | 0.08 | 0.03 | 0.01 | 0.01 |
| bin8_Raw_0.bin | 1.61 | 0.90 | 0.92 | 1.18 | 0.96 | 0.16 | 0.06 | 0.03 | 0.02 | 0.01 | 0.04 | 0.02 |
| bin9_Raw_0.bin | 0.74 | 0.63 | 0.40 | 0.62 | 0.26 | 0.15 | 0.13 | 0.07 | 0.04 | 0.02 | 0.02 | 0.02 |
| bin10_Raw_0.bin | 0.40 | 0.74 | 0.73 | 1.94 | 1.71 | 0.56 | 0.27 | 0.13 | 0.06 | 0.04 | 0.05 | 0.01 |
| bin11_Raw_0.bin | 1.77 | 2.04 | 0.83 | 0.83 | 0.33 | 0.24 | 0.19 | 0.12 | 0.08 | 0.06 | 0.05 | 0.04 |

## 1. Frames whose car speed could be read (needed only for sections 2-4)

Stationary = everything that stands still in the world (road, barriers, poles, signs, bridges).

| recording | speed-readable frames / total | corrupt | ego speed median (min-max) m/s | noise dB (cross-check of section 0) | ADC clipped |
|---|---|---|---|---|---|
| bin0_Raw_0.bin | 2979 / 3000 | 18 | 22.5 (20.2-26.2) | 44.3 | 0.000% |
| bin1_Raw_0.bin | 397 / 3000 | 12 | 29.8 (27.8-30.5) | 44.1 | 0.000% |
| bin2_Raw_0.bin | 941 / 3000 | 7 | 5.2 (2.8-6.8) | 44.2 | 0.000% |
| bin3_Raw_0.bin | 1441 / 3000 | 18 | 35.0 (4.0-35.0) | 44.1 | 0.000% |
| bin4_Raw_0.bin | 557 / 3000 | 0 | 32.5 (2.8-33.0) | 44.1 | 0.000% |
| bin5_Raw_0.bin | 182 / 3000 | 7 | 3.8 (2.8-33.0) | 44.4 | 0.000% |
| bin6_Raw_0.bin | 966 / 3000 | 8 | 6.0 (2.8-35.0) | 44.4 | 0.000% |
| bin7_Raw_0.bin | 1178 / 3000 | 24 | 4.0 (2.8-32.5) | 44.4 | 0.000% |
| bin8_Raw_0.bin | 64 / 3000 | 1 | 29.8 (29.8-30.2) | 44.5 | 0.000% |
| bin9_Raw_0.bin | 798 / 3000 | 21 | 10.0 (4.8-35.0) | 44.4 | 0.000% |
| bin10_Raw_0.bin | 227 / 3000 | 2 | 28.2 (2.8-31.0) | 44.4 | 0.000% |
| bin11_Raw_0.bin | 2826 / 3000 | 16 | 27.8 (24.5-31.0) | 44.5 | 0.000% |

## 2. Stationary clutter (what STAP has to cancel)

CNR = stationary power over noise. Spikiness E[tau^2]: 1 = smooth; higher = spikier (K-distribution nu = 1/(E-1)).

| recording | CNR median dB | CNR p10 / p90 dB | spikiness E[tau^2] (nu) | strongest angle |
|---|---|---|---|---|
| bin0_Raw_0.bin | -10.2 | -13.4 / -3.5 | 2.50 (0.67) | +78 deg |
| bin1_Raw_0.bin | -10.5 | -14.5 / -7.0 | 3.36 (0.42) | +78 deg |
| bin2_Raw_0.bin | -6.9 | -11.3 / -2.6 | 2.82 (0.55) | -78 deg |
| bin3_Raw_0.bin | -5.3 | -10.7 / -2.1 | 3.13 (0.47) | -78 deg |
| bin4_Raw_0.bin | -6.2 | -11.8 / -3.5 | 2.50 (0.67) | -78 deg |
| bin5_Raw_0.bin | -11.8 | -15.2 / -7.5 | 3.19 (0.46) | -78 deg |
| bin6_Raw_0.bin | -9.8 | -12.8 / -6.2 | 2.63 (0.61) | -78 deg |
| bin7_Raw_0.bin | -9.1 | -12.0 / -4.2 | 2.15 (0.87) | -78 deg |
| bin8_Raw_0.bin | -9.6 | -16.5 / -4.0 | 3.76 (0.36) | -78 deg |
| bin9_Raw_0.bin | -8.9 | -12.4 / -3.3 | 2.63 (0.61) | -78 deg |
| bin10_Raw_0.bin | -5.5 | -9.6 / -1.8 | 3.74 (0.37) | -78 deg |
| bin11_Raw_0.bin | -8.1 | -12.3 / -4.9 | 3.53 (0.40) | +78 deg |

CNR by range (dB), every recording:

| recording | 0-10 m | 10-20 m | 20-30 m | 30-40 m | 40-50 m | 50-60 m | 60-70 m | 70-80 m | 80-90 m | 90-100 m | 100-110 m | 110-120 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bin0_Raw_0.bin | -6.2 | -2.6 | -6.1 | -8.7 | -11.3 | -13.4 | -15.6 | -25.1 | none | none | none | none |
| bin1_Raw_0.bin | -10.4 | -5.9 | -7.4 | -6.6 | -10.3 | -12.1 | -13.9 | none | none | none | none | none |
| bin2_Raw_0.bin | -5.7 | 0.1 | -6.8 | -10.8 | -14.3 | -19.2 | -26.8 | none | none | none | none | none |
| bin3_Raw_0.bin | -8.9 | -6.8 | -0.1 | -1.8 | -5.2 | -9.2 | -12.8 | -29.0 | none | none | none | none |
| bin4_Raw_0.bin | -8.4 | -8.4 | -0.3 | -4.4 | -4.9 | -10.1 | -12.3 | none | none | none | none | none |
| bin5_Raw_0.bin | -14.0 | -14.6 | -15.5 | -15.2 | -6.1 | -9.9 | -12.6 | -25.0 | none | none | none | none |
| bin6_Raw_0.bin | -11.5 | -4.9 | -7.3 | -10.3 | -14.6 | -17.0 | -15.7 | -22.8 | none | none | none | none |
| bin7_Raw_0.bin | -12.7 | -13.4 | -13.2 | -4.8 | -11.7 | -13.3 | -14.4 | -18.1 | none | none | none | none |
| bin8_Raw_0.bin | -8.4 | -5.5 | -10.0 | -10.7 | -7.1 | -11.7 | -18.8 | none | none | none | none | none |
| bin9_Raw_0.bin | -8.3 | -5.4 | -7.1 | -9.1 | -10.7 | -14.2 | -15.9 | none | none | none | none | none |
| bin10_Raw_0.bin | -9.2 | -1.8 | 0.3 | -5.5 | -8.9 | -9.7 | -16.9 | none | none | none | none | none |
| bin11_Raw_0.bin | -6.5 | -1.8 | -6.3 | -7.4 | -9.7 | -11.0 | -12.1 | -17.5 | none | none | none | none |

## 3. Strong stationary objects (poles, rails, signs: >= 15 dB over noise and >= 10 dB over the local stationary level)

'smooth reference' = about what smooth clutter alone produces. Well above it = discrete objects OR very spiky clutter (compare with the spikiness in section 2; regular lateral offsets / spacing point to objects).

| recording | per frame | smooth reference | strength p10/p50/p90 dB | main lateral offsets m (share) | along-track spacing p25/p50/p75 m |
|---|---|---|---|---|---|
| bin0_Raw_0.bin | 1.6 | 2.6 | 15.6 / 18.7 / 25.9 | -6 (9%), -7 (8%), -8 (7%) | 1.5 / 3.1 / 8.0 |
| bin1_Raw_0.bin | 1.2 | 3.3 | 15.5 / 18.2 / 26.1 | -8 (8%), -7 (8%), -13 (6%) | 1.3 / 4.2 / 26.2 |
| bin2_Raw_0.bin | 2.3 | 1.0 | 15.8 / 19.2 / 25.8 | -7 (10%), -6 (8%), -11 (8%) | 1.4 / 2.1 / 5.7 |
| bin3_Raw_0.bin | 3.8 | 3.8 | 16.0 / 20.1 / 26.3 | -16 (16%), -15 (12%), -17 (12%) | 3.3 / 7.1 / 13.9 |
| bin4_Raw_0.bin | 2.8 | 3.2 | 15.9 / 20.3 / 25.8 | -17 (21%), -18 (20%), -16 (11%) | 2.8 / 4.7 / 9.8 |
| bin5_Raw_0.bin | 1.5 | 1.0 | 15.8 / 18.9 / 24.4 | -24 (18%), -20 (17%), -29 (9%) | 2.4 / 2.4 / 2.4 |
| bin6_Raw_0.bin | 1.9 | 1.8 | 15.7 / 18.5 / 23.2 | -11 (9%), -10 (8%), -9 (7%) | 1.4 / 1.9 / 11.4 |
| bin7_Raw_0.bin | 2.7 | 1.4 | 15.7 / 19.0 / 24.5 | -9 (9%), +9 (5%), -5 (5%) | 1.5 / 1.9 / 2.9 |
| bin8_Raw_0.bin | 1.7 | 3.3 | 15.3 / 19.4 / 28.9 | +8 (16%), +10 (15%), +9 (13%) | 1.0 / 1.0 / 1.0 |
| bin9_Raw_0.bin | 2.1 | 2.3 | 15.6 / 18.8 / 25.6 | -8 (9%), -7 (7%), -11 (7%) | 1.5 / 3.6 / 8.8 |
| bin10_Raw_0.bin | 3.5 | 2.6 | 15.6 / 19.6 / 26.7 | -21 (11%), -10 (9%), -9 (9%) | 3.3 / 5.7 / 9.7 |
| bin11_Raw_0.bin | 2.3 | 3.1 | 15.4 / 17.7 / 23.5 | -10 (17%), -9 (14%), -6 (13%) | 2.5 / 3.4 / 8.2 |

## 4. Movers visible without STAP (outside the stationary speeds)

| recording | per frame | strength p10/p50/p90 dB | strength vs range (dB per decade) | extent m | flicker std dB | track frames p50/p90 | top radial speeds m/s |
|---|---|---|---|---|---|---|---|
| bin0_Raw_0.bin | 0.3 | 15.3 / 17.2 / 22.2 | -5.5 | 1.6 | 2.6 | 2 / 8 | +0.0, +10.9, +18.1 |
| bin1_Raw_0.bin | 1.4 | 15.4 / 17.7 / 23.8 | -17.5 | 1.6 | 2.2 | 2 / 10 | +0.0, +10.9, +7.2 |
| bin2_Raw_0.bin | 2.5 | 15.7 / 19.0 / 26.9 | -3.7 | 2.1 | 3.9 | 2 / 18 | +0.0, +25.4, -29.0 |
| bin3_Raw_0.bin | 0.7 | 15.6 / 18.9 / 27.7 | -11.7 | 1.6 | 2.3 | 3 / 23 | +0.0, +7.2, +3.6 |
| bin4_Raw_0.bin | 1.3 | 16.1 / 20.0 / 24.5 | -1.2 | 1.6 | 1.8 | 2 / 19 | +0.0, +3.6, +7.2 |
| bin5_Raw_0.bin | 1.9 | 15.8 / 18.6 / 24.2 | -9.3 | 1.6 | 2.4 | 1 / 8 | +0.0, +25.4, -21.7 |
| bin6_Raw_0.bin | 1.3 | 15.5 / 18.0 / 23.5 | -2.1 | 1.6 | 3.2 | 2 / 8 | +0.0, +25.4, -29.0 |
| bin7_Raw_0.bin | 2.8 | 15.7 / 19.0 / 26.5 | -5.5 | 2.1 | 2.9 | 2 / 17 | +0.0, -29.0, +25.4 |
| bin8_Raw_0.bin | 2.0 | 15.8 / 21.4 / 28.6 | -1.6 | 1.6 | 2.5 | 1 / 8 | +0.0, +7.2, +3.6 |
| bin9_Raw_0.bin | 1.0 | 15.6 / 18.6 / 25.3 | -1.8 | 1.6 | 3.6 | 2 / 8 | +0.0, +21.7, +7.2 |
| bin10_Raw_0.bin | 2.3 | 15.9 / 22.8 / 32.2 | -1.2 | 1.6 | 2.5 | 2 / 29 | +0.0, +3.6, +7.2 |
| bin11_Raw_0.bin | 1.9 | 15.8 / 19.5 / 25.6 | -7.4 | 2.1 | 2.5 | 2 / 30 | +0.0, +3.6, +7.2 |

Free-space radar equation: a point target's power falls 40 dB per decade of range.

## 5. Windshield / near range

| recording | 0 m/s power below 1.5 m (dB over noise) | 0 m/s leakage in 8-40 m: max dB (at m) | mean dB |
|---|---|---|---|
| bin0_Raw_0.bin | 33.1 | 1.3 (9) | 0.4 |
| bin1_Raw_0.bin | 33.5 | 3.1 (38) | 0.8 |
| bin2_Raw_0.bin | 33.6 | 4.0 (10) | 1.4 |
| bin3_Raw_0.bin | 34.5 | 1.7 (9) | 0.5 |
| bin4_Raw_0.bin | 35.1 | 1.5 (9) | 0.4 |
| bin5_Raw_0.bin | 35.5 | 2.0 (16) | 0.4 |
| bin6_Raw_0.bin | 35.4 | 1.6 (15) | 0.8 |
| bin7_Raw_0.bin | 35.9 | 3.0 (35) | 0.9 |
| bin8_Raw_0.bin | 36.3 | 1.1 (16) | 0.2 |
| bin9_Raw_0.bin | 36.6 | 1.7 (9) | 0.4 |
| bin10_Raw_0.bin | 36.5 | 2.1 (9) | 1.1 |
| bin11_Raw_0.bin | 36.9 | 1.5 (18) | 0.9 |

## 6. RX calibration (focus = how point-like strong returns look; 1 = perfect)

| recording | cells | none | YAML (living room) | estimated in the car | best |
|---|---|---|---|---|---|
| bin0_Raw_0.bin | 1700 | 0.965 | 0.975 | 0.975 | yaml |
| bin1_Raw_0.bin | 294 | 0.966 | 0.979 | 0.980 | in_car |
| bin2_Raw_0.bin | 1554 | 0.959 | 0.970 | 0.970 | in_car |
| bin3_Raw_0.bin | 2998 | 0.964 | 0.977 | 0.978 | in_car |
| bin4_Raw_0.bin | 1104 | 0.967 | 0.978 | 0.978 | in_car |
| bin5_Raw_0.bin | 239 | 0.963 | 0.975 | 0.975 | yaml |
| bin6_Raw_0.bin | 926 | 0.963 | 0.973 | 0.973 | in_car |
| bin7_Raw_0.bin | 2432 | 0.959 | 0.975 | 0.976 | in_car |
| bin8_Raw_0.bin | 109 | 0.960 | 0.970 | 0.972 | in_car |
| bin9_Raw_0.bin | 866 | 0.965 | 0.977 | 0.976 | yaml |
| bin10_Raw_0.bin | 544 | 0.962 | 0.975 | 0.976 | in_car |
| bin11_Raw_0.bin | 4126 | 0.969 | 0.975 | 0.976 | in_car |

**All recordings together** (16892 cells; estimated on even frames, scored on odd): none 0.964, YAML 0.975, in-car 0.975 -> best: **in_car**

In-car estimate: gain [1.0, 1.245, 1.214, 1.157], phase [0.0, -8.0, 0.9, -3.0] deg (living-room YAML: gain [1.0, 1.245, 1.214, 1.157], phase [0.0, -8.0, 0.9, -3.0] deg).
As YAML: `rx_calibration: [[1.0, 0.0], [1.2329, -0.173331], [1.214113, 0.019576], [1.155228, -0.060047]]`
