# 2. The pipeline: take bins -> check frames -> STAP on the GPU

```text
outputs/highway/bin*_Raw_0.bin          the 12 raw recordings
        |
        |  step 1: scripts/select_frames.py    which frames are usable
        v
outputs/highway/frame_manifest.json
        |
        |  step 2: scripts/car_stap_lab.py     add known road clutter + known fake cars,
        |                                      run every STAP method (GPU), score them
        v
outputs/car_stap_lab/bin<N>_Raw_0/      results.json + plots, one folder per recording
```

Why step 2 adds fake clutter: on the dashboard mount the real road clutter is weaker than the
radar's own noise, so there is nothing for STAP to cancel. Step 2 keeps the real recording (real
noise, real cars, the board's real channel errors) and adds simulated road clutter for your exact
mount and speed, plus 12 fake cars whose position and speed are known exactly. Every method is then
graded against that answer key.

## Step 1: check the frames (optional: step 2 does this itself if the manifest is missing)

```powershell
python scripts/select_frames.py --config configs/radar_capture_vehicle_highway.yaml --inputs "outputs/highway/bin*_Raw_0.bin" --output outputs/highway/frame_manifest.json
```

It marks every frame of every file. **Optional**: step 2 builds the manifest itself if it is missing.
The only thing step 2 takes from it is which frames have a **lost chirp** (corrupt, 0-0.8% of frames
per file). The speed labels are informational: step 2 sets the speed itself.

## Step 2: the STAP experiment

### All 12 recordings, every frame (the command)

```powershell
python scripts/car_stap_lab.py --config configs/radar_capture_vehicle_highway.yaml --inputs "outputs/highway/bin*_Raw_0.bin"
```

The first line printed must say `backend: cupy (single)`; otherwise the GPU is not being used (see
[1.2](01_setup.md)). After each chunk it prints the time taken and the hours left for that file.

**Safe to stop and restart.** Progress is saved after every chunk (`progress.json` next to
`results.json`); re-running the same command continues where it stopped. Changing an option restarts
the affected files.

### What it does

1. Every frame of every file is processed. Only corrupt frames (a lost chirp) are left out; a clean
   frame next to a corrupt one is still tested and learns from its clean neighbours only.
2. Frames go through in chunks of `--chunk-frames` (100). This is only a memory / restart step: each
   chunk gets its own random road (no two chunks repeat the same clutter), the simulated road and the
   12 fake cars are added to the real frames on the GPU, and every method runs on the GPU.
3. For each road type, clutter strength, fake-car strength and training setting, the chunk results are
   merged exactly into one result over all the file's frames. Default: 5 road types x 3 clutter
   strengths x 3 fake-car strengths x 2 training policies = **90 test conditions**. The fake cars are
   added once and rescaled for each strength (exact: their signal is linear in strength), so only the
   scoring is repeated.

### The options you will actually change

| Option | Default | What it controls |
|---|---|---|
| `--scenarios` | `clean impaired spiky` | road types: smooth / messy (bright and dark patches, 40 bright guard-rail-like points, a 6 dB step at 70 m, the car drifting 1 deg sideways, speed wobble, vibration) / random bright spots |
| `--spiky-nu` | `1 0.3 0.1` | how spiky the spiky road is (smaller = spikier); one road per value |
| `--cnr-db` | `20 30 40` | clutter strength over the noise: 100x, 1000x, 10000x |
| `--target-snr-db` | `-25 -22 -19` | fake-car strength: half, equal and double the power of -22 dB. Every "fraction of cars found" depends on it |
| `--training-policy` | `clean contaminated` | the filters learn from the data without the fake cars (best case; one set of filters is scored for every car strength, exact) / with them (realistic; each strength learns its own filters) |
| `--num-training` | the config value (128) | how many neighbouring range bins each method learns the clutter from; e.g. `32 64 128` to compare |
| `--methods` | `nonadaptive jdl efa pc mvdr nscm` | which methods to run |
| `--chunk-frames` | `100` | frames per chunk (memory / restart step only; smaller if the GPU runs out of memory) |
| `--max-frames` | all | quick checks only: the first N frames of each file |
| `--doppler-hypotheses` | `64` | speed steps the filters test (64 = 0.9 m/s apart) |
| `--backend` | `auto` | `auto` = GPU if it works, else CPU; `numpy` = the slow original code (reference only) |
| `--speed` | `27.78` | car speed in m/s (100 km/h) |

Everything else (`python scripts/car_stap_lab.py --help`) is fine at its default.

### Speed (measured)

Measured with the previous code on the RTX 3060: about 7 h per recording. The current code learns all
frames of a chunk at once from running sums, scores on the GPU and reuses the clean-policy filters for
all three car strengths (on CPU: about 2.4x faster per test condition; the GPU gain is not measured
yet). Read the "h left" printed after the 2nd-3rd chunk (the first includes GPU start-up).
Adding `--num-training 32 64 128` triples the number of test conditions.

### If something goes wrong

| Message | Fix |
|---|---|
| `... not in the manifest` | re-run step 1 including that file |
| `training snapshots < dimension D=64: sample covariance is singular` | too few training bins for MVDR/NSCM/PC: raise `--num-training` |
| `older results (format N) moved to results_vN.json` | normal: results in an older format are kept aside and never mixed with new ones |
| GPU out of memory | add `--frame-batch 4` (or 2) |

Next: [3. Reading the results](03_results.md).
