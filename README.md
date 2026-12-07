# radar-stap

STAP (space-time adaptive processing) on a car: find moving cars on the highway with a
**TI IWR1843BOOST + DCA1000EVM** (77 GHz, 4 RX, 1 TX) on the dashboard, comparing six methods,
with the heavy maths on the GPU.

```text
take bins  ->  check frames  ->  STAP on the GPU  ->  results
(12 highway     select_frames.py    car_stap_lab.py      results.json + plots
 recordings)                        (adds known clutter + fake cars, scores every method)
```

## Read in this order

1. [Setup](docs/01_setup.md): install with the GPU, check it works
2. [The pipeline](docs/02_pipeline.md): the commands, one file or all 12
3. [Reading the results](docs/03_results.md): what every number and plot means
4. [Code map](docs/04_code_map.md): which file does what

## Layout

```text
configs/radar_capture_vehicle_highway.yaml   the settings the recordings were made with
outputs/highway/                             the 12 recordings + frame_manifest.json
outputs/car_stap_lab/                        results, one folder per recording
scripts/select_frames.py, car_stap_lab.py    the two pipeline steps
src/radar_stap/                              the package (docs/04_code_map.md)
tests/                                       python -m pytest -q
```

Sign conventions: radial velocity negative = approaching; angle positive = toward the RX4 end of the board.
