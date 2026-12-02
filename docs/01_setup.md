# 1. Setup (once, on your PC)

Run every command in PowerShell **from the repository root** (the folder with `pyproject.toml`).

## 1.1 Install

1. Python 3.10 or newer (python.org, tick "Add python.exe to PATH").
2. Install the code, the test tools, and the GPU library (CuPy for CUDA 12):

   ```powershell
   python -m pip install -e ".[dev,gpu]"
   ```

   `-e` = editable: code edits take effect without reinstalling. Behind the corporate proxy, add
   `--index-url` for Artifactory as usual.

## 1.2 Check it works

```powershell
python -m pytest -q
```

Expect `166 passed, 1 skipped` without a GPU and **`167 passed` with the GPU working**: the one test that
skips on a machine without a GPU (`tests/test_batched.py::test_cupy_matches_reference_if_available`)
checks that the GPU gives the same answer as the CPU. If it still says `1 skipped`, CuPy cannot see
the GPU: check `nvidia-smi` works and that you installed `cupy-cuda12x` (not another CUDA version).

## 1.3 The files this pipeline uses

| File | What it is |
|---|---|
| `configs/radar_capture_vehicle_highway.yaml` | the radar settings the 12 highway recordings were made with (dashboard mount, 100 km/h). Do not change the waveform part: it must match the recordings |
| `outputs/highway/bin0_Raw_0.bin` ... `bin11_Raw_0.bin` | the 12 raw recordings (3000 frames each) |
| `outputs/highway/frame_manifest.json` | which frames are usable (made by step 1 of the pipeline) |
| `scripts/select_frames.py` | pipeline step 1 |
| `scripts/car_stap_lab.py` | pipeline step 2 (the STAP experiment) |

Next: [2. The pipeline](02_pipeline.md).
