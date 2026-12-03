# Train on your own machine

Same training as notebook 07, saved to the same shared Drive folder, so you can switch between Colab and your machine.

| Who | `--target` |
|---|---|
| Mack | `Bassoon`, `Clarinet` |
| Likkhith | `Flute` |
| Agam | `Sax` |
| Steve | `Oboe` |

Only one machine should train a given instrument at a time.

## You need
- About 30 GB free disk and ideally 16 GB RAM
- A Mac needs Apple Silicon and macOS 14 or newer
- Google Drive for desktop, with a shortcut to the shared **Cadenza Challenge** folder in My Drive
- The dataset archives in one folder: `metadata.zip`, `EnsembleSet_Mix_1.zip`, `CadenzaWoodwind.zip`

## Setup (once)
Install `uv` and `rubberband`:
- Mac: `brew install uv rubberband`
- Linux: install uv, then `sudo apt install rubberband-cli`
- Windows (untested): install uv, download the Rubber Band command-line tool and add it to PATH

From the repo root:
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r cadenza/requirements-local.txt
cd third_party/clarity/recipes/cad2/task2/ConvTasNet
```
NVIDIA on Windows: also install the CUDA build of torch (see pytorch.org), or it will run on the CPU.

## Test first (does not touch the shared Drive)
```bash
python run_local.py --target Flute --zenodo-dir ~/zenodo_download --smoke
```
The first run unpacks the data into `~/cadenza_local` (about 12 GB).

## Train
```bash
python run_local.py --target Flute
```
- **Stop:** Ctrl+C. You lose only the unfinished epoch.
- **Continue:** run the same command again. It picks the newest checkpoint on Drive.
- **Finish at a set epoch:** add `--until-epoch 20` (writes `best_model.pth`).
- **Make `best_model.pth` from what you have:** add `--export-only`.
- **Shared folder not found:** add `--drive-dir "/path/to/Cadenza Challenge"`.

## Good to know
- On an M2 Pro (16 GB) one epoch takes about 1 h 50 min. On a Colab T4 it was about 49 min.
- Laptop: stay plugged in with the lid open. Closing the lid pauses training.
- Close Docker and heavy browser tabs. Swapping slows training a lot.
- Each epoch adds about 260 MB to the shared Drive. Old `epoch-*.ckpt` files can be deleted; keep the newest and `best/`.
- `val_loss` around 0.006 is normal so far. `nan` is not.
