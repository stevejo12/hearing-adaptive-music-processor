"""Train one instrument's ConvTasNet on your own machine. Safe to stop (Ctrl+C) and re-run: it resumes.

    python run_local.py --target Sax --zenodo-dir ~/zenodo_download

See cadenza/LOCAL_TRAINING.md.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
CLARITY = HERE.parents[3]
IS_MAC = platform.system() == "Darwin"
EXP_BASE = "exp1_segment_3s_rhyreg"  # same names as notebook 07, so Colab and local runs can resume each other


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", required=True, choices=["Bassoon", "Clarinet", "Flute", "Oboe", "Sax", "Cello", "Viola", "Violin"])
    p.add_argument("--drive-dir", type=Path, help="Shared 'Cadenza Challenge' folder (auto-detected if possible)")
    p.add_argument("--data-root", type=Path, default=Path.home() / "cadenza_local", help="Where the prepared audio lives")
    p.add_argument("--zenodo-dir", type=Path, help="Folder with the 4 dataset archives (only needed the first time)")
    p.add_argument("--until-epoch", type=int, help="Finish after this epoch number and write best_model.pth")
    p.add_argument("--memory-gb", type=float, default=12.0, help="Restart from the last checkpoint above this")
    p.add_argument("--export-only", action="store_true", help="Only write best_model.pth from the best checkpoint")
    p.add_argument("--smoke", action="store_true", help="Quick test in a local folder; does not touch the shared Drive")
    return p.parse_args()


def find_drive_dir():
    candidates = list((Path.home() / "Library/CloudStorage").glob("GoogleDrive-*/My Drive/Cadenza Challenge"))
    candidates += [Path(f"{letter}:/My Drive/Cadenza Challenge") for letter in "GHI"]
    found = [c for c in candidates if c.exists()]
    if len(found) != 1:
        sys.exit(f"Could not pick the shared folder automatically (found {len(found)}). Pass --drive-dir.")
    return found[0]


def prepare_data(data_root, zenodo_dir, env):
    task = data_root / "cad2" / "task2"
    done = task / ".prepared"
    if done.exists() or ((task / "metadata/music.valid.json").exists() and (task / "audio/valid").exists()):
        return task
    if zenodo_dir is None:
        sys.exit(f"No prepared data in {task}. Pass --zenodo-dir the first time.")
    zenodo_dir = zenodo_dir.expanduser().resolve()
    needed = ["metadata.zip", "EnsembleSet_Mix_1.zip", "CadenzaWoodwind.zip"]
    missing = [n for n in needed if not (zenodo_dir / n).exists()]
    if missing:
        sys.exit(f"Missing in {zenodo_dir}: {missing}")
    data_root.mkdir(parents=True, exist_ok=True)
    script = CLARITY / "recipes/cad2/task2/process_dataset/process_zenodo_download.py"
    subprocess.run([sys.executable, str(script), f"path.zenodo_download_path='{zenodo_dir}'", f"path.root='{task}'"],
                   cwd=data_root, env=env, check=True)
    done.touch()
    return task


def memory_gb(proc):
    """Memory of the training process. On Mac use `top`, which includes the GPU's share of unified memory."""
    total = 0.0
    try:
        for x in [proc] + proc.children(recursive=True):
            if IS_MAC:
                out = subprocess.run(["top", "-l", "1", "-pid", str(x.pid), "-stats", "mem"],
                                     capture_output=True, text=True).stdout.split()[-1].rstrip("+-")
                total += float(out[:-1]) / {"K": 1024**2, "M": 1024, "G": 1}[out[-1]]
            else:
                total += x.memory_info().rss / 2**30
    except (psutil.Error, ValueError, IndexError, KeyError):
        pass
    return total


def newest_checkpoint(ckpt_dir):
    # Newest by time: a resumed run writes last-v1.ckpt, last-v2.ckpt ... instead of overwriting last.ckpt.
    ckpts = list(ckpt_dir.glob("*.ckpt"))
    return max(ckpts, key=lambda p: p.stat().st_mtime) if ckpts else None


def main():
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join(filter(None, [str(CLARITY), os.environ.get("PYTHONPATH")])),
           "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    if not args.export_only and not shutil.which("rubberband"):
        sys.exit("The 'rubberband' program is not installed (see cadenza/LOCAL_TRAINING.md).")
    task = prepare_data(data_root, args.zenodo_dir, env)

    exp_name = f"{EXP_BASE}_{args.target.lower()}"
    if args.smoke:
        drive_exp = data_root / "smoke" / exp_name
        shutil.rmtree(drive_exp, ignore_errors=True)
        env["SMOKE"] = "1"
    else:
        drive_exp = (args.drive_dir.expanduser() if args.drive_dir else find_drive_dir()) / exp_name
    ckpt_dir = drive_exp / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    env["RHYREG_CACHE"] = str(data_root / "rhyreg_cache")
    if args.export_only:
        env["EXPORT_ONLY"] = "1"

    epochs = 1 if args.smoke else args.until_epoch + 1 if args.until_epoch is not None else 200
    num_workers = "2" if platform.system() == "Linux" else "0"  # workers crash on Mac, can't start on Windows

    for attempt in range(1, 4):
        ckpt = newest_checkpoint(ckpt_dir)
        cmd = [sys.executable, "-u", "train_local.py",
               "--exp_dir", f"exp/{exp_name}", "--drive_ckpt_dir", str(ckpt_dir),
               "--root_path", str(task / "audio"), "--music_tracks_file", str(task / "metadata"),
               "--target", args.target, "--segment_length", "2.0", "--samples_per_track", "64",
               "--X", "10", "--R", "4", "--batch_size", "1", "--aggregate", "4",
               "--epochs", str(epochs), "--num_workers", num_workers, "--lr", "0.0001"]
        if ckpt and not args.export_only:
            cmd += ["--ckpt_path", str(ckpt)]
        print(f"[run] attempt {attempt}: {args.target}, saving to {drive_exp}")
        print(f"[run] resume from: {ckpt or 'nothing, starting fresh'}", flush=True)

        proc = subprocess.Popen(cmd, cwd=HERE, env=env)
        if IS_MAC:  # stop the Mac idle-sleeping while training runs (closing the lid still sleeps it)
            subprocess.Popen(["caffeinate", "-dimsu", "-w", str(proc.pid)])
        too_big = False
        try:
            while proc.poll() is None:
                used = memory_gb(psutil.Process(proc.pid))
                if used > args.memory_gb:
                    print(f"[run] memory {used:.1f} GB > {args.memory_gb}, restarting", flush=True)
                    proc.kill()
                    proc.wait()
                    too_big = True
                    break
                time.sleep(10)
        except (KeyboardInterrupt, psutil.NoSuchProcess):
            proc.terminate()
            proc.wait()
        if not too_big:
            sys.exit(proc.returncode)
    sys.exit("Memory limit hit 3 times. Close other apps or raise --memory-gb.")


if __name__ == "__main__":
    main()
