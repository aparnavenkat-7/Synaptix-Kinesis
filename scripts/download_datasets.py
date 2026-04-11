"""
scripts/download_datasets.py
Downloads and organizes all datasets for Synaptix-Kinesis.
Run: python scripts/download_datasets.py --dataset all
"""

import os
import argparse
import subprocess
from pathlib import Path

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "include": {
        "name": "INCLUDE (ISL — Indian Sign Language)",
        "classes": 263,
        "videos": 4287,
        "language": "ISL",
        "task": "SLR",
        "instructions": """
  INCLUDE Dataset — Indian Sign Language Recognition
  ─────────────────────────────────────────────────
  1. Visit: https://zenodo.org/record/4010759
  2. Download: INCLUDE.zip (requires free Zenodo account)
  3. Extract to: data/raw/include/
  4. Run: python scripts/extract_poses.py --input data/raw/include --output data/processed/include

  OR use Kaggle (faster):
  !kaggle datasets download -d vaishnavimahesh/include-dataset
""",
        "kaggle_cmd": "kaggle datasets download -d vaishnavimahesh/include-dataset -p data/raw/include --unzip",
        "colab_note": "Best ISL dataset. 263 ISL signs, 4,287 videos, 9 signers.",
    },

    "wlasl": {
        "name": "WLASL (Word-Level ASL)",
        "classes": 2000,
        "videos": 21083,
        "language": "ASL",
        "task": "SLR",
        "instructions": """
  WLASL Dataset — Word-Level American Sign Language
  ─────────────────────────────────────────────────
  1. Visit: https://dxli94.github.io/WLASL/
  2. Download JSON + videos via their downloader script
  3. Extract to: data/raw/wlasl/
  
  Faster — Kaggle mirror:
  !kaggle datasets download -d risangbaskoro/wlasl-processed -p data/raw/wlasl --unzip
""",
        "kaggle_cmd": "kaggle datasets download -d risangbaskoro/wlasl-processed -p data/raw/wlasl --unzip",
        "colab_note": "Best ASL dataset. 2,000 words. Use top-100 or top-300 for fast training.",
    },

    "msasl": {
        "name": "MS-ASL (Microsoft ASL)",
        "classes": 1000,
        "videos": 25513,
        "language": "ASL",
        "task": "SLR",
        "instructions": """
  MS-ASL Dataset
  ──────────────
  1. Visit: https://www.microsoft.com/en-us/research/project/ms-asl/
  2. Fill research agreement form
  3. Download and extract to: data/raw/msasl/
  
  Alternative: Use WLASL which is openly available.
""",
        "kaggle_cmd": None,
        "colab_note": "Large ASL dataset from Microsoft. Requires form submission.",
    },

    "how2sign": {
        "name": "How2Sign (Continuous ASL)",
        "classes": None,
        "videos": 35000,
        "language": "ASL",
        "task": "SLR + SLP",
        "instructions": """
  How2Sign Dataset — Continuous Sign Language
  ────────────────────────────────────────────
  1. Visit: https://how2sign.github.io/
  2. Download RGB videos + 2D/3D keypoints (pre-extracted!)
  3. Extract to: data/raw/how2sign/
  
  NOTE: They provide pre-extracted OpenPose keypoints — use those directly.
  This saves massive compute time on Colab!
""",
        "kaggle_cmd": None,
        "colab_note": "Continuous ASL. Great for SLP. Pre-extracted keypoints available!",
    },

    "phoenix": {
        "name": "Phoenix-2014T (German Sign Language → German text)",
        "classes": None,
        "videos": 7096,
        "language": "DGS",
        "task": "Translation",
        "instructions": """
  PHOENIX-2014-T Dataset
  ──────────────────────
  1. Visit: https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX/
  2. Register and download
  3. Extract to: data/raw/phoenix/
  
  Used for sign-to-text translation benchmarks.
""",
        "kaggle_cmd": None,
        "colab_note": "Standard benchmark for sign language translation.",
    },
}


def print_dataset_info(key, info):
    print(f"\n{'='*60}")
    print(f"  {info['name']}")
    print(f"{'='*60}")
    print(f"  Language  : {info['language']}")
    print(f"  Task      : {info['task']}")
    if info['classes']:
        print(f"  Classes   : {info['classes']}")
    print(f"  Videos    : {info['videos']}")
    print(f"  Colab tip : {info['colab_note']}")
    print(info['instructions'])


def try_kaggle_download(key, info):
    if not info.get('kaggle_cmd'):
        print(f"  [!] No Kaggle download for {key}. Follow manual instructions above.")
        return False
    print(f"\n  Attempting Kaggle download for {key}...")
    print(f"  Command: {info['kaggle_cmd']}")
    try:
        subprocess.run(info['kaggle_cmd'], shell=True, check=True)
        print(f"  [✓] Downloaded {key} successfully!")
        return True
    except subprocess.CalledProcessError:
        print(f"  [!] Kaggle download failed. Make sure kaggle.json is configured.")
        print(f"      Run: !pip install kaggle && mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/")
        return False


def generate_colab_notebook_cells():
    """Prints copy-pasteable Colab cells for dataset setup."""
    print("\n" + "="*60)
    print("  COLAB QUICKSTART — Copy these cells into your notebook")
    print("="*60)

    print("""
# ── CELL 1: Install Kaggle ──────────────────────────────
!pip install kaggle -q
from google.colab import files
files.upload()  # upload your kaggle.json here
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

# ── CELL 2: Download INCLUDE (ISL) ──────────────────────
!kaggle datasets download -d vaishnavimahesh/include-dataset -p data/raw/include --unzip
!echo "INCLUDE downloaded!"

# ── CELL 3: Download WLASL top-300 ──────────────────────
!kaggle datasets download -d risangbaskoro/wlasl-processed -p data/raw/wlasl --unzip
!echo "WLASL downloaded!"

# ── CELL 4: Mount Google Drive (to persist data) ────────
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/Synaptix-Kinesis/data

# ── CELL 5: Symlink data to Drive ───────────────────────
!ln -sf /content/drive/MyDrive/Synaptix-Kinesis/data /content/Synaptix-Kinesis/data
!echo "Drive linked — data will persist across sessions!"
""")


def main():
    parser = argparse.ArgumentParser(description="Synaptix-Kinesis Dataset Manager")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()) + ["all"], default="all")
    parser.add_argument("--download", action="store_true", help="Actually attempt kaggle download")
    parser.add_argument("--colab", action="store_true", help="Print Colab notebook cells")
    args = parser.parse_args()

    print("\n🧠 Synaptix-Kinesis — Dataset Manager")
    print("Recommended training order: INCLUDE → WLASL → How2Sign → Phoenix\n")

    targets = DATASETS.keys() if args.dataset == "all" else [args.dataset]

    for key in targets:
        info = DATASETS[key]
        print_dataset_info(key, info)
        if args.download:
            try_kaggle_download(key, info)

    if args.colab:
        generate_colab_notebook_cells()

    print("\n📌 NEXT STEP: After downloading, run:")
    print("   python scripts/extract_poses.py --input data/raw/include --output data/processed/include")
    print("   python scripts/train.py --config mlops/configs/slr_config.yaml\n")


if __name__ == "__main__":
    main()
