# 🧠 Synaptix-Kinesis

> **Bidirectional Sign Language AI Platform** — Real-time, multi-lingual, production-grade.

Final semester AI project | 2nd Year | Built on top of what SignBridge lacked.

---

## 🚀 What makes this different from SignBridge?

| Feature | SignBridge | Synaptix-Kinesis |
|---|---|---|
| Speech → Sign | ✅ | ✅ |
| Sign → Speech/Text (SLR) | ❌ | ✅ |
| Multi sign language (ISL/ASL/BSL) | ❌ | ✅ |
| Face recognition (signer ID) | ❌ | ✅ |
| Custom pose estimation model | ❌ | ✅ |
| Full MLOps pipeline | ❌ | ✅ |
| CI/CD + monitoring | ❌ | ✅ |
| Edge / ONNX deployment | ❌ | ✅ |

---

## 🗂️ Project Structure

```
Synaptix-Kinesis/
├── data/
│   ├── raw/              # raw downloaded datasets
│   ├── processed/        # cleaned keypoints, tensors
│   └── annotations/      # label files, gloss mappings
├── notebooks/            # Colab/Kaggle training notebooks
├── src/
│   ├── pose/             # pose estimation module
│   ├── slr/              # sign language recognition
│   ├── slp/              # sign language production
│   ├── face/             # face recognition + signer ID
│   ├── translation/      # sign-to-sign cross-lingual
│   ├── api/              # FastAPI inference server
│   └── utils/            # shared helpers
├── models/
│   ├── checkpoints/      # .pt training checkpoints
│   ├── onnx/             # exported ONNX models
│   └── registry/         # MLflow model registry
├── mlops/
│   ├── configs/          # YAML train configs
│   ├── dvc/              # DVC pipeline files
│   └── monitoring/       # Prometheus + Grafana configs
├── scripts/              # data download, preprocess, export
├── tests/                # unit + integration tests
└── docs/                 # architecture diagrams, reports
```

---

## 📦 Datasets Used

| Dataset | Task | Sign Language | Size |
|---|---|---|---|
| INCLUDE | SLR | ISL | 263 classes, 4,287 videos |
| WLASL | SLR | ASL | 2,000 words, 21,083 videos |
| MS-ASL | SLR | ASL | 1,000 classes, 25,513 videos |
| How2Sign | SLR + SLP | ASL | continuous signing |
| SignBridge Lexicons | SLP | ISL | pose files |
| Phoenix-2014T | Translation | DGS→German | 7,096 sentences |

---

## ⚡ Quickstart (Colab)

```python
# 1. Clone repo
!git clone https://github.com/YOUR_USERNAME/Synaptix-Kinesis
%cd Synaptix-Kinesis

# 2. Install dependencies
!pip install -r requirements.txt

# 3. Download datasets
!python scripts/download_datasets.py --dataset include

# 4. Extract pose keypoints
!python scripts/extract_poses.py --input data/raw/include --output data/processed/include

# 5. Train SLR model
!python scripts/train.py --config mlops/configs/slr_config.yaml
```

---

## 🏗️ Architecture

```
INPUT: Speech / Text / Video / Pose file
       ↓
   [ASR + NLP]     [Pose Estimation]   [Face Recognition]
       ↓                  ↓                    ↓
   [SLP Module]      [SLR Module]        [Signer ID]
       ↓                  ↓
   [Sign-to-Sign Translation (ISL↔ASL↔BSL)]
       ↓
OUTPUT: TTS + Transcript / 3D Avatar / SignWriting
       ↓
   [FastAPI Server → Flutter / React / Edge]
       ↓
   [MLOps: MLflow | DVC | GitHub Actions | Grafana]
```

---

## 👥 Team
Built for AI Final Semester Project — SignBridgeApp org.
