# pdc-a2-fa23-bcs-085

Food-101 image classifier: multi-GPU training on Kaggle (T4 x2), served from Docker on AWS EC2, retrained and redeployed by Jenkins on every pushed data batch.

CSC334 Parallel and Distributed Computing, Assignment-2, Fall 2026. Student: Nouman Zahid (FA23-BCS-085).

> Working record. Every step, command and result is logged here while the project is built. It will be rewritten into the final README at the end.

---

## Submission form fields

| Field | Value |
|---|---|
| Full Name | Nouman Zahid |
| Registration Number | FA23-BCS-085 |
| Web app URL | `http://<elastic-ip>:8000` (after EC2 setup) |
| GitHub Repo URL | https://github.com/NoumanZahid-85/pdc-a2-fa23-bcs-085 |
| Jenkins Job URL | `http://<elastic-ip>:8080/job/<job-name>/` (after Jenkins setup) |
| Docker Hub Image Name | `noumandockeruser65/fa23-bcs-085-food101` |

---

## Names and resources

| Resource | Name |
|---|---|
| GitHub repo (public) | `NoumanZahid-85/pdc-a2-fa23-bcs-085` |
| Docker Hub repo (public) | `noumandockeruser65/fa23-bcs-085-food101` |
| Kaggle source dataset | `dansbecker/food-101` |
| Kaggle batch dataset (private) | `noumanzahid85/fa23-bcs-085-batch` |
| Kaggle checkpoint dataset (private) | `noumanzahid85/fa23-bcs-085-checkpoint` |
| Kaggle training kernel (private) | `noumanzahid85/fa23-bcs-085-train` |
| Model | PyTorch ResNet-50, ImageNet-pretrained |
| Web app | Flask + gunicorn, port 8000 |
| VM | AWS EC2 t3.medium (Jenkins + app on the same VM) |

---

## Repository layout

| Path | Purpose | Status |
|---|---|---|
| `config/FA23-BCS-085.json` | Personal split config from the instructor | done |
| `split.py` | Split script, copied unchanged from Appendix A | done |
| `train.txt`, `test.txt` | Output of `split.py` (70% / 20%), image IDs only | done |
| `data/` | Data batches pushed for retraining (`batch_XX.csv`, columns `image_id,label`) | empty |
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | Kaggle training kernel (first run + retrain) | todo |
| `app/` | Flask app: `GET /accuracy`, `POST /predict` | todo |
| `Dockerfile` | Serving image | todo |
| `jenkins/build.sh` | Copy of the Jenkins "Execute shell" script | todo |

No images and no model files are stored in this repo. Images stay on Kaggle. Image IDs look like `apple_pie/1005649`.

---

## Work log

### 2026-12-06: Setup

**Split**

- Downloaded only `meta/classes.txt`, `meta/train.txt`, `meta/test.txt` from Kaggle to a temp folder (dataset path `food-101/food-101/meta/`).
- Ran the split exactly as the assignment says:

  ```
  python split.py config/FA23-BCS-085.json <food-101 folder with meta/> .
  ```

- Result: `train=70700 test=20200`. Files written to the repo root.
- Note: on Windows the files have CRLF line endings. Training code reads them with `.split()`, so this is harmless.

**Tools checked**

| Tool | Version |
|---|---|
| Python | 3.13.7 |
| Kaggle CLI | 2.2.5 (auth OK, user `noumanzahid85`) |
| Docker | 29.2.1 |
| Git | 2.52.0 |

- T4 x2 accelerator option: `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4`.

### 2026-12-06: Repo skeleton (Phase 2)

- Added `.gitignore` (model files, outputs, credentials).
- `train.txt` and `test.txt` stay in the repo root, where the split command (`... .`) writes them. They are not in `data/`, because `data/` only holds batches.
- First commit made on branch `main`.
- Public GitHub repo `pdc-a2-fa23-bcs-085`: pending (created on github.com, then pushed).

### 2026-12-06: Kaggle datasets (Phase 3)

- Checkpoint dataset: first version holds only `train.txt` and `test.txt`. No `model.pt` yet, so `train.py` will do the first (full) training run.
- Batch dataset: first version holds a `README.txt` placeholder. Jenkins uploads each new batch as a new version.

---

## Results (filled in later)

| Measure | Value |
|---|---|
| 1-GPU epoch time | |
| 2-GPU epoch time | |
| Speedup | |
| First training: train_minutes | |
| First training: total Kaggle run time | |
| First accuracy (top-1 on test.txt) | |
| Retrain Kaggle run time | |
