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
| Web app URL | http://3.105.206.229:8000 |
| GitHub Repo URL | https://github.com/NoumanZahid-85/pdc-a2-fa23-bcs-085 |
| Jenkins Job URL | http://3.105.206.229:8080/job/fa23-bcs-085-food101/ |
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
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | Kaggle training kernel (first run + retrain) | done |
| `app/` | Flask app: `GET /accuracy`, `POST /predict` | done |
| `Dockerfile` | Serving image | done |
| `jenkins/build.sh` | Copy of the Jenkins "Execute shell" script | done |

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
- Public GitHub repo `pdc-a2-fa23-bcs-085` created on github.com, first commit pushed to `main`.

### 2026-12-06: Kaggle datasets (Phase 3)

- Checkpoint dataset: first version holds only `train.txt` and `test.txt`. No `model.pt` yet, so `train.py` will do the first (full) training run.
- Batch dataset: first version holds a `README.txt` placeholder. Jenkins uploads each new batch as a new version.

### 2026-12-06: Training kernel (Phase 4)

- `kaggle/train.py` handles both cases:
  - No `model.pt` in the checkpoint dataset: first run. ImageNet-pretrained ResNet-50, all of `train.txt`, 16 epochs.
  - `model.pt` present: retrain. 5 epochs on the batch CSV rows (class from the `label` column) + 30,000 random `train.txt` images, lower learning rate. `gpus` and `train_minutes` are copied from the first run.
- Both cases evaluate top-1 accuracy on `test.txt` and write `model.pt` + `metrics.json` to `/kaggle/working/`.
- Multi-GPU: `torch.nn.DataParallel` over both T4s, mixed precision (AMP). The GPU count is printed at the top of the log.
- Dataset mounts are found by searching `/kaggle/input`, not hard-coded. Food-101's own `meta/train.txt` is ignored. Our split lists come from the checkpoint dataset.
- Test transform (Resize 256, CenterCrop 224, ImageNet normalize) is the same one the web app uses.
- `kaggle/kernel-metadata.json`: private script kernel `noumanzahid85/fa23-bcs-085-train`, GPU + internet on, sources = Food-101 + batch dataset + checkpoint dataset.
- Checked with a local CPU dry run on fake data: first run, retrain, bad batch rows skipped, two batch files rejected.

### 2026-12-06: Benchmark and first training (Phase 5)

- First benchmark (`bench/`, 2 GPUs first, then 1 GPU) gave 2-GPU 11.74 min vs 1-GPU 4.76 min. The 2-GPU epoch was the first to read the images, and a cold read of the Kaggle dataset mount is slow (~100 images/s vs 247 images/s from cache). That result measures the disk, not the GPUs, so it is not used.
- Fix: `train.py` now reads every needed image once with 64 threads before training (page cache warm-up), so every epoch reads from memory. The benchmark now warms the cache first, then times 1 GPU, then 2 GPUs.
- First training run (`kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4`): GPU count 2 (Tesla T4 x2), 16 epochs, top-1 accuracy **0.8434** on `test.txt`, `train_minutes` 63.2.
- Checkpoint dataset version 2 uploaded: `model.pt`, `metrics.json`, `train.txt`, `test.txt`. From now on `train.py` takes the retrain path.
- Fair benchmark (kernel `fa23-bcs-085-bench2`, cache warmed first, same 128 images per step): 1 GPU 5.50 min per epoch, 2 GPUs 4.33 min per epoch, **speedup 1.27x**. Not 2x because the 4 CPU cores of the Kaggle machine decode the JPEGs and can feed only about 300 images/s, and `DataParallel` copies the model and the batch to both GPUs every step.
- Windows note: `kaggle datasets version -p <folder>` failed on a path bug in the CLI upload cache. Running it from inside the folder with `-p .` works.

### 2026-12-06: Web app and Docker image (Phase 6)

- `app/app.py` (Flask, served by gunicorn on port 8000): loads `model.pt` once at startup. `GET /accuracy` returns `metrics.json` unchanged. `POST /predict` takes the multipart field `image` and returns `label` and `confidence` (softmax, 0 to 1). Missing or unreadable files get a 400 with a short error.
- Same test transform as training (Resize 256, CenterCrop 224, ImageNet normalize).
- `Dockerfile` layers, from least to most often changed: dependencies, app code, then `model.pt` + `metrics.json` last. A retrain only changes the last layer, so Jenkins rebuilds in seconds and pushes about 90 MB.
- Smaller image: CPU-only torch wheel (no CUDA), no `.pyc` files, torch C++ headers removed in the same layer, `.dockerignore` sends only the 4 needed files.
- Checks: image 375 MB compressed on Docker Hub, container uses about 460 MB RAM, ready 19 s after start. 200 random `test.txt` images sent to `/predict`: 0.830 correct vs 0.8434 reported (gap 1.3 points, limit 8).
- Pushed `noumandockeruser65/fa23-bcs-085-food101:latest` and `:build-0` (same digest). Repo is public.

### 2026-12-06: AWS VM (Phase 7)

- EC2 instance (2 vCPU, 7.6 GB RAM, Ubuntu 26.04, 30 GB gp3) with Elastic IP **3.105.206.229**, so the address never changes after a stop/start.
- Security group: 22 (SSH, owner's IP only), 8080 (Jenkins, open for the GitHub webhook and read-only viewing), 8000 (web app, open).
- One setup script: 4 GB swap, Docker, Java 21, Jenkins LTS, Kaggle CLI (own venv, on every user's PATH), `jenkins` user in the `docker` group.
- App started with `docker run -d --restart always --name food101 -p 8000:8000 noumandockeruser65/fa23-bcs-085-food101:latest`. Jenkins and the container both start again by themselves after a VM restart.
- Checked from outside: `/accuracy` returns the 6 keys, `/predict` labels a sample image `apple_pie`, Jenkins answers on port 8080.
- Small fix found here: gunicorn 27 logged an error because the `nobody` user has no home folder. The Dockerfile now sets `HOME=/tmp`, and the image was rebuilt and pushed (`latest` and `build-0`).

### 2026-12-07: Jenkins job and end-to-end tests (Phases 8 and 9)

- Freestyle job `fa23-bcs-085-food101`: Git SCM (`*/main`), GitHub hook trigger, Kaggle and Docker Hub tokens from Jenkins Credentials, the script in `jenkins/build.sh` as the Execute shell step. Anonymous read access is on.
- The script was first tested on the VM with fake `kaggle`, `docker` and `curl` commands: no batch, deploy, app down, equal accuracy, lower accuracy, Kaggle error, wrong output. All behaved correctly.
- Build #1 (manual, no batch): stops after step 1, SUCCESS.
- Build #2 (webhook, `data/batch_00.csv`, 1,000 rows from `train.txt`): retrain 11.1 min on Kaggle, accuracy 0.8438 > 0.8434, `model deployed` as `build-2`. Whole build 14.0 min.
- Build #3 (webhook, `data/batch_00b.csv`): retrain 10.2 min, accuracy 0.8450 > 0.8438, `model deployed` as `build-3`. Whole build 13.0 min.
- After each deploy: new `:build-N` and `:latest` on Docker Hub, the container runs the new tag, `/accuracy` shows the new `model_version` and `trained_on_batch`, and `gpus` / `train_minutes` stay at 2 / 63.2.
- Self-test batches are named `batch_00*`, never `batch_01` (reserved for the grader).

---

## Results (filled in later)

| Measure | Value |
|---|---|
| 1-GPU epoch time | 5.50 min (214 images/s) |
| 2-GPU epoch time | 4.33 min (272 images/s) |
| Speedup | 1.27x |
| First training: train_minutes | 63.2 min (16 epochs, ~3.95 min per epoch on 2 GPUs) |
| First training: total Kaggle run time | 75.9 min script time (11.6 min image cache warm-up + 63.2 min training + 1.1 min test evaluation) |
| First accuracy (top-1 on test.txt) | 0.8434 |
| Retrain Kaggle run time | 10.2 to 11.1 min (5 epochs on 31,000 images + test evaluation) |
