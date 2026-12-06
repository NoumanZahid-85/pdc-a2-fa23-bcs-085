# pdc-a2-fa23-bcs-085

Food-101 image classifier. A ResNet-50 is trained on two GPUs on Kaggle, served from a Docker container on AWS EC2, and retrained and redeployed by Jenkins every time a new data batch is pushed to this repository.

CSC334 Parallel and Distributed Computing, Assignment 2, Fall 2026. Nouman Zahid (FA23-BCS-085).

| | |
|---|---|
| Web app | http://3.105.206.229:8000 |
| Jenkins job | http://3.105.206.229:8080/job/fa23-bcs-085-food101/ |
| Docker Hub image | [`noumandockeruser65/fa23-bcs-085-food101`](https://hub.docker.com/r/noumandockeruser65/fa23-bcs-085-food101) |
| GitHub repo | https://github.com/NoumanZahid-85/pdc-a2-fa23-bcs-085 |

---

## Architecture

![Pipeline](docs/architecture.png)

1. A batch file `data/batch_XX.csv` (columns `image_id,label`) is pushed to `main`.
2. The GitHub webhook starts the Jenkins job on the EC2 VM.
3. Jenkins uploads the batch as a new version of a private Kaggle dataset and starts the training kernel on 2 × T4 GPUs.
4. The kernel retrains the saved model (5 epochs on the batch + 30,000 random `train.txt` images), tests it on `test.txt` and returns `model.pt` and `metrics.json`.
5. Only if the new accuracy is higher than `GET /accuracy` of the running app: the image is built and pushed as `:latest` and `:build-N`.
6. The container is replaced with the new image. Otherwise the build prints `model rejected` and the served model stays.
7. Anyone can test the app: `GET /accuracy`, `POST /predict`.

---

## Results

| Measure | Value |
|---|---|
| First training: 16 epochs on 70,700 images (`train_minutes`) | 63.2 min |
| First training: whole Kaggle run (image cache + training + test) | 75.9 min |
| First model, top-1 accuracy on 20,200 `test.txt` images | **0.8434** |
| Retrain on Kaggle: 5 epochs on 31,000 images, whole run | 10.2 to 11.1 min |
| Whole Jenkins build, push to deployed container | 13 to 14 min |
| One epoch on 1 GPU / on 2 GPUs (DataParallel, 128 images per step) | 5.50 min / 4.33 min |
| Speedup, 1 GPU to 2 GPUs | **1.27x** |

Two GPUs gave 1.27x, not 2x. The Kaggle machine has 4 CPU cores, and they decode the JPEGs for both GPUs, which caps input at about 300 images per second. DataParallel also copies the model and splits the batch on every step.

**End-to-end tests (all through the GitHub webhook)**

| Build | Pushed | Result |
|---|---|---|
| #1 | no batch | stops after step 1, SUCCESS |
| #2 | `data/batch_00.csv` | 0.8438 > 0.8434, `model deployed` as `build-2` |
| #3 | `data/batch_00b.csv` | 0.8450 > 0.8438, `model deployed` as `build-3` |

The reject path (`model rejected`) and the error paths were tested on the VM with fake `kaggle`, `docker` and `curl` commands (7 cases). Self-test batches are named `batch_00*`; `batch_01` is left for the grader.

---

## Screenshots

| | |
|---|---|
| ![First training](docs/first_run_log.png) First training: GPU count 2, 16 epochs, accuracy 0.8434 | ![Benchmark](docs/bench_log.png) Benchmark: one epoch on 1 GPU, then on 2 GPUs |
| ![Retrain](docs/retrain_log.png) Retrain of build #3 on Kaggle | ![Jenkins console](docs/jenkins_console.png) End of the build #3 console: `model deployed` |
| ![Jenkins SCM](docs/jenkins_scm.png) Jenkins job: Git SCM, branch `*/main` | ![Jenkins shell](docs/jenkins_shell.png) Jenkins job: Execute shell step |
| ![Docker Hub](docs/dockerhub_tags.png) Docker Hub tags: `latest`, `build-3`, `build-2`, `build-0` | ![App](docs/app_curl.png) `GET /accuracy` and `POST /predict` from a PC |

---

## Repository layout

| Path | Purpose |
|---|---|
| `config/FA23-BCS-085.json`, `split.py` | Personal split config and the split script from Appendix A |
| `train.txt`, `test.txt` | Output of `split.py`: 70,700 / 20,200 image IDs (e.g. `apple_pie/1005649`) |
| `data/` | Pushed batches `batch_XX.csv` (`image_id,label`) |
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | Training kernel: first run when no `model.pt` exists, retrain otherwise |
| `bench/` | One-off kernel: one epoch on 1 GPU vs 2 GPUs |
| `app/` | Flask app served by gunicorn on port 8000 |
| `Dockerfile` | Serving image |
| `jenkins/build.sh` | Copy of the Jenkins "Execute shell" script |
| `docs/` | Architecture diagram and screenshots |

No images or model files are stored here. Images stay on Kaggle; the model lives in the private checkpoint dataset and in the Docker image.

---

## Components

**Training (`kaggle/train.py`).** ImageNet-pretrained ResNet-50, `torch.nn.DataParallel` over both T4s, mixed precision, cosine learning rate. Before training, every needed image is read once with 64 threads, so epochs read from memory and not from the slow Kaggle mount. Writes `model.pt` and `metrics.json` (`accuracy`, `model_version`, `trained_on_batch`, `gpus`, `train_minutes`, `student_id`). A retrain keeps `gpus` and `train_minutes` of the first run.

**Web app (`app/app.py`).** Loads the model once. `GET /accuracy` returns `metrics.json`. `POST /predict` takes the form field `image` and returns `label` and `confidence`. Uses the same test transform as training. On 200 random test images the live app scored 0.815 against the reported 0.8438.

```
curl http://3.105.206.229:8000/accuracy
curl -F "image=@apple_pie.jpg" http://3.105.206.229:8000/predict
```

**Docker image.** Layers go from least to most often changed: dependencies, app code, then `model.pt` + `metrics.json`. A retrain rebuilds and pushes only the last layer (about 90 MB). CPU-only PyTorch, no `.pyc` files, torch headers removed, runs as `nobody`. 357 MB compressed.

**Jenkins (`jenkins/build.sh`).** Freestyle job with Git SCM and the GitHub hook trigger. The Kaggle token and Docker Hub login come from Jenkins Credentials. Steps: find a new batch in the last commit, upload it, push the Kaggle kernel, wait for it (40 min timeout), download the output, compare accuracy, deploy or reject. Anonymous read access is on, so the job and its logs are public.

**Infrastructure.** One EC2 VM (2 vCPU, 8 GB RAM, Ubuntu, Elastic IP 3.105.206.229) runs Jenkins (port 8080) and the app container (port 8000, `--restart always`). Kaggle resources: source dataset `dansbecker/food-101`, private datasets `noumanzahid85/fa23-bcs-085-batch` and `noumanzahid85/fa23-bcs-085-checkpoint`, private kernel `noumanzahid85/fa23-bcs-085-train`.
