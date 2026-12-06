<div align="center">

# Food-101 Classifier

**Multi-GPU training on Kaggle · Docker serving on AWS EC2 · automatic retraining with Jenkins**

![Python](https://img.shields.io/badge/Python-3.11-1E3550?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--50-1E3550?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-2%C3%97%20T4%20GPU-1E3550?logo=kaggle&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-357%20MB-1E3550?logo=docker&logoColor=white)
![Jenkins](https://img.shields.io/badge/Jenkins-CI%2FCD-1E3550?logo=jenkins&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-EC2-1E3550?logo=amazonwebservices&logoColor=white)

[Web app](http://3.105.206.229:8000/accuracy) · [Jenkins job](http://3.105.206.229:8080/job/fa23-bcs-085-food101/) · [Docker Hub](https://hub.docker.com/r/noumandockeruser65/fa23-bcs-085-food101)

CSC334 Parallel and Distributed Computing · Assignment 2 · Fall 2026

</div>

---

## Overview

A ResNet-50 classifies photos into the 101 Food-101 classes. It is trained on two GPUs on Kaggle and served by a Flask app in a Docker container on AWS EC2. When a new data batch is pushed to this repository, Jenkins retrains the model on Kaggle and deploys it, but only if it is more accurate than the one already running.

| | |
|---|---|
| Accuracy (top-1, 20,200 test images) | **0.8434** first model → **0.8450** after two retrains |
| Speedup, 1 GPU → 2 GPUs | **1.27x** (5.50 → 4.33 min per epoch) |
| Retrain on Kaggle | about **10 min**, whole Jenkins build about **13 min** |

## Architecture

![Pipeline](docs/architecture.png)

| Step | What happens |
|:---:|---|
| 1 | A batch file `data/batch_XX.csv` (`image_id,label`) is pushed to `main`. |
| 2 | The GitHub webhook starts the Jenkins job on the EC2 VM. |
| 3 | Jenkins uploads the batch to a private Kaggle dataset and starts the training kernel on 2 × T4 GPUs. |
| 4 | The kernel retrains the saved model (5 epochs on the batch + 30,000 random `train.txt` images) and returns `model.pt` and `metrics.json`. |
| 5 | If the new accuracy beats `GET /accuracy` of the running app, the image is pushed as `:latest` and `:build-N`. |
| 6 | The container is replaced with the new image. Otherwise the build prints `model rejected` and nothing changes. |
| 7 | Anyone can test the app with `GET /accuracy` and `POST /predict`. |

## Try it

```bash
curl http://3.105.206.229:8000/accuracy
curl -F "image=@pizza.jpg" http://3.105.206.229:8000/predict
```

```text
{"accuracy": 0.845, "model_version": "build-3", "trained_on_batch": "batch_00b", "gpus": 2, "train_minutes": 63.2, "student_id": "FA23-BCS-085"}
{"label": "pizza", "confidence": 0.9059}
```

## Results

| Measurement (Kaggle, GPU T4 x2) | Time |
|---|---:|
| First training, 16 epochs on 70,700 images (`train_minutes`) | 63.2 min |
| First training, whole Kaggle run | 75.9 min |
| Retrain, 5 epochs on 31,000 images, whole Kaggle run | 10.2 min |
| One epoch on 1 GPU | 5.50 min |
| One epoch on 2 GPUs (DataParallel) | 4.33 min |

Two GPUs gave 1.27x, not 2x. The 4 CPU cores of the Kaggle machine decode the JPEGs for both GPUs and cap the input at about 300 images per second, and DataParallel copies the model and splits every batch.

**End-to-end tests** (all started by the GitHub webhook):

| Build | Pushed | Result |
|:---:|---|---|
| #1 | no batch | stops after step 1 |
| #2 | `data/batch_00.csv` | 0.8438 > 0.8434 → deployed as `build-2` |
| #3 | `data/batch_00b.csv` | 0.8450 > 0.8438 → deployed as `build-3` |

The reject and error paths were tested with fake `kaggle`, `docker` and `curl` commands on the VM (7 cases).

## Screenshots

| | |
|:---:|:---:|
| ![First training](docs/first_run_log.png) | ![Benchmark](docs/bench_log.png) |
| First training: 2 GPUs, 16 epochs, accuracy 0.8434 | Benchmark: one epoch on 1 GPU, then 2 GPUs |
| ![Retrain](docs/retrain_log.png) | ![Jenkins console](docs/jenkins_console.png) |
| Retrain of build #3 on Kaggle | End of the build #3 console in Jenkins |
| ![Jenkins SCM](docs/jenkins_scm.png) | ![Jenkins shell](docs/jenkins_shell.png) |
| Jenkins: Git SCM, branch `*/main` | Jenkins: Execute shell build step |
| ![Docker Hub](docs/dockerhub_tags.png) | ![App](docs/app_curl.png) |
| Docker Hub tags | `/accuracy` and `/predict` from a PC |

## How it is built

| Part | Details |
|---|---|
| **Training** · `kaggle/train.py` | ImageNet-pretrained ResNet-50, `DataParallel` over both T4s, mixed precision. Images are read into memory once before training, so epochs do not wait on the slow Kaggle disk. First run: 16 epochs on all of `train.txt`. Retrain: starts from the saved model. |
| **Web app** · `app/app.py` | Flask + gunicorn on port 8000. Loads the model once. Same test transform as training. |
| **Docker image** · `Dockerfile` | Layers from least to most often changed, so a retrain rebuilds and pushes only the model layer (about 90 MB). CPU-only PyTorch, runs as `nobody`. |
| **Jenkins** · `jenkins/build.sh` | Freestyle job, Git SCM + GitHub hook trigger. Tokens come from Jenkins Credentials. Anonymous read access is on. |
| **Infrastructure** | One EC2 VM (2 vCPU, 8 GB, Elastic IP) runs Jenkins and the app. Private Kaggle datasets hold the batch and the model checkpoint. |

## Repository layout

```
config/FA23-BCS-085.json   personal split config
split.py                   split script (Appendix A)
train.txt, test.txt        70,700 / 20,200 image IDs
data/                      pushed batches, batch_XX.csv
kaggle/                    training kernel + kernel-metadata.json
bench/                     1-GPU vs 2-GPU benchmark kernel
app/                       Flask app + requirements
Dockerfile                 serving image
jenkins/build.sh           Jenkins "Execute shell" script
docs/                      diagram and screenshots
```

Images and model files are not stored in git. Images stay on Kaggle; the model lives in the private checkpoint dataset and inside the Docker image.

---

<div align="center">

**Nouman Zahid** · FA23-BCS-085 · COMSATS University Islamabad

Built for CSC334 Parallel and Distributed Computing, Fall 2026, instructor Qasim Malik.

</div>
