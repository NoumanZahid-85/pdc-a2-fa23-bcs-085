# Layers go from least to most often changed, so a Jenkins retrain rebuilds and pushes only the last one (the model).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# 1. Dependencies (~90% of the image, almost never change). --no-compile skips ~160 MB of .pyc files
#    (Python compiles in memory at start instead, a few seconds once per deploy). The same RUN deletes the
#    C++ headers and static libs torch ships only for building extensions, so they never reach a layer.
COPY app/requirements.txt .
RUN pip install --no-compile -r requirements.txt \
 && rm -rf /usr/local/lib/python3.11/site-packages/torch/include \
           /usr/local/lib/python3.11/site-packages/torch/share \
           /usr/local/lib/python3.11/site-packages/torch/lib/*.a

# 2. App code (changes rarely).
COPY app/app.py .

# 3. Model + metrics (changes on every deployed retrain). Written by Kaggle, downloaded to out/ by Jenkins.
COPY out/model.pt out/metrics.json ./

# nobody has no home folder; gunicorn writes its control socket under $HOME.
ENV HOME=/tmp
USER nobody
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "2", "--timeout", "120", "app:app"]
