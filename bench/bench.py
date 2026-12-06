"""One-off Speedup benchmark: one training epoch on 2 GPUs vs 1 GPU, same 128 images per step.

Reuses the exact kaggle/train.py of a pushed commit, so the timed code is the real training code.
All images are read into the page cache first, so both timed epochs read from memory and the
comparison is GPU work only (a cold first read of the mount was 2.5x slower than a cached epoch).
"""
import sys
import time
import urllib.request

import torch
from torch import nn
from torchvision import models

SRC = ('https://raw.githubusercontent.com/NoumanZahid-85/pdc-a2-fa23-bcs-085/'
       'fa964a44281105029731db640850f2b326cff9eb/kaggle/train.py')
urllib.request.urlretrieve(SRC, 'train.py')
sys.path.insert(0, '.')
import train as T  # noqa: E402

gpus = torch.cuda.device_count()
print(f'GPU count: {gpus}', [torch.cuda.get_device_name(i) for i in range(gpus)], flush=True)
if gpus < 2:
    raise SystemExit('benchmark needs 2 GPUs (push with --accelerator NvidiaTeslaT4)')

images, classes_file, train_file, _, _ = T.find_inputs(T.IN)
classes = sorted(classes_file.read_text().split())
idx = {c: i for i, c in enumerate(classes)}
samples = [(images / f'{i}.jpg', idx[i.split('/')[0]]) for i in train_file.read_text().split()]
print(f'train images {len(samples)}  batch per step {T.BATCH}  CPU workers {T.os.cpu_count()}', flush=True)


def one_epoch(n):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(T.DEV)
    net = nn.DataParallel(model, device_ids=list(range(n))) if n > 1 else model
    print(f'--- 1 epoch on {n} GPU(s) ---', flush=True)
    minutes = T.train(net, samples, 1, T.FIRST_LR)
    print(f'{n} GPU(s): {minutes:.2f} min  ({len(samples) / (minutes * 60):.0f} images/s)', flush=True)
    return minutes


T.warm_cache([p for p, _ in samples])
t1 = one_epoch(1)
t2 = one_epoch(2)
print(f'RESULT  1-GPU epoch {t1:.2f} min | 2-GPU epoch {t2:.2f} min | speedup {t1 / t2:.2f}x', flush=True)
