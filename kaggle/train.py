"""Food-101 ResNet-50 on Kaggle T4 x2.

No model.pt in the checkpoint dataset -> first run: ImageNet-pretrained, all of train.txt.
model.pt present -> retrain: 5 epochs on the batch CSV rows + 30,000 random train.txt images.
Writes /kaggle/working/model.pt and /kaggle/working/metrics.json.
"""
import csv
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

IN = Path(os.environ.get('KAGGLE_INPUT', '/kaggle/input'))  # env overrides only for the local dry run
OUT = Path(os.environ.get('KAGGLE_OUT', '/kaggle/working'))
FIRST_EPOCHS = int(os.environ.get('FIRST_EPOCHS', 16))
RETRAIN_EPOCHS, RETRAIN_SAMPLE = 5, 30000
FIRST_LR, RETRAIN_LR = 0.01, 0.001
BATCH = 128
STUDENT_ID = 'FA23-BCS-085'

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
# The app must use exactly this transform, or /predict accuracy drifts from metrics.json.
TEST_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

CUDA = torch.cuda.is_available()
DEV = torch.device('cuda' if CUDA else 'cpu')


def find_inputs(root):
    """Walk the dataset mounts once (skipping the 101k images) and return the files we need."""
    files = []
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x != 'images']
        files += [Path(d, n) for n in names]

    def one(hits, what):
        if len(hits) != 1:
            raise SystemExit(f'expected exactly one {what}, found {[str(h) for h in hits]}')
        return hits[0]

    classes = one([f for f in files if f.name == 'classes.txt' and f.parent.name == 'meta'], 'meta/classes.txt')
    food = classes.parent.parent
    # Food-101 also ships meta/train.txt and meta/test.txt (the official split): ours are the ones outside it.
    train = one([f for f in files if f.name == 'train.txt' and food not in f.parents], 'train.txt')
    test = one([f for f in files if f.name == 'test.txt' and food not in f.parents], 'test.txt')
    csvs = [f for f in files if f.suffix == '.csv' and food not in f.parents]
    return food / 'images', classes, train, test, csvs


def read_batch(path, idx, images):
    """Batch rows (image_id,label). Class always comes from the label column. Bad rows are skipped, not fatal."""
    rows, skipped = [], 0
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            image_id = (r.get('image_id') or '').strip().removesuffix('.jpg')
            label = (r.get('label') or '').strip()
            p = images / f'{image_id}.jpg'
            if label in idx and image_id and p.is_file():
                rows.append((p, idx[label]))
            else:
                skipped += 1
                print(f'skip row: image_id={image_id!r} label={label!r}')
    print(f'batch {path.name}: {len(rows)} rows used, {skipped} skipped', flush=True)
    if not rows:
        raise SystemExit(f'{path.name} has no usable rows')
    return rows


def warm_cache(paths):
    """Read every image once with many threads, so all epochs and the evaluation read from the page cache.
    Bench: a cold first read of the dataset mount gave 100 images/s, a cached epoch 247 images/s."""
    t = time.time()
    with ThreadPoolExecutor(64) as ex:
        size = sum(ex.map(lambda p: len(p.read_bytes()), paths))
    print(f'cache warm-up: {len(paths)} images, {size / 1e9:.2f} GB, {(time.time() - t) / 60:.2f} min', flush=True)


class Images(torch.utils.data.Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(path) as im:
            return self.tf(im.convert('RGB')), y


def loader(samples, tf, shuffle):
    return torch.utils.data.DataLoader(Images(samples, tf), batch_size=BATCH, shuffle=shuffle,
                                       num_workers=os.cpu_count(), pin_memory=CUDA, persistent_workers=True)


def train(net, samples, epochs, lr):
    """Returns training minutes (all epochs, no evaluation)."""
    dl = loader(samples, TRAIN_TF, True)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    scaler = torch.amp.GradScaler(enabled=CUDA)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    net.train()
    start = time.time()
    for ep in range(epochs):
        t, total = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(DEV.type, enabled=CUDA):
                loss = loss_fn(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f'epoch {ep + 1}/{epochs}  loss {total / len(dl):.4f}  epoch_time {(time.time() - t) / 60:.2f} min', flush=True)
    return (time.time() - start) / 60


@torch.no_grad()
def evaluate(net, samples):
    """Top-1 accuracy, fraction 0 to 1."""
    net.eval()
    correct = 0
    for x, y in loader(samples, TEST_TF, False):
        with torch.autocast(DEV.type, enabled=CUDA):
            correct += (net(x.to(DEV, non_blocking=True)).argmax(1).cpu() == y).sum().item()
    return correct / len(samples)


def main():
    t0 = time.time()
    gpus = torch.cuda.device_count()
    print(f'GPU count: {gpus}', [torch.cuda.get_device_name(i) for i in range(gpus)], flush=True)

    images, classes_file, train_file, test_file, csvs = find_inputs(IN)
    classes = sorted(classes_file.read_text().split())
    idx = {c: i for i, c in enumerate(classes)}

    def to_samples(path):
        return [(images / f'{i}.jpg', idx[i.split('/')[0]]) for i in path.read_text().split()]

    train_s, test_s = to_samples(train_file), to_samples(test_file)
    print(f'classes {len(classes)}  train {len(train_s)}  test {len(test_s)}  lists from {train_file.parent}', flush=True)

    ckpt_file = train_file.parent / 'model.pt'
    retrain = ckpt_file.exists()
    model = models.resnet50(weights=None if retrain else models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    if retrain:
        ckpt = torch.load(ckpt_file, map_location='cpu')
        if ckpt['classes'] != classes:
            raise SystemExit('checkpoint class list differs from meta/classes.txt')
        model.load_state_dict(ckpt['state_dict'])
        old = json.loads((train_file.parent / 'metrics.json').read_text())
        if len(csvs) != 1:
            raise SystemExit(f'retrain needs exactly one batch CSV, found {[str(c) for c in csvs]}')
        batch = csvs[0]
        samples = read_batch(batch, idx, images) + random.sample(train_s, min(RETRAIN_SAMPLE, len(train_s)))
        print(f'RETRAIN from checkpoint on {batch.name}: {len(samples)} images, {RETRAIN_EPOCHS} epochs', flush=True)
    else:
        print(f'FIRST RUN from ImageNet weights: {len(train_s)} images, {FIRST_EPOCHS} epochs', flush=True)

    warm_cache([p for p, _ in (samples if retrain else train_s) + test_s])
    model.to(DEV)
    net = nn.DataParallel(model) if gpus > 1 else model
    if retrain:
        minutes = train(net, samples, RETRAIN_EPOCHS, RETRAIN_LR)
        # PDF: gpus and train_minutes describe the first full run, unchanged on every retrain.
        gpus_m, train_minutes, on_batch = old['gpus'], old['train_minutes'], batch.stem
    else:
        minutes = train(net, train_s, FIRST_EPOCHS, FIRST_LR)
        gpus_m, train_minutes, on_batch = gpus, round(minutes, 1), 'none'
    print(f'training time this run: {minutes:.2f} min', flush=True)

    t = time.time()
    acc = evaluate(net, test_s)
    print(f'test top-1 accuracy {acc:.4f}  eval_time {(time.time() - t) / 60:.2f} min', flush=True)

    torch.save({'state_dict': model.state_dict(), 'classes': classes, 'arch': 'resnet50'}, OUT / 'model.pt')
    metrics = {'accuracy': round(acc, 4), 'model_version': 'build-0',  # Jenkins writes build-$BUILD_NUMBER
               'trained_on_batch': on_batch, 'gpus': gpus_m, 'train_minutes': train_minutes,
               'student_id': STUDENT_ID}
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('metrics.json:', json.dumps(metrics))
    print(f'total script time: {(time.time() - t0) / 60:.2f} min', flush=True)


if __name__ == '__main__':
    main()
