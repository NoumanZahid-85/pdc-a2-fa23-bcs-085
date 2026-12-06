"""Food-101 web app. GET /accuracy -> metrics.json as is. POST /predict (multipart field "image") -> label + confidence."""
import json
from pathlib import Path

import torch
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

HERE = Path(__file__).parent
METRICS = json.loads((HERE / 'metrics.json').read_text())

# Model is loaded once at startup, not per request.
ckpt = torch.load(HERE / 'model.pt', map_location='cpu')
CLASSES = ckpt['classes']
model = models.resnet50(num_classes=len(CLASSES))
model.load_state_dict(ckpt['state_dict'])
model.eval()

# Exactly the TEST_TF of kaggle/train.py, so /predict matches the accuracy in metrics.json.
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = Flask(__name__)
app.json.sort_keys = False  # keep metrics.json key order
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # reject uploads over 20 MB


@app.get('/accuracy')
def accuracy():
    return jsonify(METRICS)


@app.post('/predict')
def predict():
    f = request.files.get('image')
    if f is None:
        return jsonify(error='send the image as multipart file field "image"'), 400
    try:
        img = Image.open(f.stream).convert('RGB')
    except (UnidentifiedImageError, OSError):
        return jsonify(error='file is not a readable image'), 400
    with torch.inference_mode():
        conf, i = model(TF(img).unsqueeze(0)).softmax(1)[0].max(0)
    return jsonify(label=CLASSES[i], confidence=round(conf.item(), 4))
