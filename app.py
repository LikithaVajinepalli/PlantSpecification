import os
import io
import torch
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import timm

# CONFIG
MODEL_PATH = "leaf_model.pth"
IMG_SIZE = 224

# Flask App
app = Flask(__name__)
CORS(app)

# Load Model
checkpoint = torch.load(MODEL_PATH, map_location="cpu")
label2idx = checkpoint['label2idx']
idx2label = {v: k for k, v in label2idx.items()}

model = timm.create_model('mobilenetv2_100', pretrained=False, num_classes=len(label2idx))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Image Transform
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

@app.route("/")
def home():
    return render_template("index.html")  # serves the frontend

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"})

    try:
        # Process image
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        img = transform(img).unsqueeze(0)

        # Predict
        with torch.no_grad():
            outputs = model(img)
            pred_idx = outputs.argmax(dim=1).item()
            pred_label = idx2label[pred_idx]

        return jsonify({"prediction": pred_label})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
