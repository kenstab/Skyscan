import io
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

app = Flask(__name__)

# ==========================================
# 1. SETUP PERANGKAT & PRE-PROCESSING
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CloudPreProcess:
    def __call__(self, img):
        img_np = np.array(img)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        img_thresh = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(img_thresh)

data_transforms = transforms.Compose([
    CloudPreProcess(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 2. LOAD MODEL (Default: MobileNetV2)
# ==========================================
MODEL_PATH = 'model_mobilenetv22_awan.pth'

model = models.mobilenet_v2(pretrained=False)

# KITA KEMBALIKAN KE STRUKTUR ASLI ANDA (Ini yang benar!)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2), 
    nn.Linear(1280, 512), 
    nn.ReLU(), 
    nn.Dropout(0.4), 
    nn.Linear(512, 2)
)

if os.path.exists(MODEL_PATH):
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        print("✅ [SERVER]: Bobot Model berhasil dimuat ke memori!")
    except Exception as e:
        print(f"❌ [ERROR LOAD MODEL]: Arsitektur tidak cocok! Detail: {e}")
else:
    print(f"❌ [CRITICAL ERROR]: File {MODEL_PATH} tidak ditemukan di folder ini!")
    
# ==========================================
# 3. ROUTING WEBSERVER
# ==========================================
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar yang dikirim'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'File gambar belum dipilih'}), 400

    try:
        # Membaca file gambar yang diupload user
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        tensor = data_transforms(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)

        # Daftar kelas urut abjad Google Drive: [0: 'cloud', 1: 'not_cloud']
        classes = ['cloud', 'not_cloud']
        nama_folder = classes[predicted_class.item()]
        
        # Logika Anti-Kebalik JEY
        status = "Tidak Berawan" if "not" in nama_folder else "Berawan"
        persentase = confidence.item() * 100

        return jsonify({
            'status': status,
            'confidence': f"{persentase:.2f}%",
            'raw_target': nama_folder
        })

    except Exception as e:
        return jsonify({'error': f'Gagal memproses gambar: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)