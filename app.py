import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "crop_disease_model.pth"
CLASSES_PATH = ROOT / "models" / "classes.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿", layout="centered")
st.title("🌿 Crop Disease Detection")
st.write("Upload a clear leaf photo to predict its likely disease using a deep-learning model.")
st.info("This is an educational screening tool. Confirm important crop-health decisions with an agricultural expert.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        return None, None
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(classes))
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE).eval()
    return model, classes

model, class_names = load_model()
if model is None:
    st.warning("The trained model is not installed yet. Follow the README: add the dataset, then run `python train.py`.")
    st.stop()

uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    x = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)[0]
        scores, indices = torch.topk(probabilities, k=min(3, len(class_names)))
    best_class = class_names[indices[0].item()]
    confidence = scores[0].item() * 100
    st.subheader("Prediction")
    st.success(f"{best_class.replace('___', ' — ').replace('_', ' ')}")
    st.metric("Model confidence", f"{confidence:.1f}%")
    if confidence < 60:
        st.warning("Confidence is low. Try a sharper photo with one leaf filling most of the frame.")
    st.subheader("Top predictions")
    for score, idx in zip(scores.tolist(), indices.tolist()):
        st.write(f"**{class_names[idx].replace('___', ' — ').replace('_', ' ')}** — {score*100:.1f}%")
