# Crop Disease Prediction using Deep Learning

A local web application that classifies plant-leaf images using transfer learning with **MobileNetV3-Small (PyTorch)** and a Streamlit interface.

## Features
- Upload JPG, JPEG, PNG, or WEBP leaf images
- Top-3 predicted classes and confidence scores
- Transfer learning from pretrained MobileNetV3-Small
- Automatic GPU use when CUDA is available; otherwise CPU
- Runs locally on your computer; uploaded photos are not sent to a hosted prediction server

## 1. Requirements
- Windows 10/11, macOS, or Linux
- Python 3.10–3.12 recommended for the smoothest PyTorch setup
- Internet connection for the first dependency install and pretrained weights download
- PlantVillage dataset (instructions below)

You do **not** need to uninstall your existing Python installation. Create a separate virtual environment for this project.

## 2. Open the project
Extract the ZIP, open the `crop_disease_prediction` folder in VS Code, then open Terminal → New Terminal.

## 3. Create a virtual environment

Windows:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

If `py -3.11` is unavailable, install Python 3.11 side-by-side, or try `py -3.12`. Do not remove Python 3.13 just for this project.

## 4. Add the dataset
Download the **PlantVillage** leaf image dataset from a reputable source such as the PlantVillage dataset page on Kaggle. Check the dataset's licence and terms before using it in a public/commercial project.

Arrange the extracted folders like this (folder names are the class labels):
```text
data/
└── PlantVillage/
    ├── Apple___Apple_scab/
    │   ├── image1.jpg
    │   └── ...
    ├── Apple___Black_rot/
    ├── Tomato___Early_blight/
    ├── Tomato___healthy/
    └── ...
```
The class folders should be directly inside `data/PlantVillage/`. If extraction creates an extra nested folder, move the class folders up one level.

## 5. Train the model
```powershell
python train.py
```
The script splits the images into training and validation sets, fine-tunes MobileNetV3-Small, and saves the best model plus class labels in `models/`.

The first training run downloads pretrained model weights. Training time depends on your CPU/GPU and dataset size. The starter configuration uses 10 epochs; you can increase `EPOCHS` in `train.py` after confirming the pipeline works.

## 6. Run the website
```powershell
streamlit run app.py
```
Streamlit will print a local address, usually `http://localhost:8501`. Open it in your browser.

## Project structure
```text
crop_disease_prediction/
├── app.py                 # Streamlit prediction website
├── train.py               # Model training pipeline
├── requirements.txt
├── README.md
├── data/PlantVillage/     # Put class folders here
└── models/                # Trained model is saved here
```

## Important limitations
- The ZIP contains the complete training and application code, but **not a pretrained crop model or the dataset**. You must add the dataset and run training once before predictions are enabled.
- Validation accuracy is not the same as real-world field accuracy. PlantVillage images often have clean backgrounds; field photos may perform worse.
- The model predicts only classes present in the training dataset. It may give a confident but incorrect answer for an unfamiliar crop, poor-quality photo, or non-leaf image.
- Treat predictions as a preliminary aid, not a pesticide or treatment prescription. Confirm with a local agricultural expert.

## Suggested improvements for a strong college project
1. Add a confusion matrix, precision, recall, F1-score, and per-class report.
2. Test on real field images not used during training.
3. Add Grad-CAM visual explanations.
4. Add a crop/disease information page with verified agricultural references.
5. Compare MobileNetV3 with ResNet50 or EfficientNet and report model size and inference time.
