import streamlit as st
import torch
import torch.nn as nn
import torch.fft
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# 1. MODEL ARCHITECTURE (Must match your Colab training exactly)
class KarthikForensicNetLight(nn.Module):
    def __init__(self):
        super(KarthikForensicNetLight, self).__init__()
        self.backbone = models.efficientnet_b0()
        old_conv = self.backbone.features[0][0]
        # Modify for 4-channel input (RGB + Frequency)
        self.backbone.features[0][0] = nn.Conv2d(4, old_conv.out_channels, 3, stride=2, padding=1, bias=False)
        num_ftrs = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(num_ftrs, 1))

    def forward(self, x):
        return self.backbone(x).squeeze(1)

# 2. FREQUENCY EXTRACTION LOGIC
def extract_frequency_features(img_tensor):
    # RGB to Grayscale
    gray = 0.2989 * img_tensor[0] + 0.5870 * img_tensor[1] + 0.1140 * img_tensor[2]
    # Compute 2D Fourier Transform
    f_shift = torch.fft.fftshift(torch.fft.fft2(gray))
    mag = 20 * torch.log(torch.abs(f_shift) + 1e-8)
    # Normalize for the model
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag.unsqueeze(0)

@st.cache_resource
def load_model():
    model = KarthikForensicNetLight()
    model.load_state_dict(torch.load('karthik_forensic_model.pth', map_location='cpu'))
    model.eval()
    return model

# 3. STREAMLIT INTERFACE
st.set_page_config(page_title="Karthik Forensic Vision", layout="wide")
st.title("👁️ Karthik's Forensic Vision: AI Detector")
st.markdown("---")
st.write("Upload a photo to detect if it's a **Real Camera Photo** or **AI-Generated (Gemini/DALL-E)**.")

model = load_model()
uploaded_file = st.file_uploader("Upload Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert('RGB')
    
    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img)
    freq_map = extract_frequency_features(img_tensor)
    # Concatenate RGB + Frequency Channel
    input_tensor = torch.cat((img_tensor, freq_map), dim=0).unsqueeze(0)

    # Prediction
    with torch.no_grad():
        logits = model(input_tensor)
        prob = torch.sigmoid(logits).item()
    
    # Explainability: Grad-CAM
    target_layers = [model.backbone.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=input_tensor)[0, :]
    img_res = np.array(img.resize((224, 224))) / 255.0
    viz = show_cam_on_image(img_res, grayscale_cam, use_rgb=True)

    # Layout for results
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(img, use_column_width=True)
        
        if prob > 0.5:
            st.error(f"🚨 **AI-GENERATED** (Confidence: {prob*100:.1f}%)")
        else:
            st.success(f"✅ **REAL CAMERA PHOTO** (Confidence: {(1-prob)*100:.1f}%)")

    with col2:
        st.subheader("Forensic Heatmap")
        st.image(viz, use_column_width=True)
        st.info("Red zones indicate areas where pixel distributions appear 'calculated' rather than 'captured'.")