# app_streamlit.py
import io, json
from pathlib import Path
import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

# ===== Config =====
IMG_SIZE = 224          # pon 192 si tu modelo fue entrenado a 192
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).parent
EXP = ROOT / "export"
TS_PATH = EXP / "mobilenet_garbage.torchscript.pt"
PT_PATH = EXP / "mobilenet_garbage.pth"   # opcional (fallback)
CLASSES_PATH = EXP / "classes.json"

st.set_page_config(page_title="Clasificador de Residuos", page_icon="♻️", layout="centered")
st.title("♻️ Clasificador de Residuos")

# ===== Cargar clases =====
CLASSES = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
# Renombrar clase "clothes" a "Vestimenta"
CLASSES = ["Vestimenta" if c.lower() == "clothes" else c for c in CLASSES]

# ===== Preprocess =====
preprocess = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

@st.cache_resource(show_spinner=True)
def load_model():
    # 1) Preferir TorchScript
    if TS_PATH.exists():
        m = torch.jit.load(str(TS_PATH), map_location=DEVICE).eval()
        return m
    # 2) Fallback: cargar state_dict
    from torchvision.models import mobilenet_v3_small
    import torch.nn as nn
    m = mobilenet_v3_small(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    if PT_PATH.exists():
        sd = torch.load(PT_PATH, map_location="cpu")
        m.load_state_dict(sd, strict=False)
    return m.to(DEVICE).eval()

model = load_model()

def predict_image(img: Image.Image):
    img = img.convert("RGB")
    x = preprocess(img).unsqueeze(0).to(DEVICE, non_blocking=True)
    with torch.no_grad():
        y = model(x)
        probs = F.softmax(y, dim=1)[0].detach().cpu()
    idx = int(probs.argmax())
    clase = CLASSES[idx]

    # Traducciones extra
    if clase.lower() == "plastic":
        clase = "Plástico"
    elif clase.lower() == "metal":
        clase = "Metal"

    return clase

# ===== UI: cámara directa y predicción automática =====
st.markdown("Apunta la cámara al residuo y toma la foto. La predicción aparecerá automáticamente.")
cam = st.camera_input("Tomar foto", key="cam", label_visibility="collapsed")

if cam is not None:
    img = Image.open(io.BytesIO(cam.read()))
    st.image(img, caption="Foto tomada", use_container_width=True)
    with st.spinner("Clasificando..."):
        clase = predict_image(img)
    st.success(f"**{clase}**")
else:
    st.info("Esperando una foto de la cámara…")
