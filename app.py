import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from utils import load_model, preprocess_image

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Fingerprint Blood Group Prediction",
    page_icon="🩸",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

.main-title{
    font-size:42px;
    font-weight:bold;
    color:#B71C1C;
}

.result{
    background:#F8F9FA;
    padding:20px;
    border-radius:12px;
    border:1px solid #DDD;
}

.small{
    font-size:15px;
    color:gray;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------
st.markdown('<p class="main-title">🩸 Fingerprint Blood Group Prediction</p>',
            unsafe_allow_html=True)

st.write(
    "Upload a fingerprint image to predict the blood group using a "
    "ConvNeXt-Tiny deep learning model."
)

st.divider()

# -----------------------------
# CLASS NAMES
# -----------------------------
CLASS_NAMES = [
    "A+",
    "A-",
    "AB+",
    "AB-",
    "B+",
    "B-",
    "O+",
    "O-"
]

blood_info = {
    "A+": "Can donate to A+ and AB+",
    "A-": "Can donate to A+, A-, AB+, AB-",
    "AB+": "Universal Plasma Recipient",
    "AB-": "Rare blood group",
    "B+": "Can donate to B+ and AB+",
    "B-": "Can donate to all B and AB groups",
    "O+": "Most common blood group",
    "O-": "Universal Blood Donor"
}

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def get_model():
    return load_model("best_convnext_tiny.pth")

model = get_model()

# -----------------------------
# UPLOAD IMAGE
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Fingerprint",
    type=["bmp","png","jpg","jpeg"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1,1])

    with col1:

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with col2:

        st.subheader("Prediction")

        input_tensor = preprocess_image(image)

        with torch.no_grad():

            outputs = model(input_tensor)

            probs = F.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs,1)

        predicted = CLASS_NAMES[pred.item()]
        confidence = confidence.item()*100

        st.success(f"Predicted Blood Group : {predicted}")

        st.progress(confidence/100)

        st.write(f"### Confidence : {confidence:.2f}%")

        st.info(blood_info[predicted])

        st.subheader("Top 3 Predictions")

        top_probs, top_classes = torch.topk(probs,3)

        for i in range(3):

            cls = CLASS_NAMES[top_classes[0][i]]

            prob = top_probs[0][i].item()*100

            st.write(f"**{cls}**")

            st.progress(prob/100)

            st.write(f"{prob:.2f}%")

st.divider()

with st.expander("ℹ About this Project"):

    st.write("""
This application predicts the blood group from a fingerprint image using
a **ConvNeXt-Tiny** deep learning model trained on fingerprint images.

### Features

- Upload fingerprint images
- Predict blood group
- Confidence score
- Top-3 predictions
- Streamlit interface

Model:
- ConvNeXt-Tiny
- PyTorch
- Transfer Learning
""")

st.caption("Developed by Varshith | ConvNeXt-Tiny | PyTorch | Streamlit")