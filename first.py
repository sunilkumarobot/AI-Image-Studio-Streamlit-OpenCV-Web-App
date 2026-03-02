import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
import base64

# Page config
st.set_page_config(page_title="AI Image Studio", layout="wide")

st.title("Image Studio")
st.write("Upload an image and apply AI-powered effects using OpenCV")

# Sidebar
st.sidebar.header("🎛 Effects Panel")

effect = st.sidebar.selectbox(
    "Choose Effect",
    ["Original", "Grayscale", "Blur", "Canny Edge", "Cartoon"]
)

brightness = st.sidebar.slider("Brightness", -100, 100, 0)

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

# Download function
def download_link(img, filename):
    buffered = BytesIO()
    img.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    href = f'<a href="data:file/jpg;base64,{img_str}" download="{filename}">📥 Download Image</a>'
    return href

if uploaded_file is not None:

    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    image = original_image.copy()

    # Apply brightness
    image = cv2.convertScaleAbs(image, alpha=1, beta=brightness)

    # Effects
    if effect == "Grayscale":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    elif effect == "Blur":
        image = cv2.GaussianBlur(image, (15, 15), 0)

    elif effect == "Canny Edge":
        image = cv2.Canny(image, 100, 200)

    elif effect == "Cartoon":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        edges = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            9,
            9
        )

        color = cv2.bilateralFilter(image, 15, 300, 300)

        image = cv2.bitwise_and(color, color, mask=edges)

    # Layout
    col1, col2 = st.columns(2)

    col1.image(original_image, channels="BGR")
    col1.subheader("Original Image")

    if len(image.shape) == 2:
        col2.image(image, channels="GRAY")
    else:
        col2.image(image, channels="BGR")

    col2.subheader(effect)

    # Convert for download
    if len(image.shape) == 2:
        output_pil = Image.fromarray(image)
    else:
        output_pil = Image.fromarray(image[:, :, ::-1])

    st.markdown(download_link(output_pil, "processed_image.jpg"),
                unsafe_allow_html=True)