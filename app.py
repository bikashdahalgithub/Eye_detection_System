import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Eye Detection System",
    page_icon="",
    layout="centered"
)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("eye_detection_model.keras")
    return model

model = load_model()

# =========================================================
# TITLE
# =========================================================
st.title(" Open / Closed Eye Detection")
st.write(
    "Upload an eye image to detect whether the eye is OPEN or CLOSED."
)

# =========================================================
# FILE UPLOADER
# =========================================================
uploaded_file = st.file_uploader(
    "Upload Eye Image",
    type=["jpg", "jpeg", "png"]
)

# =========================================================
# PREPROCESS IMAGE
# =========================================================
def preprocess_image(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image
    image = image.resize((64, 64))

    # Convert to array
    img_array = np.array(image)

    # Normalize
    img_array = img_array.astype("float32") / 255.0

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# =========================================================
# MAIN APP
# =========================================================
if uploaded_file is not None:

    try:

        # Reset file pointer
        uploaded_file.seek(0)

        # Open image
        image = Image.open(uploaded_file)

        # Display uploaded image
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        # Predict Button
        if st.button("Predict"):

            with st.spinner("Analyzing Eye..."):

                # Preprocess image
                processed_image = preprocess_image(image)

                # Prediction
                prediction = model.predict(processed_image)

                # Get prediction score
                pred_value = float(prediction[0][0])

                # =========================================================
                # DISPLAY RAW OUTPUT
                # =========================================================
                st.subheader("Prediction Output")

                st.write(f"Raw Prediction Value: {pred_value:.4f}")

                # =========================================================
                # FIXED LABEL LOGIC
                # =========================================================
                # YOUR MODEL LABELS:
                #
                # 0 = CLOSED
                # 1 = OPEN
                #
                # =========================================================

                if pred_value >= 0.5:

                    # OPEN EYE
                    confidence = pred_value * 100

                    st.success("🟢 OPEN EYE DETECTED")

                    st.write(f"### Confidence: {confidence:.2f}%")

                    st.progress(int(confidence))

                    # Extra Details
                    st.info(
                        f"""
                        Prediction Details:
                        
                        - Eye State: OPEN
                        - Model Score: {pred_value:.4f}
                        - Confidence: {confidence:.2f}%
                        """
                    )

                else:

                    # CLOSED EYE
                    confidence = (1 - pred_value) * 100

                    st.error("🔴 CLOSED EYE DETECTED")

                    st.write(f"### Confidence: {confidence:.2f}%")

                    st.progress(int(confidence))

                    # Extra Details
                    st.warning(
                        f"""
                        Prediction Details:
                        
                        - Eye State: CLOSED
                        - Model Score: {pred_value:.4f}
                        - Confidence: {confidence:.2f}%
                        """
                    )

                # =========================================================
                # DEBUGGING OUTPUT
                # =========================================================
                st.subheader("Debug Information")

                st.code(
                    f"""
Prediction Shape : {prediction.shape}
Prediction Array : {prediction}
Prediction Value : {pred_value}
                    """
                )

    except UnidentifiedImageError:

        st.error(
            " Cannot read the uploaded image. Please upload a valid image file."
        )

    except Exception as e:

        st.error(f" Error: {str(e)}")

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("About")

st.sidebar.info(
    """
     AI Eye Detection System

    This model detects:
    - Open Eyes
    - Closed Eyes

    Built Using:
    - TensorFlow
    - Streamlit
    - NumPy
    - Pillow
    """
)

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.markdown(
    "<center>Developed by Bikash Dahal using Streamlit</center>",
    unsafe_allow_html=True
)