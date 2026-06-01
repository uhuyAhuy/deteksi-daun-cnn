import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

st.set_page_config(
    page_title="Sistem Deteksi Kondisi Daun",
    page_icon="🌿",
    layout="wide"
)

st.markdown("""
<style>
.stApp{
    background: linear-gradient(135deg,#021f1c,#0b4f45);
}
section[data-testid="stSidebar"]{
    background:#063b34;
}
h1{
    text-align:center;
    color:#90EE90 !important;
}
h2,h3{
    color:white !important;
}
div[data-testid="metric-container"]{
    background:#114d43;
    border:1px solid #1e7f6e;
    padding:15px;
    border-radius:15px;
}
img{
    border-radius:15px;
}
</style>
""", unsafe_allow_html=True)

model = load_model("model_daun.h5")

with st.sidebar:
    st.title("🌿 Sistem Deteksi Daun")
    st.markdown("---")
    st.write("**Nama :** Rakha Mahendra")
    st.write("**NPM :** 202243502298")
    st.write("**Mata Kuliah :** JST")
    st.write("**Metode :** CNN")
    st.markdown("---")
    st.success("Training Accuracy : 100%")
    st.success("Validation Accuracy : 100%")

st.title("🌿 SISTEM DETEKSI KONDISI DAUN")
st.subheader("Menggunakan Convolutional Neural Network (CNN)")

uploaded_files = st.file_uploader(
    "Upload maksimal 2 gambar daun",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:

    if len(uploaded_files) > 2:
        st.warning("Maksimal upload 2 gambar")

    else:

        cols = st.columns(len(uploaded_files))

        for i, uploaded_file in enumerate(uploaded_files):

            with cols[i]:

                st.subheader(f"Daun {i+1}")

                st.image(
                    uploaded_file,
                    use_container_width=True
                )

                img = image.load_img(
                    uploaded_file,
                    target_size=(128,128)
                )

                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = img_array / 255.0

                hasil = model.predict(
                    img_array,
                    verbose=0
                )

                confidence = float(hasil[0][0])

                if confidence > 0.5:

                    persen = min(
                        confidence * 100,
                        99.99
                    )

                    st.error("🍂 DAUN MATI")

                else:

                    persen = min(
                        (1 - confidence) * 100,
                        99.99
                    )

                    st.success("🌿 DAUN HIDUP")

                st.metric(
                    "Tingkat Keyakinan",
                    f"{persen:.2f}%"
                )

                st.progress(
                    persen / 100
                )

                if confidence > 0.5:
                    st.metric(
                        "Probabilitas Daun Mati",
                        f"{confidence*100:.2f}%"
                    )
                else:
                    st.metric(
                        "Probabilitas Daun Hidup",
                        f"{(1-confidence)*100:.2f}%"
                    )

st.markdown("---")

st.caption(
    "JST Project 2026 | Rakha Mahendra"
)