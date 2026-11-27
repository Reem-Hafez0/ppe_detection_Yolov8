import io
import time

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="PPE Detection", page_icon="🦺", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {
        padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
        background: linear-gradient(135deg, #F59E0B 0%, #EA580C 100%);
        color: white;
    }
    .hero h1 {margin: 0; font-size: 2.1rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .95; font-size: 1.05rem;}
    .card {
        background: rgba(148,163,184,.12); border: 1px solid rgba(148,163,184,.25);
        border-radius: 14px; padding: 1rem 1.2rem; text-align: center;
    }
    .card .value {font-size: 1.9rem; font-weight: 700; color: #F59E0B;}
    .card .label {font-size: .85rem; opacity: .8; text-transform: uppercase; letter-spacing: .05em;}
    .status-ok, .status-bad {
        padding: .9rem 1.2rem; border-radius: 12px; font-weight: 600; margin: .8rem 0;
    }
    .status-ok {background: rgba(34,197,94,.18); border: 1px solid #22C55E; color: #4ADE80;}
    .status-bad {background: rgba(239,68,68,.18); border: 1px solid #EF4444; color: #F87171;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Model ----------
@st.cache_resource
def load_model():
    return YOLO("models/best.pt")


model = load_model()
class_names = list(model.names.values())


def detect(image: Image.Image, conf: float, iou: float):
    start = time.time()
    result = model.predict(image, conf=conf, iou=iou, verbose=False)[0]
    elapsed = (time.time() - start) * 1000
    annotated = Image.fromarray(result.plot()[:, :, ::-1])  # BGR -> RGB

    rows = []
    for box in result.boxes:
        rows.append(
            {
                "Class": model.names[int(box.cls)],
                "Confidence (%)": round(float(box.conf) * 100, 1),
            }
        )
    return annotated, pd.DataFrame(rows), elapsed


def card(value, label):
    return f'<div class="card"><div class="value">{value}</div><div class="label">{label}</div></div>'


def show_results(image, conf, iou, required):
    annotated, df, ms = detect(image, conf, iou)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Original")
        st.image(image, use_container_width=True)
    with right:
        st.markdown("#### Detections")
        st.image(annotated, use_container_width=True)

    # Summary cards
    avg_conf = f"{df['Confidence (%)'].mean():.1f}%" if len(df) else "-"
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card(len(df), "Objects found"), unsafe_allow_html=True)
    c2.markdown(card(df["Class"].nunique() if len(df) else 0, "Classes"), unsafe_allow_html=True)
    c3.markdown(card(avg_conf, "Avg confidence"), unsafe_allow_html=True)
    c4.markdown(card(f"{ms:.0f} ms", "Inference time"), unsafe_allow_html=True)

    # Safety compliance check
    if required:
        found = set(df["Class"]) if len(df) else set()
        missing = [c for c in required if c not in found]
        if missing:
            st.markdown(
                f'<div class="status-bad">⚠️ Missing required items: {", ".join(missing)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-ok">✅ All required safety items detected</div>',
                unsafe_allow_html=True,
            )

    # Details
    if len(df):
        st.markdown("#### Detection summary")
        summary = (
            df.groupby("Class")
            .agg(Count=("Class", "count"), Avg_Confidence=("Confidence (%)", "mean"))
            .round(1)
            .reset_index()
            .sort_values("Count", ascending=False)
        )
        col_a, col_b = st.columns([1, 1], gap="large")
        with col_a:
            st.dataframe(summary, use_container_width=True, hide_index=True)
        with col_b:
            st.bar_chart(summary.set_index("Class")["Count"])

        with st.expander("All individual detections"):
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No objects detected. Try lowering the confidence threshold in the sidebar.")

    # Download button
    buf = io.BytesIO()
    annotated.save(buf, format="PNG")
    st.download_button(
        "⬇️ Download annotated image",
        data=buf.getvalue(),
        file_name="detection_result.png",
        mime="image/png",
    )


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    conf = st.slider("Confidence threshold", 0.05, 1.0, 0.25, 0.05,
                     help="Higher = fewer but more certain detections")
    iou = st.slider("IoU threshold (NMS)", 0.1, 1.0, 0.45, 0.05,
                    help="Lower = removes more overlapping boxes")
    st.divider()
    st.subheader("🦺 Safety check")
    required = st.multiselect(
        "Items every worker must have",
        class_names,
        help="The app will flag the image if any selected item is not detected",
    )
    st.divider()
    st.caption(f"Model classes ({len(class_names)}): " + ", ".join(class_names))

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>🦺 Workplace Safety PPE Detection</h1>
        <p>Detect personal protective equipment in images with a custom-trained YOLOv8 model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Tabs ----------
tab_upload, tab_camera, tab_about = st.tabs(["📷 Upload image", "🎥 Use camera", "ℹ️ About"])

with tab_upload:
    file = st.file_uploader("Drop an image here", type=["jpg", "jpeg", "png"])
    if file:
        show_results(Image.open(file).convert("RGB"), conf, iou, required)
    else:
        st.info("Upload a photo of a worker or a construction site to begin.")

with tab_camera:
    shot = st.camera_input("Take a photo")
    if shot:
        show_results(Image.open(shot).convert("RGB"), conf, iou, required)

with tab_about:
    st.markdown(
        """
        ### About this project
        - **Task:** Object detection of workplace safety equipment
        - **Model:** YOLOv8 (Ultralytics), fine-tuned on a Roboflow Universe PPE dataset
        - **Framework:** Streamlit

        ### How to use
        1. Upload an image or take a photo.
        2. Adjust the confidence threshold in the sidebar.
        3. Optionally choose required safety items to get a pass/fail check.
        4. Download the annotated result.
        """
    )