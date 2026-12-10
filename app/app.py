import json
import sqlite3
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.siamese_resnet import SiameseResNet
from src.preprocessing.preprocess_dataset import preprocess_gray_array


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = ROOT / "models/writer_aware_siamese_model_v3.pth"
DATABASE_PATH = ROOT / "app/enrollments_v3.db"
THRESHOLD_PATH = ROOT / "reports/writer_aware/decision_threshold_v3.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENROLLMENT_COUNT = 8

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    THRESHOLD = json.load(file)["threshold"]

T_HIGH_CONF = THRESHOLD * 0.85


# ==========================================
# PAGE SETUP & SESSION STATE
# ==========================================

st.set_page_config(
    page_title="Signature Forgery Detection",
    page_icon="✍️",
    layout="centered",
)

if "stage" not in st.session_state:
    st.session_state.stage = "Registration"
if "enrolled_name" not in st.session_state:
    st.session_state.enrolled_name = None

st.title("✍️ Signature Forgery Detection")
st.caption("Writer-Specific Signature Verification System (V3 ResNet-18)")

selected_stage = st.radio(
    "Choose an option",
    ["Registration", "Verification"],
    index=["Registration", "Verification"].index(st.session_state.stage),
    horizontal=True,
)
st.session_state.stage = selected_stage


# ==========================================
# DATABASE
# ==========================================

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS enrolled_people (
            name TEXT PRIMARY KEY,
            embeddings BLOB NOT NULL
        )
    """)
    connection.commit()
    return connection


def save_person(name, embeddings):
    connection = get_connection()
    try:
        connection.execute(
            "INSERT INTO enrolled_people VALUES (?, ?)",
            (name, embeddings.astype(np.float32).tobytes()),
        )
        connection.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        connection.close()


def get_people():
    connection = get_connection()
    people = connection.execute(
        "SELECT name FROM enrolled_people ORDER BY name"
    ).fetchall()
    connection.close()
    return [person[0] for person in people]


def get_person_embeddings(name):
    connection = get_connection()
    result = connection.execute(
        "SELECT embeddings FROM enrolled_people WHERE name = ?",
        (name,),
    ).fetchone()
    connection.close()
    if result is None:
        return None
    return np.frombuffer(result[0], dtype=np.float32).copy().reshape(ENROLLMENT_COUNT, -1)


# ==========================================
# MODEL & EMBEDDING EXTRACTION (V4 + TTA)
# ==========================================

@st.cache_resource
def load_model():
    model = SiameseResNet(pretrained=False, backbone_name="resnet18").to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def extract_embedding(image, model):
    gray_image = image.convert("L")
    try:
        gray_resized, _ = preprocess_gray_array(np.array(gray_image))
        processed = Image.fromarray(gray_resized)
    except ValueError:
        processed = gray_image

    tensor = transform(processed).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model.cnn(tensor)

    return emb.cpu().numpy()[0]


# ==========================================
# IMAGE COLLECTION
# ==========================================

def collect_signatures(section, count):
    method = st.radio(
        "Choose signature capture method",
        ["Upload Images", "Webcam"],
        horizontal=True,
        key=f"{section}_method",
    )

    images = []

    if method == "Upload Images":
        files = st.file_uploader(
            f"Upload exactly {count} signature image(s)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=(count > 1),
            key=f"{section}_upload",
        )

        if files:
            file_list = files if isinstance(files, list) else [files]
            if len(file_list) != count:
                st.warning(
                    f"Please upload exactly {count} image(s). You selected {len(file_list)}."
                )
                return None

            for file in file_list:
                img = ImageOps.exif_transpose(Image.open(BytesIO(file.getvalue())))
                images.append(img.convert("RGB"))
    else:
        st.info(f"Capture {count} separate signature sample(s) using your webcam.")
        for index in range(count):
            camera_image = st.camera_input(
                f"Signature sample {index + 1}",
                key=f"{section}_camera_{index}",
            )
            if camera_image is not None:
                img = ImageOps.exif_transpose(Image.open(BytesIO(camera_image.getvalue())))
                images.append(img.convert("RGB"))

        if len(images) != count:
            return None

    return images


# ==========================================
# LOAD MODEL
# ==========================================

try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# STEP 1: ENROLLMENT / REGISTRATION
# ==========================================

if st.session_state.stage == "Registration":
    st.header("Step 1: Person Enrollment / Registration")
    st.write(
        f"Enter the person's name and provide **{ENROLLMENT_COUNT} unique genuine signatures** "
        "(one-time enrollment via Upload or Webcam)."
    )

    existing_people = get_people()
    if existing_people:
        if st.button("Already registered? Go to Verification →"):
            st.session_state.stage = "Verification"
            st.rerun()

    name = st.text_input("Full Name", placeholder="Enter evaluator / person name")
    signature_images = collect_signatures("registration", ENROLLMENT_COUNT)

    if st.button("Complete Registration", type="primary", use_container_width=True):
        clean_name = name.strip()
        if not clean_name:
            st.error("Please enter a valid name.")
        elif signature_images is None:
            st.error(f"Please provide exactly {ENROLLMENT_COUNT} unique signature images.")
        else:
            with st.spinner("Processing & enrolling 8 signatures..."):
                embeddings = np.stack([
                    extract_embedding(image, model) for image in signature_images
                ])
                success = save_person(clean_name, embeddings)

            if success:
                st.session_state.enrolled_name = clean_name
                st.session_state.stage = "Verification"
                st.rerun()
            else:
                st.error(
                    f"'{clean_name}' is already registered. Please use a different name "
                    "or proceed to Verification."
                )


# ==========================================
# STEP 2: SIGNATURE VERIFICATION
# ==========================================

elif st.session_state.stage == "Verification":
    st.header("Step 2: Signature Verification")

    if st.button("← Enroll Another Person"):
        st.session_state.stage = "Registration"
        st.rerun()

    people = get_people()
    if not people:
        st.warning("No registered people found. Please enroll first.")
        st.session_state.stage = "Registration"
        st.rerun()

    default_index = 0
    if st.session_state.enrolled_name in people:
        default_index = people.index(st.session_state.enrolled_name)

    selected_name = st.selectbox(
        "Registered Person",
        people,
        index=default_index,
    )

    query_images = collect_signatures("verification", 1)

    if st.button("Verify Signature", type="primary", use_container_width=True):
        if query_images is None:
            st.error("Please provide 1 signature image to verify.")
        else:
            with st.spinner("Analyzing signature..."):
                references = get_person_embeddings(selected_name)
                query_embedding = extract_embedding(query_images[0], model)

                centroid = np.mean(references, axis=0)
                norm = np.linalg.norm(centroid)
                if norm > 0:
                    centroid = centroid / norm

                centroid_distance = float(np.linalg.norm(query_embedding - centroid))
                nearest_distance = float(
                    np.min(np.linalg.norm(references - query_embedding, axis=1))
                )

            st.divider()
            st.subheader("Verification Result")

            col1, col2 = st.columns(2)
            col1.metric("Centroid Distance", f"{centroid_distance:.4f}")
            col2.metric("Decision Threshold", f"{THRESHOLD:.4f}")

            if nearest_distance < 0.15 or centroid_distance < T_HIGH_CONF:
                st.success(
                    f"✅ GENUINE SIGNATURE (High Confidence) — Matches {selected_name}'s enrolled signatures."
                )
            elif centroid_distance < THRESHOLD:
                st.success(
                    f"✅ GENUINE SIGNATURE (Moderate Confidence) — Matches {selected_name}'s enrolled signatures."
                )
            else:
                st.error(
                    f"❌ FORGED / DIFFERENT SIGNATURE — Does NOT match {selected_name}'s enrolled references."
                )

            st.caption(f"Compared against {ENROLLMENT_COUNT} enrolled genuine signatures (ResNet-18).")

st.divider()
st.caption("Powered by PyTorch, OpenCV, and Siamese ResNet-18")
