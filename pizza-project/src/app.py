import requests
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Определитель пицц",
    page_icon="🍕",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #28201B 0%, #171311 70%);
        color: #F6DFC8;
    }

    section[data-testid="stSidebar"] {
        background-color: #1E1815;
        color: #F6DFC8;
    }

    section[data-testid="stSidebar"] * {
        color: #F6DFC8 !important;
    }

    .stMarkdown, .stText, p, span, label, h1, h2, h3 {
        color: #F6DFC8 !important;
    }

    div.stButton > button:not([kind="primary"]) {
        background-color: #2A211C !important;
        border: 1px solid #4E3D33 !important;
        color: #F6DFC8 !important;
        border-radius: 10px;
    }
    div.stButton > button:not([kind="primary"]):hover {
        background-color: #3A2D26 !important;
        border-color: #E6A23C !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #261E19 !important;
        border: 1.5px dashed #5C493E !important;
        color: #F6DFC8 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #382B24 !important;
        color: #F6DFC8 !important;
        border: 1px solid #5C493E !important;
    }

    [data-testid="stAlert"] {
        background-color: #261E19 !important;
        border: 1px solid #4E3D33 !important;
        color: #F6DFC8 !important;
    }
    [data-testid="stAlert"] * {
        color: #F6DFC8 !important;
    }

    .pizza-hero {
        background-color: #261E19;
        border: 1px solid #42342B;
        border-radius: 18px;
        padding: 24px 26px;
        text-align: center;
        margin-bottom: 18px;
    }

    .pizza-quote {
        font-size: clamp(1.75rem, 3.4vw, 2.85rem);
        line-height: 1.25;
        font-style: italic;
        font-weight: 600;
        color: #F6DFC8 !important;
        max-width: 980px;
        margin: 0 auto 14px auto;
        text-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
    }

    .pizza-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFF4EA !important;
        margin: 6px 0;
    }

    .pizza-subtitle {
        font-size: 1rem;
        color: #D8C3B0 !important;
        margin: 0;
    }

    .result-card-top {
        background-color: #30231B;
        border: 1.5px solid #E6A23C;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }

    .result-card {
        background-color: #241D19;
        border: 1px solid #3B2F28;
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_NAMES = ["bbq", "cheese", "hawaiian", "margherita", "meat", "pepperoni"]

CLASS_LABELS = {
    "bbq": "🔥 Барбекю",
    "cheese": "🧀 Сырная",
    "hawaiian": "🍍 Гавайская",
    "margherita": "🌿 Маргарита",
    "meat": "🥩 Мясная",
    "pepperoni": "🍕 Пепперони",
}

CLASS_HINTS = {
    "bbq": "тёмный соус барбекю",
    "cheese": "много расплавленной моцареллы",
    "hawaiian": "кусочки ананаса",
    "margherita": "томаты, моцарелла и базилик",
    "meat": "ассорти разных видов мяса",
    "pepperoni": "круглые ломтики пепперони",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ONNX_PATH = PROJECT_ROOT / "models" / "resnet50_pizza_single_v4.onnx"
ONNX_URL = (
    "https://github.com/aabaranova/ML2026_autumn/releases/download/v1.0/"
    + "resnet50_pizza_single_v2.onnx"
)
MINI_DATASET_DIR = PROJECT_ROOT / "data" / "mini_dataset"


def download_file(url: str, dest: Path):
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/octet-stream",
    }
    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        tmp_dest = dest.with_suffix(".tmp")
        with open(tmp_dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp_dest.replace(dest)


@st.cache_resource
def load_model():
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ONNX_PATH.exists() and ONNX_PATH.stat().st_size < 50_000_000:
        ONNX_PATH.unlink()

    if not ONNX_PATH.exists():
        with st.spinner("Загружаем модель ONNX с GitHub (~90 МБ)..."):
            download_file(ONNX_URL, ONNX_PATH)

    with open(ONNX_PATH, "rb") as f:
        header = f.read(20)
    if b"<html" in header.lower() or b"<!doc" in header.lower():
        ONNX_PATH.unlink()
        raise RuntimeError(f"GitHub вернул HTML вместо файла. Начало ответа: {header}")

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    return session

def preprocess_image(image: Image.Image) -> np.ndarray:
    img = image.resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def find_sample_images(limit: int = 3) -> list[tuple[str, Path]]:
    samples: list[tuple[str, Path]] = []
    if not MINI_DATASET_DIR.exists():
        return samples

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for key in CLASS_NAMES:
        class_dir = MINI_DATASET_DIR / key
        if class_dir.is_dir():
            files = sorted(
                [
                    p
                    for p in class_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in exts
                ]
            )
            if files:
                samples.append((CLASS_LABELS[key], files[0]))
        if len(samples) >= limit:
            break
    return samples


# ОБНОВЛЕННАЯ ФУНКЦИЯ ПРЕДСКАЗАНИЯ (возвращает результаты и Energy Score)
def predict_top3(session: ort.InferenceSession, image: Image.Image) -> tuple[list[tuple[str, float]], float]:
    input_tensor = preprocess_image(image)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: input_tensor})[0][0]

    # --- РАСЧЕТ ENERGY SCORE ДЛЯ ЗАЩИТЫ ОТ ЛОЖНЫХ СРАБАТЫВАНИЙ ---
    max_logit = np.max(logits)
    # Формула энергии: -log(sum(exp(logits)))
    energy_score = -(max_logit + np.log(np.sum(np.exp(logits - max_logit))))
    # -------------------------------------------------------------

    exp_logits = np.exp(logits - max_logit)
    probabilities = exp_logits / np.sum(exp_logits)

    top3_idx = np.argsort(probabilities)[::-1][:3]
    results: list[tuple[str, float]] = []
    for idx in top3_idx:
        raw_key = CLASS_NAMES[int(idx)]
        results.append((CLASS_LABELS[raw_key], float(probabilities[idx])))
        
    return results, float(energy_score)


with st.sidebar:
    st.markdown("## 🍕 О проекте")
    st.write(
        "Нейросеть **ResNet50 (ONNX)** определяет тип пиццы по фотографии "
        "среди 6 видов и показывает топ-3 вероятных варианта."
    )
    st.divider()
    st.markdown("### 6 классов пиццы")
    for key in CLASS_NAMES:
        st.markdown(f"- **{CLASS_LABELS[key]}** — {CLASS_HINTS[key]}")


st.markdown(
    """
    <div class="pizza-hero">
        <div class="pizza-quote">
            «Пицца… Пицца — это самое вкусное, что можно себе представить.
            Я имею в виду, пицца лучше всего на свете».
        </div>
        <div class="pizza-title">🍕 Определитель пицц</div>
        <p class="pizza-subtitle">Выберите пример, загрузите фото или снимите пиццу на камеру</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "selected_image" not in st.session_state:
    st.session_state.selected_image = None
if "image_caption" not in st.session_state:
    st.session_state.image_caption = ""
if "last_results" not in st.session_state:
    st.session_state.last_results = None
if "energy_score" not in st.session_state:
    st.session_state.energy_score = None

samples = find_sample_images(limit=3)
if samples:
    st.markdown("**Быстрые примеры:**")
    cols = st.columns(len(samples))
    for col, (label, path) in zip(cols, samples):
        with col:
            if st.button(
                f"Пример: {label}", key=f"sample_{label}", use_container_width=True
            ):
                st.session_state.selected_image = Image.open(path).convert("RGB")
                st.session_state.image_caption = f"Пример — {label}"
                st.session_state.last_results = None
                st.session_state.energy_score = None

tab_upload, tab_camera = st.tabs(["📁 Загрузить фото", "📷 Снять на камеру"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Выберите фото пиццы",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploader_main",
    )
    if uploaded_file is not None:
        st.session_state.selected_image = Image.open(uploaded_file).convert("RGB")
        st.session_state.image_caption = f"Файл: {uploaded_file.name}"
        st.session_state.last_results = None
        st.session_state.energy_score = None

with tab_camera:
    camera_photo = st.camera_input("Наведите камеру на пиццу", key="camera_main")
    if camera_photo is not None:
        st.session_state.selected_image = Image.open(camera_photo).convert("RGB")
        st.session_state.image_caption = "Фото с камеры"
        st.session_state.last_results = None
        st.session_state.energy_score = None

st.divider()

if st.session_state.selected_image is not None:
    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        st.image(
            st.session_state.selected_image,
            caption=st.session_state.image_caption or "Выбранное фото",
            use_container_width=True,
        )

    with col_res:
        st.markdown("### Результат")
        if st.button(
            "РАСПОЗНАТЬ", type="primary", key="btn_recognize", use_container_width=True
        ):
            with st.spinner("Анализируем фото..."):
                session = load_model()
                # Распаковываем результаты и энергию
                results, energy = predict_top3(session, st.session_state.selected_image)
                st.session_state.last_results = results
                st.session_state.energy_score = energy

        if st.session_state.last_results:
            
            # --- БЛОК ПРОВЕРКИ "ЭТО НЕ ПИЦЦА" ---
            # Если модель видит мусор, энергия обычно ближе к 0 или положительная.
            # Если пиццу — энергия сильно отрицательная (например, -7.5).
            # Если порог -3.0 пропускает котов, сделайте его строже (например, -5.0).
            ENERGY_THRESHOLD = -1.2 
            
            energy = st.session_state.energy_score
            
            if energy is not None and energy > ENERGY_THRESHOLD:
                # Кастомная плашка для ошибки в стиле вашего дизайна
                st.markdown(
                    f"""
                    <div style="background-color: #30231B; border: 1.5px solid #D9534F; border-radius: 12px; padding: 15px; margin-bottom: 15px;">
                        <strong style="color: #F6DFC8; font-size: 1.1em;">🚫 На фото не пицца! Модель не уверена. (Score: {energy:.2f})</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.write("Попробуйте загрузить другое фото.")
            else:
                # Если это пицца, показываем красивый результат
                for rank, (pretty_name, prob) in enumerate(
                    st.session_state.last_results, start=1
                ):
                    percent = prob * 100
                    card_cls = "result-card-top" if rank == 1 else "result-card"
                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                            <strong>{rank}. {pretty_name}</strong> — <span>{percent:.1f}%</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(prob, 0.0), 1.0))
        else:
            st.markdown(
                '<div class="result-card">Нажмите <strong>«РАСПОЗНАТЬ»</strong>, чтобы получить топ-3 класса.</div>',
                unsafe_allow_html=True,
            )