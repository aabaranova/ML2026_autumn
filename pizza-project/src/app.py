import requests
from pathlib import Path
from PIL import Image
import streamlit as st
import timm
import torch
from torchvision import transforms

# 1. Настройки страницы
st.set_page_config(
    page_title="Определитель пицц",
    page_icon="🍕",
    layout="wide",
)

# 2. Тёмно-тёплый «кухонный» стиль и супер-крупная цитата курсивом
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #28201B 0%, #171311 70%);
    }

    section[data-testid="stSidebar"] {
        background-color: #1E1815;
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
        color: #F6DFC8;
        max-width: 980px;
        margin: 0 auto 14px auto;
        text-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
    }

    .pizza-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFF4EA;
        margin: 6px 0;
    }

    .pizza-subtitle {
        font-size: 1rem;
        color: #D8C3B0;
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

# 3. Классы (СТРОГО ПО АЛФАВИТУ, как их видит PyTorch)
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
MODEL_PATH = PROJECT_ROOT / "models" / "resnet50_pizza_final.pth"
MODEL_URL = "https://github.com"
MINI_DATASET_DIR = PROJECT_ROOT / "data" / "mini_dataset"


# 4. Загрузка модели с автоскачиванием из GitHub Releases
@st.cache_resource
def load_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Если файла нет или он скачался битым (меньше 50 МБ) — удаляем и качаем заново
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size < 50_000_000:
        MODEL_PATH.unlink()

    if not MODEL_PATH.exists():
        with st.spinner("Скачиваем веса нейросети с GitHub (~95 МБ)..."):
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(MODEL_URL, headers=headers, stream=True, timeout=60)
            response.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

    model = timm.create_model(
        "resnet50", pretrained=False, num_classes=len(CLASS_NAMES)
    )
    state_dict = torch.load(
        MODEL_PATH, map_location=torch.device("cpu"), weights_only=False
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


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


def predict_top3(model, image: Image.Image) -> list[tuple[str, float]]:
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    top3_prob, top3_catid = torch.topk(probabilities, 3)
    results: list[tuple[str, float]] = []
    for prob, idx in zip(top3_prob, top3_catid):
        raw_key = CLASS_NAMES[idx.item()]
        results.append((CLASS_LABELS[raw_key], float(prob.item())))
    return results


# --- Боковая панель ---
with st.sidebar:
    st.markdown("## 🍕 О проекте")
    st.write(
        "Нейросеть **ResNet50** определяет тип пиццы по фотографии "
        "среди 6 видов и показывает топ-3 вероятных варианта."
    )
    st.divider()
    st.markdown("### 6 классов пиццы")
    for key in CLASS_NAMES:
        st.markdown(f"- **{CLASS_LABELS[key]}** — {CLASS_HINTS[key]}")


# --- Шапка с цитатой ---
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

# Кнопки с готовыми примерами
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

# Вкладки: загрузка файла или камера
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

with tab_camera:
    camera_photo = st.camera_input("Наведите камеру на пиццу", key="camera_main")
    if camera_photo is not None:
        st.session_state.selected_image = Image.open(camera_photo).convert("RGB")
        st.session_state.image_caption = "Фото с камеры"
        st.session_state.last_results = None

st.divider()

# Двухколоночный блок: слева фото, справа кнопка и топ-3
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
                model = load_model()
                st.session_state.last_results = predict_top3(
                    model, st.session_state.selected_image
                )

        if st.session_state.last_results:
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
            st.info("Нажмите **«РАСПОЗНАТЬ»**, чтобы получить топ-3 класса.")