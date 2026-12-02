import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
import os

# 1. Настройки страницы
st.set_page_config(page_title="Pizza Classifier", page_icon="🍕")
st.title("🍕 Определение типа пиццы")
st.write("Загрузите фотографию пиццы, и нейросеть определит её тип.")

# 2. Названия классов (СТРОГО ПО АЛФАВИТУ, как их видит PyTorch)
class_names = ['bbq', 'cheese', 'hawaiian', 'margherita', 'meat', 'pepperoni']

# 3. Загрузка модели (кэшируем, чтобы не загружать при каждом клике)
@st.cache_resource
def load_model():
    # Создаем архитектуру
    model = timm.create_model('resnet50', pretrained=False, num_classes=6)
    
    # Надежный путь к файлу (относительно самого app.py)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "..", "models", "resnet50_pizza_finetuned.pth")
    
    # Загружаем наши веса
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# 4. Трансформации для загруженного фото (те же, что при обучении)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 5. Интерфейс загрузки файла
uploaded_file = st.file_uploader("Выберите фото пиццы...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Показываем картинку
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Загруженное фото', use_container_width=True)
    
    st.write("Анализирую...")
    
    # Подготовка картинки
    img_tensor = transform(image).unsqueeze(0)
    
    # Предсказание
    with torch.no_grad():
        outputs = model(img_tensor)
        # Применяем Softmax, чтобы получить вероятности от 0 до 1
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    
    # Получаем топ-3 предсказания
    top3_prob, top3_catid = torch.topk(probabilities, 3)
    
    st.success("Готово! Вот что думает нейросеть:")
    
    # Выводим результаты
    for i in range(top3_prob.size(0)):
        class_name = class_names[top3_catid[i]]
        prob = top3_prob[i].item() * 100
        st.write(f"**{i+1}. {class_name.capitalize()}** — {prob:.1f}%")
        st.progress(int(prob))