"""
Классификатор пород кошек на YOLOv8l
Строгая классификация 13 пород
"""

from ultralytics import YOLO
import torch
import yaml
import argparse
from datetime import datetime
import os
import random
import shutil
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
import cv2
from tqdm import tqdm
from collections import Counter

# ========== ВАШ СПИСОК ПОРОД (10) ==========
BREEDS = [
    "Bengal",
    "Bombay",
    "British Shorthair",
    "Maine Coon",
    "Norwegian Forest Cat",
    "Persian",
    "Ragdoll",
    "Russian Blue",
    "Siamese",
    "Turkish Van"
]

def load_config(config_path="config.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def is_valid_jpeg(img_path):
    """Проверяет валидность JPEG файла"""
    try:
        # Проверка сигнатуры JPEG
        with open(img_path, 'rb') as f:
            data = f.read()
            if len(data) < 10:
                return False
            if data[:2] != b'\xff\xd8' or data[-2:] != b'\xff\xd9':
                return False
        
        # Пробуем загрузить через OpenCV
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            return False
        
        # Пробуем снова с флагом проверки
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return False
            
        return True
    except Exception as e:
        print(f"      Ошибка проверки {img_path.name}: {e}")
        return False


def prepare_classification_dataset(source_dataset_path, target_path):
    """Подготавливает датасет для классификации"""
    print("\n" + "="*60)
    print("📋 ПОДГОТОВКА ДАТАСЕТА ДЛЯ КЛАССИФИКАЦИИ")
    print("="*60)
    
    source_base = Path(source_dataset_path)
    target_base = Path(target_path)
    
    # Загружаем все породы из исходного датасета
    classes_file = source_base / 'classes.txt'
    if classes_file.exists():
        with open(classes_file, 'r', encoding='utf-8') as f:
            all_breeds = [line.strip() for line in f.readlines() if line.strip()]
    else:
        print("❌ classes.txt не найден!")
        return 0
    
    # Проверяем, какие породы из списка есть в датасете
    breeds_to_use = []
    breed_mapping = {}  # {старый_id: новый_id}
    
    for breed in BREEDS:
        if breed in all_breeds:
            old_id = all_breeds.index(breed)
            new_id = len(breeds_to_use)
            breeds_to_use.append(breed)
            breed_mapping[old_id] = new_id
            print(f"   Порода: {breed} (старый ID={old_id} → новый ID={new_id})")
        else:
            print(f"⚠️ Порода не найдена в датасете: {breed}")
    
    if not breeds_to_use:
        print("❌ Ни одна порода из списка не найдена в датасете!")
        return 0
    
    print(f"\n📋 Породы для классификации: {len(breeds_to_use)}")
    
    # Создаём структуру папок
    for split in ['train', 'val', 'test']:
        for breed in breeds_to_use:
            (target_base / split / breed).mkdir(parents=True, exist_ok=True)
    
    print("\n📁 Копирование и обрезка изображений...")
    
    total_copied = 0
    total_skipped = 0
    ADD_MARGIN = 50
    
    for split in ['train', 'val', 'test']:
        print(f"\n   Обработка {split}...")
        
        images_dir = source_base / split / 'images'
        labels_dir = source_base / split / 'labels'
        
        if not images_dir.exists() or not labels_dir.exists():
            print(f"      ⚠️ Пропуск {split}: папки не найдены")
            continue
        
        txt_files = list(labels_dir.glob('*.txt'))
        if not txt_files:
            print(f"      ⚠️ Нет файлов разметки в {split}")
            continue
        
        for txt_file in tqdm(txt_files, desc=f"     {split}"):
            img_file = None
            for ext in ['.jpg', '.jpeg', '.png']:
                candidate = images_dir / f"{txt_file.stem}{ext}"
                if candidate.exists():
                    img_file = candidate
                    break
            
            if not img_file:
                continue
            
            # ========== ИСПРАВЛЕННАЯ ПРОВЕРКА ==========
            # ПРОВЕРЯЕМ, НО НЕ УДАЛЯЕМ исходные файлы!
            if img_file.suffix.lower() in ['.jpg', '.jpeg']:
                if not is_valid_jpeg(img_file):
                    print(f"      ⚠️ Пропуск повреждённого: {img_file.name}")
                    total_skipped += 1
                    continue  # ← ПРОСТО ПРОПУСКАЕМ ЭТОТ ФАЙЛ
            # ===========================================
            
            with open(txt_file, 'r') as f:
                lines = f.readlines()
            
            img = cv2.imread(str(img_file))
            if img is None:
                print(f"      ⚠️ Не удалось прочитать: {img_file.name}")
                total_skipped += 1
                continue
            
            h_img, w_img = img.shape[:2]
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) != 5:
                    continue
                
                old_class_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                
                # Проверяем, есть ли эта порода в нашем списке
                if old_class_id not in breed_mapping:
                    continue
                
                new_class_id = breed_mapping[old_class_id]
                breed_name = breeds_to_use[new_class_id]
                
                x1 = max(0, int((xc - w/2) * w_img) - ADD_MARGIN)
                y1 = max(0, int((yc - h/2) * h_img) - ADD_MARGIN)
                x2 = min(w_img, int((xc + w/2) * w_img) + ADD_MARGIN)
                y2 = min(h_img, int((yc + h/2) * h_img) + ADD_MARGIN)
                
                if x1 >= x2 or y1 >= y2:
                    continue
                
                cropped = img[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue
                
                cropped_resized = cv2.resize(cropped, (448, 448))
                
                output_filename = f"{img_file.stem}_{new_class_id}.jpg"
                output_path = target_base / split / breed_name / output_filename
                cv2.imwrite(str(output_path), cropped_resized)
                total_copied += 1
    
    # Создаём classes.txt с новым порядком
    classes_file = target_base / 'classes.txt'
    with open(classes_file, 'w', encoding='utf-8') as f:
        for breed in breeds_to_use:
            f.write(f"{breed}\n")
    
    # Создаём новый файл mapping.txt для отслеживания соответствия ID
    mapping_file = target_base / 'id_mapping.txt'
    with open(mapping_file, 'w', encoding='utf-8') as f:
        f.write("Старый_ID → Новый_ID → Порода\n")
        f.write("="*40 + "\n")
        for old_id, new_id in breed_mapping.items():
            f.write(f"{old_id} → {new_id} → {breeds_to_use[new_id]}\n")
    
    # Создаём data.yaml
    data_config = {
        'path': str(target_base.absolute()),
        'train': 'train',
        'val': 'val',
        'test': 'test',
        'nc': len(breeds_to_use),
        'names': breeds_to_use
    }
    
    with open(target_base / 'data.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"\n✅ Создан классификационный датасет: {target_base}")
    print(f"   Всего изображений: {total_copied}")
    print(f"   Пропущено повреждённых: {total_skipped}")
    print(f"   Классов: {len(breeds_to_use)}")
    print(f"   Файл mapping.txt сохранен с соответствием ID")
    
    return len(breeds_to_use)


class CatBreedClassifier:
    """Классификатор пород кошек на основе YOLOv8l"""
    
    def __init__(self, model_path=None, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        print(f"🚀 Инициализация классификатора")
        print(f"📱 Устройство: {self.device}")
        
        if model_path and Path(model_path).exists():
            print(f"📥 Загрузка модели из: {model_path}")
            self.model = YOLO(model_path)
        else:
            print(f"📥 Создание новой модели YOLOv8l-cls для классификации")
            self.model = YOLO('yolo11l-cls.pt')
        
        self.breed_names = []
        self.num_classes = len(BREEDS)
    
    def load_breeds(self, classes_path):
        with open(classes_path, 'r', encoding='utf-8') as f:
            self.breed_names = [line.strip() for line in f.readlines() if line.strip()]
        self.num_classes = len(self.breed_names)
        print(f"✅ Загружено {self.num_classes} пород")
        for i, breed in enumerate(self.breed_names):
            print(f"   {i}: {breed}")
        return self.breed_names
    
    def train(self, data_yaml, config=None, config_path="config.yaml"):
        if config is None:
            config = load_config(config_path)
        
        # Базовые параметры
        epochs = 150
        patience = 30
        device = config['train'].get('device', 'cuda')
        
        batch_size = 12  # Уменьшен для размера 448
        imgsz = 448      # Увеличен для деталей
        
        if device == 'cuda' and not torch.cuda.is_available():
            print("⚠️ CUDA не доступна, используем CPU")
            device = 'cpu'
        
        print("\n" + "="*60)
        print("🐱 ОБУЧЕНИЕ КЛАССИФИКАТОРА")
        print("="*60)
        print(f"\n📊 НАСТРОЙКИ:")
        print(f"   - Модель: YOLOv8l-cls")
        print(f"   - Эпох: {epochs}")
        print(f"   - Batch size: {batch_size}")
        print(f"   - Размер: {imgsz}")
        print(f"   - Patience: {patience}")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"cat_breed_classifier_l_{self.num_classes}breeds_{timestamp}"
        save_dir = f'runs/classify/{experiment_name}'
        os.makedirs(save_dir, exist_ok=True)
        
        model_cls = 'yolo11l-cls.pt'
        print(f"\n📥 Загрузка модели: {model_cls}")
        
        try:
            model = YOLO(model_cls)
            
            # ========== ПРАВИЛЬНЫЕ НАСТРОЙКИ ДЛЯ СТРОГОЙ КЛАССИФИКАЦИИ ==========
            results = model.train(
                data=str(Path(data_yaml).parent),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                device=device,
                workers=4,
                
                # ОПТИМИЗАТОР
                optimizer='AdamW',
                lr0=0.0005,
                lrf=0.001,
                momentum=0.937,
                weight_decay=0.0005,
                
                # WARMUP
                warmup_epochs=3,
                warmup_momentum=0.8,
                warmup_bias_lr=0.1,
                
                # РЕГУЛЯРИЗАЦИЯ (жёсткие границы)
                cos_lr=True,
                label_smoothing=0.0,     # ЖЁСТКИЕ ГРАНИЦЫ!
                dropout=0.2,
                
                patience=patience,
                save=True,
                save_period=10,
                plots=True,
                project='runs/classify',
                name=experiment_name,
                
                # АУГМЕНТАЦИЯ (минимальная)
                augment=True,
                hsv_h=0.01,
                hsv_s=0.2,
                hsv_v=0.2,
                degrees=10,
                translate=0.05,
                scale=0.2,
                fliplr=0.5,
                flipud=0,
                
                # ОТКЛЮЧАЕМ СМЕШИВАНИЕ
                mixup=0.0,
                erasing=0.0,
                copy_paste=0,
                
                verbose=True,
            )
            
            best_model_path = os.path.join(save_dir, 'weights', 'best.pt')
            if os.path.exists(best_model_path):
                self.model = YOLO(best_model_path)
                print(f"✅ Модель сохранена: {best_model_path}")
            
            breeds_file = os.path.join(save_dir, 'breed_names.txt')
            with open(breeds_file, 'w', encoding='utf-8') as f:
                for breed in self.breed_names:
                    f.write(f"{breed}\n")
            print(f"✅ Список пород сохранен: {breeds_file}")
            
        except Exception as e:
            print(f"\n❌ Ошибка: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        print(f"\n✨ Обучение завершено!")
        return save_dir
    
    def predict(self, image_path, conf_threshold=0.5):
        results = self.model(image_path, conf=conf_threshold)
        
        predictions = []
        for r in results:
            if hasattr(r, 'probs') and r.probs is not None:
                probs = r.probs.cpu().numpy()
                top1_idx = np.argmax(probs)
                top1_conf = probs[top1_idx]
                
                breed = self.breed_names[top1_idx] if top1_idx < len(self.breed_names) else f"breed_{top1_idx}"
                
                top5_idx = np.argsort(probs)[-5:][::-1]
                top5 = []
                for idx in top5_idx:
                    breed_name = self.breed_names[idx] if idx < len(self.breed_names) else f"breed_{idx}"
                    top5.append((breed_name, float(probs[idx])))
                
                predictions.append({
                    'breed': breed,
                    'confidence': float(top1_conf),
                    'top5': top5
                })
        
        return predictions
    
    def validate(self, data_yaml):
        print("\n📊 ВАЛИДАЦИЯ")
        results = self.model.val(data=data_yaml)
        
        print(f"\n🎯 Результаты:")
        print(f"   Top-1 Accuracy: {results.top1:.4f}")
        print(f"   Top-5 Accuracy: {results.top5:.4f}")
        
        return results


def main():
    config = load_config("config.yaml")
    
    print("\n" + "="*60)
    print("🐱 КЛАССИФИКАТОР ПОРОД КОШЕК")
    print("="*60)
    
    print("\n📋 СПИСОК ПОРОД ДЛЯ ОБУЧЕНИЯ:")
    for i, breed in enumerate(BREEDS):
        print(f"   {i+1}. {breed}")
    
    source_dataset_path = Path(config['paths']['output_dataset'])
    classifier_dataset = source_dataset_path.parent / f"{source_dataset_path.name}_classifier"
    data_yaml = classifier_dataset / 'data.yaml'
    
    if not data_yaml.exists():
        print("\n📁 Подготовка классификационного датасета...")
        prepare_classification_dataset(source_dataset_path, classifier_dataset)
    else:
        print(f"\n✅ Классификационный датасет уже существует: {classifier_dataset}")
    
    print("\n🚀 ЗАПУСК ОБУЧЕНИЯ")
    
    classifier = CatBreedClassifier(device=config['train']['device'])
    classifier.load_breeds(classifier_dataset / 'classes.txt')
    
    save_dir = classifier.train(
        data_yaml=data_yaml,
        config=config,
        config_path="config.yaml"
    )
    
    if save_dir:
        print("\n" + "="*60)
        classifier.validate(data_yaml)
        
        print("\n" + "="*60)
        print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
        print("="*60)
        print(f"\n📁 Модель: {save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()