"""
Детектор кошек на YOLO11m - Автоматическое создание датасета и обучение
"""

from ultralytics import YOLO
import torch
import yaml
from datetime import datetime
import os
from pathlib import Path
import sys
import shutil
import random
from collections import defaultdict
from tqdm import tqdm

def load_config(config_path="detect_config.yaml"):
    """Загрузка конфигурации"""
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except:
        return None


def save_config(config, config_path="detect_config.yaml"):
    """Сохранение конфигурации"""
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def create_detector_config():
    """Создает новый конфиг для детектора"""
    config = {
        'project': {
            'name': 'cat_detector',
            'seed': 42
        },
        'paths': {
            'raw_images': 'dataset/images',
            'dataset': 'dataset/train_detector',
            'models': 'models'
        },
        'train': {
            'model_size': 'm',
            'epochs': 50,
            'batch_size': 24,
            'imgsz': 416,
            'patience': 10,
            'device': 'cuda',
            'workers': 8
        },
        'detect': {
            'conf_threshold': 0.25,
            'iou_threshold': 0.45
        }
    }
    
    save_config(config, 'detect_config.yaml')
    print(f"\n✅ Создан новый конфиг: detect_config.yaml")
    return config


def check_dataset_exists(target_dataset):
    """Проверяет существует ли датасет и содержит ли файлы"""
    if not target_dataset.exists():
        return False
    
    for split in ['train', 'val', 'test']:
        images_dir = target_dataset / split / 'images'
        labels_dir = target_dataset / split / 'labels'
        
        if not images_dir.exists() or not labels_dir.exists():
            return False
        
        images_count = len(list(images_dir.glob('*.*')))
        labels_count = len(list(labels_dir.glob('*.txt')))
        
        if images_count == 0 or labels_count == 0:
            return False
    
    return True


def filter_by_class_limit(image_files, source_labels_dir, max_per_class=500, split_name=""):
    """Фильтрует изображения: для классов с количеством <= max_per_class берет все,
       для классов с количеством > max_per_class берет случайные max_per_class"""
    print(f"\n{'='*50}")
    print(f"🔍 ФИЛЬТРАЦИЯ {split_name.upper()}")
    print(f"{'='*50}")
    print(f"   Максимум на класс: {max_per_class} изображений")
    print(f"   Всего изображений: {len(image_files)}")
    
    # Собираем все изображения по классам
    class_to_images = defaultdict(list)
    
    # Сначала группируем изображения по классам
    print(f"\n   📁 Группировка изображений по классам...")
    for img_path in tqdm(image_files, desc=f"   Группировка {split_name}", unit="img"):
        label_name = img_path.stem + '.txt'
        source_label = source_labels_dir / label_name
        
        if not source_label.exists():
            continue
        
        with open(source_label, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        classes_in_image = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                classes_in_image.append(class_id)
        
        # Добавляем изображение в каждый класс, который в нем присутствует
        for class_id in classes_in_image:
            class_to_images[class_id].append(img_path)
    
    print(f"\n   📊 СТАТИСТИКА ПО КЛАССАМ ДО ФИЛЬТРАЦИИ:")
    print(f"   ┌{'─'*50}┐")
    for class_id in sorted(class_to_images.keys()):
        count = len(class_to_images[class_id])
        status = "✅" if count <= max_per_class else "⚠️"
        print(f"   │ {status} Класс {class_id:3d}: {count:5d} изображений", end="")
        if count > max_per_class:
            print(f" (будет уменьшено до {max_per_class})")
        else:
            print(f" (все будут взяты)")
    print(f"   └{'─'*50}┘")
    
    # Выбираем изображения
    selected_images = []
    final_counts = defaultdict(int)
    
    print(f"\n   🎯 ВЫБОРКА ИЗОБРАЖЕНИЙ:")
    for class_id, images in class_to_images.items():
        total_count = len(images)
        if total_count <= max_per_class:
            # Берем все изображения
            selected_images.extend(images)
            final_counts[class_id] = total_count
            print(f"      Класс {class_id}: взято ВСЕХ {total_count} изображений")
        else:
            # Берем случайные max_per_class изображений
            selected = random.sample(images, max_per_class)
            selected_images.extend(selected)
            final_counts[class_id] = max_per_class
            print(f"      Класс {class_id}: взято {max_per_class} из {total_count} (случайная выборка)")
    
    # Удаляем дубликаты (если изображение принадлежит нескольким классам)
    unique_selected = list(set(selected_images))
    duplicate_count = len(selected_images) - len(unique_selected)
    if duplicate_count > 0:
        print(f"\n   🔄 Удалено дубликатов: {duplicate_count} (изображения, принадлежащие нескольким классам)")
    
    print(f"\n   ✅ ИТОГО отобрано: {len(unique_selected)} уникальных изображений")
    
    return unique_selected, final_counts


def create_fixed_dataset(force_recreate=False, max_images=20000, max_per_class=500):
    """Создает уменьшенный датасет с исправленными class_id (все на 0)"""
    print("\n" + "="*60)
    print("🔧 ПОДГОТОВКА ДАТАСЕТА (исправление class_id)")
    print("="*60)
    
    # Исходный датасет
    source_dataset = Path(r"D:\kyrsa neroset\cat_detector\dataset\cat_detector")
    
    # Целевой датасет
    target_dataset = Path("dataset/train_detector")
    
    # Проверяем исходный датасет
    if not source_dataset.exists():
        print(f"❌ Исходный датасет не найден: {source_dataset}")
        return False
    
    # Проверяем существует ли уже целевой датасет
    if check_dataset_exists(target_dataset) and not force_recreate:
        print(f"\n✅ Датасет уже существует: {target_dataset.absolute()}")
        
        stats = {'train': 0, 'val': 0, 'test': 0}
        for split in ['train', 'val', 'test']:
            images_dir = target_dataset / split / 'images'
            if images_dir.exists():
                stats[split] = len(list(images_dir.glob('*.*')))
        
        print(f"\n📊 СТАТИСТИКА СУЩЕСТВУЮЩЕГО ДАТАСЕТА:")
        print(f"   Train:  {stats['train']} изображений")
        print(f"   Val:    {stats['val']} изображений")
        print(f"   Test:   {stats['test']} изображений")
        print(f"   Всего:  {sum(stats.values())} изображений")
        
        return True
    
    # Если датасета нет или нужно пересоздать
    if target_dataset.exists() and force_recreate:
        print(f"\n⚠️ Пересоздание датасета...")
        shutil.rmtree(target_dataset)
    
    print(f"\n📂 Исходный датасет: {source_dataset}")
    print(f"📂 Целевой датасет: {target_dataset.absolute()}")
    print(f"📊 Максимум на класс: {max_per_class} изображений (классы с меньшим количеством берутся целиком)")
    print(f"📊 Общий лимит: {max_images} изображений")
    
    # Собираем и фильтруем изображения по каждому split'у
    all_filtered_files = {}
    all_class_counts = {}
    
    for split in ['train', 'val', 'test']:
        source_images = source_dataset / split / 'images'
        source_labels = source_dataset / split / 'labels'
        
        if not source_images.exists():
            print(f"\n⚠️ Пропуск {split}: папка images не найдена")
            all_filtered_files[split] = []
            continue
        
        # Получаем все изображения
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(list(source_images.glob(ext)))
        
        if len(image_files) == 0:
            print(f"\n⚠️ Пропуск {split}: нет изображений")
            all_filtered_files[split] = []
            continue
        
        print(f"\n📸 {split.upper()}: исходно {len(image_files)} изображений")
        
        # Фильтруем по лимиту на класс (берем все для маленьких классов, max_per_class для больших)
        filtered_files, class_counts = filter_by_class_limit(image_files, source_labels, max_per_class, split)
        all_filtered_files[split] = filtered_files
        all_class_counts[split] = class_counts
    
    # Общее количество после фильтрации
    total_filtered = sum(len(files) for files in all_filtered_files.values())
    print(f"\n{'='*60}")
    print(f"📊 ИТОГО ПОСЛЕ ФИЛЬТРАЦИИ: {total_filtered} изображений")
    print(f"{'='*60}")
    
    # Если нужно дополнительно ограничить общее количество
    if total_filtered > max_images:
        print(f"\n⚠️ Превышен общий лимит ({total_filtered} > {max_images})")
        print(f"   Дополнительное уменьшение с сохранением пропорций...")
        
        # Сохраняем пропорции между split'ами
        proportions = {
            'train': len(all_filtered_files['train']) / total_filtered,
            'val': len(all_filtered_files['val']) / total_filtered,
            'test': len(all_filtered_files['test']) / total_filtered
        }
        
        print(f"\n   📊 Пропорции:")
        print(f"      Train: {proportions['train']:.1%}")
        print(f"      Val:   {proportions['val']:.1%}")
        print(f"      Test:  {proportions['test']:.1%}")
        
        samples_to_take = {}
        remaining = max_images
        
        for split in ['train', 'val', 'test']:
            if split == 'test':
                samples_to_take[split] = remaining
            else:
                take = int(max_images * proportions[split])
                samples_to_take[split] = min(take, len(all_filtered_files[split]))
                remaining -= samples_to_take[split]
        
        print(f"\n   🎯 Будет взято:")
        for split in ['train', 'val', 'test']:
            print(f"      {split.upper()}: {samples_to_take[split]} изображений")
        
        # Выбираем случайные изображения
        for split in ['train', 'val', 'test']:
            if len(all_filtered_files[split]) > samples_to_take[split]:
                all_filtered_files[split] = random.sample(all_filtered_files[split], samples_to_take[split])
        
        total_filtered = sum(len(files) for files in all_filtered_files.values())
        print(f"\n   ✅ После дополнительного уменьшения: {total_filtered} изображений")
    
    # Создаем структуру папок
    print("\n📁 Создание структуры папок...")
    for split in ['train', 'val', 'test']:
        (target_dataset / split / 'images').mkdir(parents=True, exist_ok=True)
        (target_dataset / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Статистика
    stats = {'train': 0, 'val': 0, 'test': 0}
    
    # Копируем отфильтрованные изображения
    print("\n" + "="*60)
    print("📸 КОПИРОВАНИЕ ИЗОБРАЖЕНИЙ И ИСПРАВЛЕНИЕ LABEL'ОВ")
    print("="*60)
    
    for split in ['train', 'val', 'test']:
        source_labels = source_dataset / split / 'labels'
        target_images = target_dataset / split / 'images'
        target_labels = target_dataset / split / 'labels'
        
        selected_files = all_filtered_files[split]
        
        if len(selected_files) == 0:
            print(f"\n⚠️ Пропуск {split}: 0 изображений для копирования")
            continue
        
        print(f"\n📁 {split.upper()} - копируется {len(selected_files)} изображений:")
        
        for img_path in tqdm(selected_files, desc=f"   Копирование {split}", unit="img"):
            # Копируем изображение
            target_img = target_images / img_path.name
            shutil.copy2(img_path, target_img)
            
            # Обрабатываем соответствующий label файл
            label_name = img_path.stem + '.txt'
            source_label = source_labels / label_name
            
            if source_label.exists():
                with open(source_label, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                
                fixed_lines = []
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) >= 5:
                        # Заменяем class_id на 0
                        parts[0] = '0'
                        fixed_lines.append(' '.join(parts) + '\n')
                
                target_label = target_labels / label_name
                with open(target_label, 'w', encoding='utf-8') as f:
                    f.writelines(fixed_lines)
            
            stats[split] += 1
    
    # Проверяем результат
    total_copied = sum(stats.values())
    if total_copied == 0:
        print("\n❌ НЕ УДАЛОСЬ СКОПИРОВАТЬ НИ ОДНОГО ФАЙЛА!")
        return False
    
    # Создаем data.yaml для YOLO
    data_config = {
        'path': str(target_dataset.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': 1,
        'names': ['cat']
    }
    
    data_yaml_path = target_dataset / 'data.yaml'
    with open(data_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    # Выводим статистику
    print("\n" + "="*60)
    print("✅ ДАТАСЕТ УСПЕШНО СОЗДАН!")
    print("="*60)
    print(f"\n📊 ИТОГОВАЯ СТАТИСТИКА:")
    print(f"   ┌{'─'*50}┐")
    print(f"   │ Train:  {stats['train']:6d} изображений")
    print(f"   │ Val:    {stats['val']:6d} изображений")
    print(f"   │ Test:   {stats['test']:6d} изображений")
    print(f"   ├{'─'*50}┤")
    print(f"   │ Всего:  {total_copied:6d} изображений")
    print(f"   └{'─'*50}┘")
    print(f"\n📁 Расположение: {target_dataset.absolute()}")
    
    return True


def train_model():
    """Обучение модели"""
    print("\n" + "="*60)
    print("🐱 ОБУЧЕНИЕ ДЕТЕКТОРА КОШЕК YOLO11m")
    print("="*60)
    
    # СОЗДАЕМ УМЕНЬШЕННЫЙ ДАТАСЕТ
    if not create_fixed_dataset(force_recreate=False, max_images=20000, max_per_class=500):
        print("\n❌ Ошибка при создании/проверке датасета")
        return None
    
    # ПРОВЕРЯЕМ СУЩЕСТВУЕТ ЛИ КОНФИГ
    config = load_config('detect_config.yaml')
    if config is None:
        config = create_detector_config()
    else:
        print(f"\n✅ Конфиг уже существует: detect_config.yaml")
    
    # Параметры обучения из конфига
    dataset_path = Path(config['paths']['dataset'])
    data_yaml = dataset_path / 'data.yaml'
    
    if not data_yaml.exists():
        print(f"❌ data.yaml не найден: {data_yaml}")
        return None
    
    model_size = config['train']['model_size']
    epochs = config['train']['epochs']
    batch_size = config['train']['batch_size']
    imgsz = config['train']['imgsz']
    patience = config['train']['patience']
    device = config['train']['device'] if torch.cuda.is_available() else 'cpu'
    workers = config['train']['workers']
    
    print(f"\n🚀 ПАРАМЕТРЫ ОБУЧЕНИЯ (из detect_config.yaml):")
    print(f"   Модель: YOLO11{model_size}")
    print(f"   Эпох: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Размер: {imgsz}")
    print(f"   Patience: {patience}")
    print(f"   Workers: {workers}")
    print(f"   Устройство: {device.upper()}")
    
    # Загрузка модели
    print(f"\n📥 Загрузка модели...")
    try:
        model = YOLO(f'yolo11{model_size}.pt')
    except:
        print("   ⚠️ YOLO11 не найдена, использую YOLOv8")
        model = YOLO(f'yolov8{model_size}.pt')
    
    # Запуск обучения
    print(f"\n🎯 НАЧАЛО ОБУЧЕНИЯ...")
    print("="*60)
    
    try:
        experiment_name = f'cat_detector_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        
        results = model.train(
            data=str(data_yaml),
            epochs=20,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            patience=patience,
            workers=4,
            optimizer='AdamW',
            lr0=0.001,
            save=True,
            plots=True,
            project='runs/detect',
            name=experiment_name,
            verbose=True,
        )
        
        save_dir = Path('runs/detect') / experiment_name
        best_model = save_dir / 'weights' / 'best.pt'
        
        if best_model.exists():
            config['model'] = str(best_model)
            save_config(config, 'detect_config.yaml')
            
            with open('best_cat_detector.txt', 'w', encoding='utf-8') as f:
                f.write(str(best_model))
            
            print("\n" + "="*60)
            print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
            print("="*60)
            print(f"\n📁 Модель сохранена: {best_model}")
            
            print("\n📊 ВАЛИДАЦИЯ НА TEST ВЫБОРКЕ:")
            val_results = model.val(data=str(data_yaml), split='test')
            if val_results and hasattr(val_results, 'box'):
                print(f"   mAP50: {val_results.box.map50:.4f}")
                print(f"   mAP50-95: {val_results.box.map:.4f}")
                print(f"   Precision: {val_results.box.mp:.4f}")
                print(f"   Recall: {val_results.box.mr:.4f}")
            
            return best_model
        else:
            print("\n❌ Модель не найдена после обучения")
            return None
            
    except KeyboardInterrupt:
        print("\n\n🛑 Обучение прервано пользователем")
        return None
    except Exception as e:
        print(f"\n❌ Ошибка обучения: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║     🐱 ДЕТЕКТОР КОШЕК YOLO11m 🐱                        ║
║                                                          ║
║  Фильтрация: макс 500 изображений на класс              ║
║  (классы с меньшим количеством берутся целиком)         ║
║  Общий лимит: 20,000 изображений                        ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--detect' and len(sys.argv) > 2:
            if not os.path.exists('best_cat_detector.txt'):
                print("❌ Модель не найдена. Сначала обучите: python detector.py")
                return
            
            with open('best_cat_detector.txt', 'r', encoding='utf-8') as f:
                model_path = f.read().strip()
            
            if not os.path.exists(model_path):
                print(f"❌ Модель не найдена: {model_path}")
                return
            
            from ultralytics import YOLO
            import cv2
            
            print(f"\n🔍 Детекция на изображении: {sys.argv[2]}")
            model = YOLO(model_path)
            results = model(sys.argv[2], conf=0.25)
            
            for r in results:
                boxes = len(r.boxes) if r.boxes else 0
                print(f"\n✅ Найдено кошек: {boxes}")
                
                if boxes > 0:
                    img = r.plot()
                    output = f"result_{Path(sys.argv[2]).stem}.jpg"
                    cv2.imwrite(output, img)
                    print(f"📸 Результат сохранен: {output}")
                else:
                    print(f"\n⚠️ Кошки не найдены")
            return
    
    print("\n🚀 Начинаем подготовку и обучение...")
    model = train_model()
    
    if model:
        print("\n✨ Модель готова к использованию!")
        print("\n📝 КОМАНДЫ:")
        print("   Обучение:     python detector.py")
        print("   Детекция:     python detector.py --detect photo.jpg")
        print("\n💡 НАСТРОЙКИ ФИЛЬТРАЦИИ:")
        print("   • Максимум на класс: 500 изображений")
        print("   • Классы с меньшим количеством берутся целиком")
        print("   • Общий лимит: 20,000 изображений")
        print("   • Размер: 416 (было 512)")
        print("   • Эпохи: 50 (было 150)")


if __name__ == "__main__":
    main()