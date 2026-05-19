import sys
import os
import cv2
import time
from pathlib import Path
from datetime import timedelta
from collections import deque

from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO

DARK_STYLE = """
QMainWindow { background-color: #1e1e1e; }
QWidget { background-color: #2d2d2d; color: #ffffff; font-size: 12px; }
QLabel { color: #ffffff; font-size: 12px; }
QPushButton {
    background-color: #3c3c3c; border: 1px solid #555; border-radius: 5px;
    padding: 5px 10px; font-size: 12px; font-weight: bold; color: #ffffff;
}
QPushButton:hover { background-color: #4a4a4a; border-color: #777; }
QPushButton:pressed { background-color: #2a2a2a; }
QPushButton:disabled { background-color: #2a2a2a; color: #666; }
QGroupBox {
    font-weight: bold; border: 2px solid #555; border-radius: 8px;
    margin-top: 8px; padding-top: 8px; font-size: 13px; color: #ffffff;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px 0 5px; color: #00ff88; }
QProgressBar {
    border: 1px solid #555; border-radius: 5px; text-align: center;
    color: #ffffff; background-color: #3c3c3c; font-size: 11px;
}
QProgressBar::chunk { background-color: #00ff88; border-radius: 4px; }
QListWidget {
    background-color: #1e1e1e; border: 1px solid #555;
    border-radius: 5px; font-size: 12px; color: #ffffff;
}
QListWidget::item { padding: 8px; border-bottom: 1px solid #444; }
QListWidget::item:selected { background-color: #3c3c3c; }
QScrollBar:vertical {
    border: none; background-color: #2d2d2d; width: 8px; border-radius: 4px;
}
QScrollBar::handle:vertical { background-color: #555; border-radius: 4px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background-color: #777; }
QLabel#status_label {
    background-color: #1e1e1e; padding: 8px; border-radius: 5px;
    font-size: 12px; color: #00ff88;
}
QLabel#title_label {
    font-size: 14px; font-weight: bold; color: #00ff88; padding: 5px;
}
"""

class VideoProcessor(QThread):
    frame_processed = pyqtSignal(object, list, int, int, int, float)
    processing_finished = pyqtSignal()
    error_occurred = pyqtSignal(str)
    progress_update = pyqtSignal(int, int)
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.detector = None
        self.classifier = None
        self.breeds = {}
        self.running = False
        self.paused = False
        self.detection_history = {}
        
    def setup_models(self, detector_path, classifier_path):
        try:
            if not os.path.exists(detector_path):
                self.error_occurred.emit(f"Файл детектора не найден:\n{detector_path}")
                return False
            if not os.path.exists(classifier_path):
                self.error_occurred.emit(f"Файл классификатора не найден:\n{classifier_path}")
                return False
                
            self.detector = YOLO(detector_path)
            self.classifier = YOLO(classifier_path)
            self.breeds = self.classifier.names
            return True
        except Exception as e:
            self.error_occurred.emit(f"Ошибка загрузки моделей: {str(e)}")
            return False
    
    def set_video(self, video_path):
        self.video_path = video_path
        
    def stop(self):
        self.running = False
        
    def toggle_pause(self):
        self.paused = not self.paused
        
    def _get_detection_id(self, x1, y1, x2, y2):
        return (x1 // 10, y1 // 10, x2 // 10, y2 // 10)
    
    def _get_stable_breed(self, detection_id):
        if detection_id not in self.detection_history:
            return None, 0.0
        
        history = self.detection_history[detection_id]
        if len(history) < 2:
            return None, 0.0
        
        breed_counts = {}
        for breed, conf in history:
            breed_counts[breed] = breed_counts.get(breed, 0) + 1
        
        best_breed = max(breed_counts.items(), key=lambda x: x[1])[0]
        max_count = breed_counts[best_breed]
        
        if max_count >= 2:
            avg_conf = sum(conf for b, conf in history if b == best_breed) / max_count
            return best_breed, avg_conf
        
        return None, 0.0
        
    def run(self):
        if not self.video_path or not self.detector:
            self.error_occurred.emit("Видео или модели не загружены")
            return
            
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_occurred.emit("Не удалось открыть видео")
            return
            
        self.running = True
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frame_count = 0
        high_confidence_detections = []
        last_detection_time = {}
        start_time = time.time()
        self.detection_history.clear()
        
        while self.running and frame_count < total_frames:
            if not self.paused:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                current_time = frame_count / fps if fps > 0 else 0
                
                results = self.detector(frame, conf=0.5)
                current_detections = {}
                
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            det_id = self._get_detection_id(x1, y1, x2, y2)
                            cropped = frame[y1:y2, x1:x2]
                            
                            if cropped.size > 0:
                                cls_res = self.classifier(cropped, conf=0.5)
                                for cr in cls_res:
                                    if cr.probs is not None:
                                        top1 = int(cr.probs.top1)
                                        conf = float(cr.probs.top1conf)
                                        breed = self.breeds[top1]
                                        current_detections[det_id] = (breed, conf, x1, y1, x2, y2)
                                        
                                        if det_id not in self.detection_history:
                                            self.detection_history[det_id] = deque(maxlen=6)
                                        self.detection_history[det_id].append((breed, conf))
                                        break
                
                for det_id in list(self.detection_history.keys()):
                    if det_id not in current_detections:
                        del self.detection_history[det_id]
                
                cats = []
                for det_id, (breed, conf, x1, y1, x2, y2) in current_detections.items():
                    stable_breed, stable_conf = self._get_stable_breed(det_id)
                    
                    if stable_breed:
                        breed, conf = stable_breed, stable_conf
                        if conf > 0.7 and (breed not in last_detection_time or current_time - last_detection_time.get(breed, 0) > 2):
                            high_confidence_detections.append({
                                'time': current_time,
                                'time_str': str(timedelta(seconds=int(current_time))),
                                'breed': breed,
                                'confidence': conf,
                                'frame': frame_count
                            })
                            last_detection_time[breed] = current_time
                        cats.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'breed': breed, 'conf': conf, 'stable': True})
                    else:
                        cats.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'breed': None, 'conf': conf, 'stable': False})
                
                display_frame = frame.copy()
                for cat in cats:
                    color = (0, 255, 0) if cat['stable'] else (100, 100, 100)
                    cv2.rectangle(display_frame, (cat['x1'], cat['y1']), (cat['x2'], cat['y2']), color, 2)
                    
                    if cat['stable'] and cat['breed']:
                        label = f"{cat['breed']}: {cat['conf']:.0%}"
                        font = cv2.FONT_HERSHEY_DUPLEX
                        (text_w, text_h), _ = cv2.getTextSize(label, font, 0.8, 2)
                        text_x, text_y = cat['x1'], cat['y1'] - 5
                        if text_y - text_h < 0:
                            text_y = cat['y2'] + text_h + 5
                        
                        cv2.rectangle(display_frame, (text_x - 3, text_y - text_h - 3), (text_x + text_w + 3, text_y + 3), (255, 255, 255), -1)
                        cv2.putText(display_frame, label, (text_x, text_y), font, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
                
                elapsed = time.time() - start_time
                fps_processing = frame_count / elapsed if elapsed > 0 else 0
                
                cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Stable Cats: {sum(1 for c in cats if c['stable'])}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(display_frame, f"FPS: {fps_processing:.1f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                self.frame_processed.emit(display_frame, high_confidence_detections, frame_count, total_frames, sum(1 for c in cats if c['stable']), fps_processing)
                self.progress_update.emit(frame_count, total_frames)
            else:
                self.msleep(100)
        
        cap.release()
        self.processing_finished.emit()


class CatDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.processor = VideoProcessor()
        self.detection_timeline = []
        
        self.detector_path = r"D:\kyrsa neroset\cat_detector\runs\detect\runs\detect\cat_detector_20260511_111511\weights\best.pt"
        self.classifier_path = r"D:\kyrsa neroset\cat_detector\runs\classify\runs\classify\cat_breed_classifier_l_10breeds_20260512_140454\weights\best.pt"
        
        self.init_ui()
        self.connect_signals()
        
    def init_ui(self):
        self.setWindowTitle("Cat Breed Detection")
        self.setGeometry(50, 50, 1200, 700)
        self.setStyleSheet(DARK_STYLE)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(700, 500)
        self.video_label.setStyleSheet("border: 2px solid #555; background-color: #000; border-radius: 5px;")
        self.video_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.video_label)
        
        controls_layout = QHBoxLayout()
        self.btn_open_video = QPushButton("ВЫБРАТЬ ВИДЕО")
        self.btn_open_video.clicked.connect(self.open_video)
        self.btn_start = QPushButton("СТАРТ")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self.start_processing)
        self.btn_pause = QPushButton("ПАУЗА")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop = QPushButton("СТОП")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_processing)
        
        for btn in [self.btn_open_video, self.btn_start, self.btn_pause, self.btn_stop]:
            controls_layout.addWidget(btn)
        left_layout.addLayout(controls_layout)
        
        self.progress_bar = QProgressBar()
        left_layout.addWidget(self.progress_bar)
        
        right_panel = QWidget()
        right_panel.setMaximumWidth(400)
        right_layout = QVBoxLayout(right_panel)
        
        title_label = QLabel("CAT BREED DETECTION")
        title_label.setObjectName("title_label")
        title_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(title_label)
        
        stats_group = QGroupBox("СТАТИСТИКА")
        stats_layout = QVBoxLayout()
        self.stats_labels = {}
        for key, label in [("video_name", "ВИДЕО:"), ("total_frames", "ВСЕГО КАДРОВ:"), 
                          ("processed_frames", "ОБРАБОТАНО:"), ("cats_detected", "СТАБИЛЬНЫХ ДЕТЕКЦИЙ:"),
                          ("high_conf", "ВЫСОКАЯ УВЕРЕННОСТЬ:"), ("fps_current", "ТЕКУЩИЙ FPS:")]:
            frame = QFrame()
            frame.setStyleSheet("background-color: #3c3c3c; border-radius: 3px;")
            layout = QHBoxLayout(frame)
            label_widget = QLabel(label)
            label_widget.setStyleSheet("font-weight: bold; color: #00ff88;")
            value_widget = QLabel("-")
            value_widget.setAlignment(Qt.AlignRight)
            layout.addWidget(label_widget)
            layout.addWidget(value_widget)
            stats_layout.addWidget(frame)
            self.stats_labels[key] = value_widget
        
        stats_group.setLayout(stats_layout)
        right_layout.addWidget(stats_group)
        
        timeline_group = QGroupBox("ТАЙМИНГ ДЕТЕКЦИЙ")
        timeline_layout = QVBoxLayout()
        self.timeline_list = QListWidget()
        self.timeline_list.setMinimumHeight(350)
        timeline_layout.addWidget(self.timeline_list)
        timeline_group.setLayout(timeline_layout)
        right_layout.addWidget(timeline_group)
        
        self.status_label = QLabel("ГОТОВ К РАБОТЕ")
        self.status_label.setObjectName("status_label")
        self.status_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.status_label)
        
        main_layout.addWidget(left_panel, 2)
        main_layout.addWidget(right_panel, 1)
        
        self.current_video_path = None
        
    def connect_signals(self):
        self.processor.frame_processed.connect(self.update_frame)
        self.processor.processing_finished.connect(self.on_processing_finished)
        self.processor.error_occurred.connect(self.on_error)
        self.processor.progress_update.connect(self.update_progress)
        
    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите видео", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.ts *.m2ts *.mts);;All Files (*.*)")
        if file_path:
            self.current_video_path = file_path
            self.processor.set_video(file_path)
            self.btn_start.setEnabled(True)
            self.status_label.setText(f"ВИДЕО: {Path(file_path).name}")
            self.stats_labels["video_name"].setText(Path(file_path).name)
            
            cap = cv2.VideoCapture(file_path)
            self.stats_labels["total_frames"].setText(str(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
            ret, frame = cap.read()
            if ret:
                self.display_frame(frame)
            cap.release()
            
    def start_processing(self):
        if not self.current_video_path:
            QMessageBox.warning(self, "Ошибка", "Сначала выберите видео")
            return
            
        self.status_label.setText("ЗАГРУЗКА МОДЕЛЕЙ...")
        if not self.processor.setup_models(self.detector_path, self.classifier_path):
            return
            
        self.processor.start()
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.detection_timeline.clear()
        self.timeline_list.clear()
        self.status_label.setText("ОБРАБОТКА ВИДЕО...")
        
    def toggle_pause(self):
        self.processor.toggle_pause()
        self.btn_pause.setText("ПРОДОЛЖИТЬ" if self.processor.paused else "ПАУЗА")
        self.status_label.setText("НА ПАУЗЕ" if self.processor.paused else "ОБРАБОТКА ВИДЕО...")
            
    def stop_processing(self):
        self.processor.stop()
        self.processor.wait()
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.status_label.setText("ОБРАБОТКА ОСТАНОВЛЕНА")
        
    def update_frame(self, frame, detections, frame_count, total_frames, cats_count, fps):
        self.display_frame(frame)
        self.stats_labels["processed_frames"].setText(f"{frame_count}/{total_frames}")
        self.stats_labels["cats_detected"].setText(str(cats_count))
        self.stats_labels["high_conf"].setText(str(len(detections)))
        self.stats_labels["fps_current"].setText(f"{fps:.1f}")
        self.detection_timeline = detections
        self.update_timeline_display()
            
    def update_timeline_display(self):
        self.timeline_list.clear()
        for idx, det in enumerate(self.detection_timeline):
            item = QListWidgetItem(f"{det['time_str']}  |  {det['breed']}  |  {int(det['confidence'] * 100)}%")
            if det['confidence'] > 0.9:
                item.setForeground(QColor(100, 255, 100))
            elif det['confidence'] > 0.8:
                item.setForeground(QColor(150, 255, 150))
            else:
                item.setForeground(QColor(255, 200, 100))
            if idx == len(self.detection_timeline) - 1:
                font = QFont()
                font.setBold(True)
                item.setFont(font)
            self.timeline_list.addItem(item)
        if self.timeline_list.count() > 0:
            self.timeline_list.scrollToBottom()
            
    def update_progress(self, current, total):
        if total > 0:
            self.progress_bar.setValue(int((current / total) * 100))
            
    def on_processing_finished(self):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.status_label.setText("ОБРАБОТКА ЗАВЕРШЕНА")
        QMessageBox.information(self, "Завершено", f"Обработка завершена!\nСтабильных детекций: {len(self.detection_timeline)}")
            
    def on_error(self, error_msg):
        QMessageBox.critical(self, "Ошибка", error_msg)
        self.status_label.setText(f"ОШИБКА: {error_msg[:40]}")
        
    def display_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        qt_image = QImage(rgb_frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_image.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))

def main():
    app = QApplication(sys.argv)
    window = CatDetectionApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()