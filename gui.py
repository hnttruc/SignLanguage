
import sys
import os
import cv2
import numpy as np
import torch
import pickle
import mediapipe as mp
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import json
import time
import threading
from gtts import gTTS
import pygame
import uuid
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "st_gcn")))
from st_gcn.net.st_gcn import Model
from st_gcn.net.utils.graph import Graph

# --- Config ---
# === Config ===
LABEL_MAP_PATH = "label_map.pkl"
LABEL2TEXT_PATH = "label2text.json"
MODEL_PATH = "epoch80_model.pt"
NUM_FRAME = 30
last_word = ""
tts_busy = False

# --- Load label map ---
with open(LABEL_MAP_PATH, 'rb') as f:
    label_map = pickle.load(f)
id2label = {v: k for k, v in label_map.items()}

# --- label2text ---
if not os.path.exists(LABEL2TEXT_PATH):
    label2text = {k: k for k in label_map.keys()}
    with open(LABEL2TEXT_PATH, 'w', encoding='utf-8') as f:
        json.dump(label2text, f, ensure_ascii=False, indent=2)
else:
    with open(LABEL2TEXT_PATH, 'r', encoding='utf-8') as f:
        label2text = json.load(f)

# --- TTS với pygame ---
def speak(text, gui=None):
    def _speak():
        global tts_busy
        try:
            tts_busy = True
            start_tts = time.time()
            if gui:
                gui.status_label.config(text=f"🔊 Đang phát âm: {text}", fg="blue")

            # Thư mục chứa file tạm
            os.makedirs("temp_audio", exist_ok=True)
            filename = os.path.join("temp_audio", f"{uuid.uuid4().hex}.mp3")

            # Tạo file mp3
            tts = gTTS(text=text, lang='vi')
            tts.save(filename)

            # Nếu mixer đang mở thì quit trước
            if pygame.mixer.get_init():
                pygame.mixer.quit()

            pygame.mixer.init()
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()

            # Chờ phát xong
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

            pygame.mixer.music.stop()
            pygame.mixer.quit()

            # THAY VÌ xoá ngay → chỉ đánh dấu để xoá sau
            threading.Timer(2.0, lambda: os.remove(filename) if os.path.exists(filename) else None).start()

        except Exception as e:
            print("TTS error:", e)

        finally:
            tts_busy = False
            if gui:
                gui.status_label.config(text="🕒 Sẵn sàng", fg="gray")
                gui.last_speak_latency = (time.time() - start_tts) * 1000

    threading.Thread(target=_speak, daemon=True).start()


# --- MediaPipe ---
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
def extract_keypoints(frame, pose, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_result = pose.process(rgb)
    hands_result = hands.process(rgb)
    keypoints = []
    if pose_result.pose_landmarks:
        keypoints.extend([[lm.x, lm.y, lm.z] for lm in pose_result.pose_landmarks.landmark])
    else:
        keypoints.extend([[0, 0, 0]] * 33)
    left_hand = right_hand = None
    if hands_result.multi_hand_landmarks and hands_result.multi_handedness:
        for lm, handedness in zip(hands_result.multi_hand_landmarks, hands_result.multi_handedness):
            if handedness.classification[0].label == 'Left':
                left_hand = lm
            elif handedness.classification[0].label == 'Right':
                right_hand = lm
    keypoints.extend([[lm.x, lm.y, lm.z] for lm in left_hand.landmark] if left_hand else [[0, 0, 0]] * 21)
    keypoints.extend([[lm.x, lm.y, lm.z] for lm in right_hand.landmark] if right_hand else [[0, 0, 0]] * 21)
    return np.array(keypoints), sum([left_hand is not None, right_hand is not None])
def hands_are_down(keypoints, threshold=0.1):
    """
    Kiểm tra nếu cả 2 tay đã hạ hoặc không hiện diện rõ.
    """
    if keypoints is None or keypoints.shape[0] < 33:
        return True
    left_wrist = keypoints[15]
    right_wrist = keypoints[16]
    left_shoulder = keypoints[11]
    right_shoulder = keypoints[12]
    # Nếu điểm có visibility thấp (z hoặc tọa độ gần 0) → xem như không thấy
    def is_valid(kp):
        return not (kp[0] == 0 and kp[1] == 0 and kp[2] == 0)
    def is_down(wrist, shoulder):
        return wrist[1] > shoulder[1] + threshold
    # Nếu không thấy tay => return True (tay đã hạ hoặc ra ngoài khung hình)
    if not is_valid(left_wrist) or not is_valid(right_wrist):
        return True
    return is_down(left_wrist, left_shoulder) and is_down(right_wrist, right_shoulder)

def preprocess(x):
    mask = (x == 0).all(axis=0, keepdims=True)
    x = np.where(mask, 1e-5, x)
    center = x[:, :, 0:1, :]
    x = x - center
    max_val = np.max(x, axis=(1, 2, 3), keepdims=True)
    min_val = np.min(x, axis=(1, 2, 3), keepdims=True)
    return (x - min_val) / (max_val - min_val + 1e-6)

# --- Load model ---
graph = Graph(layout='sign_language_75', strategy='spatial')
model = Model(
    in_channels=3,
    num_class=len(label_map),
    edge_importance_weighting=True,
    graph_args={'layout': 'sign_language_75', 'strategy': 'spatial'}
)
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

# === GUI App ===
class SignApp:
    def __init__(self):
        self.pose = mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands = mp_hands.Hands(max_num_hands=2, model_complexity=0, min_detection_confidence=0.5)

        self.root = tk.Tk()
        self.root.title("Nhận dạng Ngôn ngữ Ký hiệu ST-GCN")
        self.root.geometry("900x700")

        self.label_output = tk.Label(self.root, text="Từ nhận dạng: ---", font=("Arial", 40))
        self.label_output.pack(pady=10)

        self.text_sentence = tk.Text(self.root, height=3, font=("Arial", 16))
        self.text_sentence.pack(pady=10)

        self.status_label = tk.Label(self.root, text="🕒 Sẵn sàng", font=("Arial", 14), fg="gray")
        self.status_label.pack(pady=5)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)

        ttk.Button(button_frame, text="🎥 Bắt đầu", command=self.start_camera).pack(side=tk.LEFT, padx=10)
        ttk.Button(button_frame, text="⏹️ Dừng", command=self.stop_camera).pack(side=tk.LEFT, padx=10)
        ttk.Button(button_frame, text="🔊 Đọc Câu", command=self.read_sentence).pack(side=tk.LEFT, padx=10)
        ttk.Button(button_frame, text="🧹 Xóa Câu", command=self.clear_sentence).pack(side=tk.LEFT, padx=10)

        self.canvas = tk.Label(self.root)
        self.canvas.pack()
        self.pred_history = []
        self.confirm_threshold = 0  # hoặc giá trị tùy bạn muốn
        self.waiting_for_hand = False  # chờ tay mới để thu tiếp

        self.cap = None
        self.sequence = []
        self.running = False
        self.prev_frame_times = []
        self.last_detect_latency = 0
        self.last_speak_latency = 0
        self.last_pred_time = 0
        self.pred_interval = 0.3
        self.missing_hand_count = 0
        self.missing_hand_threshold = 10
        self.pred_history = []  # để lưu 5 dự đoán gần nhất
        self.last_word = ""  # để nhớ từ cuối cùng đã hiển thị

    def run_model_in_background(self, data_tensor):
        with torch.no_grad():
            t0 = time.time()
            out = model(data_tensor)
            prob = torch.nn.functional.softmax(out, dim=1)
            pred = prob.argmax(dim=1).item()
            conf = prob[0, pred].item() * 100  # confidence
            self.last_detect_latency = (time.time() - t0) * 1000

        label = id2label[pred]
        word = label2text.get(label, label)
        if word != self.last_word:
            self.label_output.config(text=f"{word} ({conf:.1f}%)")
            self.text_sentence.insert(tk.END, word + ' ')
            self.last_word = word
            # GỌI TTS ngay sau khi nhận dạng
            speak(word, self)

    def start_camera(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 420)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 340)

        if not self.cap.isOpened():
            return
        self.running = True
        self.sequence = []
        self.last_pred_time = 0
        self.process_frames()

    def stop_camera(self):
        self.sequence.clear()
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.canvas.imgtk = None
        self.status_label.config(text="🛑 Đã dừng", fg="red")

    def process_frames(self):
        if not self.running or not self.cap or not self.cap.isOpened():
            return
        # === Đọc và lật frame ===
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(30, self.process_frames)
            return
        frame = cv2.flip(frame, 1)
        # === Trích xuất keypoint ===
        keypoints, hand_count = extract_keypoints(frame, self.pose, self.hands)
        now = time.time()
        # Nếu có tay hiện diện (ít nhất 1 bàn tay)
        if hand_count >= 1:
            self.missing_hand_count = 0  # reset bộ đếm mất tay

            if self.waiting_for_hand:
                self.waiting_for_hand = False
                self.sequence.clear()
                self.status_label.config(text="Bắt đầu thu", fg="green")

            self.sequence.append(keypoints)
            if len(self.sequence) > 30:
                self.sequence.pop(0)

            self.status_label.config(text=f"Đang thu ({len(self.sequence)} frame)", fg="green")

            if len(self.sequence) >=30 and not self.waiting_for_hand and (
                    now - self.last_pred_time) > self.pred_interval:
                self.last_pred_time = now
                self.status_label.config(text="Đang nhận dạng...", fg="orange")

                data = np.stack(self.sequence[-30:]).transpose(2, 0, 1)[..., np.newaxis]
                data_tensor = torch.from_numpy(preprocess(data)).unsqueeze(0).float()

                threading.Thread(
                    target=self.run_model_in_background,
                    args=(data_tensor,),
                    daemon=True
                ).start()
                self.waiting_for_hand = True
        else:
            self.missing_hand_count += 1
            if self.missing_hand_count >= self.missing_hand_threshold:
                self.sequence.clear()
                self.waiting_for_hand = True
                self.status_label.config(text="Vui lòng thực hiện động tác", fg="red")

        # === Hiển thị ảnh ===
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (540, 540))
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(img))
        self.canvas.configure(image=imgtk)
        self.canvas.imgtk = imgtk

        # === Cập nhật FPS ===
        self.prev_frame_times.append(now)
        if len(self.prev_frame_times) > 30:
            self.prev_frame_times.pop(0)
        fps = len(self.prev_frame_times) / (self.prev_frame_times[-1] - self.prev_frame_times[0]) if len(
            self.prev_frame_times) >= 2 else 0
        self.root.title(
            f"CTR-GCN | FPS: {fps:.2f} | Nhận dạng: {self.last_detect_latency:.0f}ms | TTS: {self.last_speak_latency:.0f}ms")
        # === Lặp lại sau 30ms ===
        self.root.after(30, self.process_frames)

    def read_sentence(self):
        text = self.text_sentence.get("1.0", tk.END).strip()
        if text:
            speak(text, self)

    def clear_sentence(self):
        global last_word
        self.text_sentence.delete("1.0", tk.END)
        self.label_output.config(text="Từ nhận dạng: ---")
        self.status_label.config(text="🕒 Sẵn sàng", fg="gray")
        last_word = ""
    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    app = SignApp()
    app.run()


