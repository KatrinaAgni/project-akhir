import cv2
import math
from ultralytics import YOLO

# Load model
model = YOLO("model/best.pt")

# --- KONFIGURASI "TENGAH-TENGAH" ---
MIN_BOX_HEIGHT = 100      # Objek kecil/jauh diabaikan
VIOLATION_THRESHOLD = 20  # Harus konsisten gak pake helm 20 frame baru divonis (sekitar 0.5 detik)
SAFE_DISTANCE = 150       # Jarak Helm ke Motor (diketatin dikit dari 180 biar ga nyolong helm orang lain)

# Dictionary untuk menyimpan "violation_streak" (Counter) setiap motor
# Format: { track_id: jumlah_frame_tanpa_helm }
violation_counters = {} 

# Set untuk mencatat siapa yang SUDAH divonis (biar notifikasinya gak spam)
confirmed_violators = set()

def get_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2)//2, (y1 + y2)//2)

def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. NAIKKAN CONFIDENCE SEDIKIT (0.35)
        # Biar benda aneh gak dianggap helm, tapi helm asli tetap kebaca
        results = model.track(frame, persist=True, conf=0.35, verbose=False)

        motors_map = {}
        persons_list = []
        helmets_list = []

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().tolist()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            cls_ids = results[0].boxes.cls.int().cpu().tolist()

            for box, t_id, c_id in zip(boxes, track_ids, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                h = y2 - y1
                cls_name = model.names[c_id].lower()

                # Filter objek jauh
                if h < MIN_BOX_HEIGHT and cls_name == "montor":
                    continue 

                if cls_name == "montor":
                    motors_map[t_id] = [x1, y1, x2, y2]
                elif cls_name == "orang":
                    persons_list.append([x1, y1, x2, y2])
                    # Visualisasi Orang (Hijau Tipis)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
                elif cls_name == "helm":
                    helmets_list.append([x1, y1, x2, y2])
                    # Visualisasi Helm (Biru)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # --- LOGIKA PENYEIMBANG ---
            for m_id, m_box in motors_map.items():
                m_center = get_center(m_box)

                # 1. Cek Apakah Ada Orang Naik Motor?
                person_nearby = False
                for p_box in persons_list:
                    if distance(m_center, get_center(p_box)) < SAFE_DISTANCE:
                        person_nearby = True
                        break
                
                # Kalau motor parkir/kosong, RESET counter violation_streaknya biar adil
                if not person_nearby:
                    if m_id in violation_counters:
                        violation_counters[m_id] = 0 
                    continue 

                # 2. Cek Apakah Ada Helm?
                helmet_found = False
                for h_box in helmets_list:
                    h_center = get_center(h_box)
                    if distance(m_center, h_center) < SAFE_DISTANCE: 
                        helmet_found = True
                        break
                
                # 3. KEPUTUSAN (RESET vs TAMBAH violation_streak)
                if helmet_found:
                    # Kalo ada helm, kita "maafkan" semua violation_streak sebelumnya
                    # Jadi statusnya kembali bersih (Counter = 0)
                    violation_counters[m_id] = 0
                    
                    # Tandai AMAN di layar
                    cv2.rectangle(frame, (m_box[0], m_box[1]), (m_box[2], m_box[3]), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{m_id} AMAN", (m_box[0], m_box[1]-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    # Gak ada helm? Tambah counter
                    violation_counters[m_id] = violation_counters.get(m_id, 0) + 1
                    
                    # Ambil jumlah violation_streak saat ini
                    violation_streak = violation_counters[m_id]

                    # Kalo violation_streak sudah > 20 frame (konsisten gak pake), VONIS!
                    if violation_streak > VIOLATION_THRESHOLD:
                        confirmed_violators.add(m_id)
                        
                        # Tanda MERAH (Pelanggaran)
                        cv2.rectangle(frame, (m_box[0], m_box[1]), (m_box[2], m_box[3]), (0, 0, 255), 3)
                        cv2.putText(frame, f"PELANGGARAN {m_id}", (m_box[0], m_box[1]-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    else:
                        # Masih Warning (Kuning) - Sedang menghitung violation_streak
                        cv2.rectangle(frame, (m_box[0], m_box[1]), (m_box[2], m_box[3]), (0, 255, 255), 2)
                        cv2.putText(frame, f"Cek.. {violation_streak}", (m_box[0], m_box[1]-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        out.write(frame)

    cap.release()
    out.release()
    
    return len(confirmed_violators), 1