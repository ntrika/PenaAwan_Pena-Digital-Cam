import cv2
import numpy as np
import mediapipe as mp
import easyocr
import os
import pygame


# 1. PERSIAPAN AWAL (AUDIO & CNN)

# nyalain modul pemutar suara dari library pygame
pygame.mixer.init()

# setting folder tempat nyimpen file mp3 hasil deteksi huruf/angka
AUDIO_FOLDER = r"C:\Users\herika\OneDrive\Documents\1. KULIAH\PENGOLAHAN CITRA DIGITAL\Kelompok 4_UTS PCD\DRAW WITH CAM\audio"

# inisialisasi easyocr buat baca teks pake bahasa inggris, gpu dimatiin biar pake cpu aja
reader = easyocr.Reader(['en'], gpu=False)

# siapin modul mediapipe buat ngedeteksi tracking tangan dan tulang-tulang jarinya
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# setting mediapipe: maks 1 tangan aja yang dideteksi, tingkat sensitivitas (confidence) 70%
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
# nyalain kamera utama / webcam bawaan laptop
cap = cv2.VideoCapture(0)


# 2. VARIABEL PROGRAM

# variabel buat kanvas tempat coretan gambar tangan, awalnya kosong duls
drawing_canvas = None
# nyimpen koordinat titik koordinat tangan sebelumnya biar garisnya nyambung
prev_point = None
# status lagi ngegambar atau ga 
is_drawing = False
# ngitung berapa lama tangan diam/diangkat (buat timer otomatis proses ocr)
idle_frames = 0
# timer buat berapa lama teks hasil deteksi bakal muncul di layar
pesan_tampil = 0
# variabel penampung teks hasil tebakan easyocr
teks_terdeteksi = ""

# list buat nampung 5 riwayat teks terakhir yang berhasil ditebak
riwayat_deteksi = []

# default mode awal diset ke huruf kapital/kecil
mode_sekarang = "HURUF" 
# warna default kuas/brush di awal (warna hijau bgr)
brush_color = (0, 255, 0) 

# daftar pilihan warna kuas: merah, hijau, biru, kuning, hitam (hitamnya diset 10 biar ga dianggap background kosong)
warna_kiri = [(0,0,255), (0,255,0), (255,0,0), (0,255,255), (10,10,10)] 
nama_warna = ["Merah", "Hijau", "Biru", "Kuning", "Hitam"]


# 3. FUNGSI BANTUAN OCR CNN

# fungsi buat ngecek jari mana aja yang lagi berdiri/tegak ke atas
def fingers_up(landmarks):
    # cek jempol dulu (pake perbandingan koordinat x)
    fingers = [landmarks[4].x < landmarks[3].x]
    # cek 4 jari sisanya (telunjuk, tengah, manis, kelingking) pake perbandingan koordinat y
    for tip, pip in zip([8,12,16,20], [6,10,14,18]): 
        fingers.append(landmarks[tip].y < landmarks[pip].y)
    return fingers # ngasilin list isinya true/false untuk masing-masing jari

# fungsi inti buat memproses coretan di kanvas pake cnn easyocr
def proses_ocr_cnn(canvas, mode):
    # ubah gambar kanvas bgr ke grayscale (hitam putih abu-abu)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    # thresholding: naikin kontras, nilai di atas 5 jadi putih (255), sisanya hitam (0)
    _, thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
    
    # cari kontur/garis luar dari coretan tulisan yang ada di kanvas
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "" # kalau kanvas kosong ato ga ada kontur, lgsg batalin/balikin teks kosong

    # gabungin semua kontur yang ketemu biar tahu area total tulisan kita semana
    semua_titik = np.vstack(contours)
    # bikin kotak pembatas (bounding box) buat nyari koordinat x, y, lebar, tinggi tulisan
    x, y, w_box, h_box = cv2.boundingRect(semua_titik)
    
    # kasih jarak/space tambahan sebesar 30 piksel di sekeliling kotak tulisan biar ga terlalu ngepas
    margin = 30
    x_start = max(0, x - margin)
    y_start = max(0, y - margin)
    x_end = min(canvas.shape[1], x + w_box + margin)
    y_end = min(canvas.shape[0], y + h_box + margin)
    
    # potong gambar kanvas sesuai area kotak tulisan yang udah dikasih margin tadi
    potongan = thresh[y_start:y_end, x_start:x_end]
    
    # operasi morfologi (closing) buat nyambungin garis stroke yang putus-putus biar kebaca utuh
    kernel = np.ones((5, 5), np.uint8)
    potongan = cv2.morphologyEx(potongan, cv2.MORPH_CLOSE, kernel)

    # ambil ukuran tinggi dan lebar dari potongan gambar tulisan
    h_p, w_p = potongan.shape
    sisi_maks = max(h_p, w_p)
    if sisi_maks == 0: return ""
    
    # bikin kanvas kotak baru yang simetris (persegi) warna hitam
    kanvas_kotak = np.zeros((sisi_maks, sisi_maks), dtype=np.uint8)
    # hitung posisi tengah (offset) biar tulisan pas di tengah-tengah kanvas kotak baru
    offset_y = (sisi_maks - h_p) // 2
    offset_x = (sisi_maks - w_p) // 2
    kanvas_kotak[offset_y:offset_y+h_p, offset_x:offset_x+w_p] = potongan

    # resize gambar kotaknya jadi ukuran standar 120x120 piksel
    gambar_siap = cv2.resize(kanvas_kotak, (120, 120), interpolation=cv2.INTER_CUBIC)
    # tambahin bingkai hitam tebal 40 piksel di sekelilingnya biar ocr nya makin akurat nyari teks
    berbingkai = cv2.copyMakeBorder(gambar_siap, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)
    # invert warna (yang tadinya tulisan putih background hitam, dibalik jadi tulisan hitam background putih)
    inverted = cv2.bitwise_not(berbingkai) 
    # di-blur halus dikit pake gaussian blur biar pinggiran tulisan ga patah-patah/bepixel
    mulus = cv2.GaussianBlur(inverted, (3, 3), 0)

    # saring karakter yang boleh dibaca sama easyocr biar akurasinya makin tinggi sesuai mode
    if mode == "ANGKA":
        list_karakter = "0123456789"
    else:
        list_karakter = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    
    # proses scanning dan tebak gambar tulisan pake ai-cnn nya easyocr
    hasil = reader.readtext(mulus, allowlist=list_karakter, detail=0)
    
    # kalau si ai berhasil nemu teks tulisan, ambil karakter pertamanya terus balikin hasilnya
    if hasil:
        teks_bersih = hasil[0].strip()
        return teks_bersih[:1]
    return "" # balikin kosong klo gagal ngebaca


# 4. LOOP UTAMA

while True:
    # ambil satu frame gambar dari webcam
    ret, frame = cap.read()
    if not ret: break # keluar loop klo kamera error ato ga kebaca
    
    # balik frame kamera secara horizontal (biar kayak cermin, ga kebalik kanan kirinya)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # bikin kanvas kosong seukuran frame kamera pas program pertama kali jalan
    if drawing_canvas is None:
        drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # ubah format warna frame dari bgr (bawaan opencv) ke rgb (kebutuhan mediapipe)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # bikin latar belakang layar putih polos (buat nampilin kerangka tulang tangan kita)
    frame_bg = np.ones((h, w, 3), dtype=np.uint8) * 255 
    
    # suruh mediapipe mendeteksi posisi tangan di frame rgb tadi
    results = hands.process(rgb)
    jari_aktif = [False]*5 # reset status semua jari jadi kelipet/mati
    ix, iy = 0, 0 # reset koordinat ujung jari telunjuk

    # kalau ada tangan yang terdeteksi di kamera
    if results.multi_hand_landmarks:
        hand_lms = results.multi_hand_landmarks[0] # ambil data tangan pertama
        jari_aktif = fingers_up(hand_lms.landmark) # cek jari apa aja yang lagi berdiri
        
        # dapetin koordinat x dan y sesungguhnya dari ujung jari telunjuk (id landmark nomor 8)
        ix = int(hand_lms.landmark[8].x * w)
        iy = int(hand_lms.landmark[8].y * h)
        
        # gambar kerangka tangan (garis kelabu & titik merah) di atas background putih polos
        mp_drawing.draw_landmarks(frame_bg, hand_lms, mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0,0,255), thickness=4, circle_radius=4),
            mp_drawing.DrawingSpec(color=(120,120,120), thickness=2))
        
        # deteksi menu tombol warna di sebelah kiri (klo posisi telunjuk lagi ada di area x < 100)
        if ix < 100:
            idx_warna = iy // 80 # bagi posisi y dengan tinggi menu (80px) buat tahu warna mana yg dipilih
            if 0 <= idx_warna < len(warna_kiri): 
                brush_color = warna_kiri[idx_warna] # ganti warna kuas sesuai pilihan user

        # deteksi menu tombol ganti mode di area bawah layar (klo posisi y telunjuk > tinggi layar - 80px)
        if iy > h - 80:
            # cek klo telunjuk nekan tombol sebelah kiri bawah (mode huruf)
            if w//2 - 160 < ix < w//2 - 10:  
                mode_sekarang = "HURUF"
            # cek klo telunjuk nekan tombol sebelah kanan bawah (mode angka)
            elif w//2 + 10 < ix < w//2 + 160: 
                mode_sekarang = "ANGKA"

    # syarat boleh ngegambar: jari telunjuk & jari tengah harus berdiri, jempol manis kelingking harus kelipet
    kondisi_gambar = jari_aktif[1] and jari_aktif[2] and not any([jari_aktif[0], jari_aktif[3], jari_aktif[4]])
    
    # jalankan logika ngegambar kalau syaratnya terpenuhi dan koordinat telunjuknya valid
    if kondisi_gambar and ix and iy:
        if prev_point:
            # gambar garis tebal (ukuran 12) di kanvas dari titik sebelumnya ke titik telunjuk sekarang
            cv2.line(drawing_canvas, prev_point, (ix, iy), brush_color, 12) 
        prev_point = (ix, iy) # update titik lama pake koordinat sekarang
        is_drawing = True # set status lagi aktif ngegambar
        idle_frames = 0 # reset hitungan timer diam
    else:
        prev_point = None # putus sambungan garis klo posisi tangan berubah / ga pas syarat gambar
        if is_drawing:
            idle_frames += 1 # tambah terus hitungan frame diam selama tangan diangkat/ga ngegambar
            # kalau tangan didiemin/diangkat lebih dari 30 frame (setara ~1 detik)
            if idle_frames > 30: 
                # panggil fungsi ocr buat ngebaca tulisan di kanvas coretan kita
                teks_terdeteksi = proses_ocr_cnn(drawing_canvas, mode_sekarang)
                if teks_terdeteksi:
                    pesan_tampil = 60 # set durasi teks hasil tebakan tampil di layar (60 frame / ~2 detik)
                    
                    # rapihin teks keterangan mode buat dimasukkin ke panel list riwayat
                    nama_mode_rapi = "Huruf" if mode_sekarang == "HURUF" else "Angka"
                    riwayat_deteksi.insert(0, f"{nama_mode_rapi}: {teks_terdeteksi}") # masukkin ke urutan paling atas (index 0)
                    
                    # batas maksimal riwayat cuma nyimpen 5 item terbaru, klo lebih hapus yang paling bawah/lama
                    if len(riwayat_deteksi) > 5: 
                        riwayat_deteksi.pop() 
                    
                    # cari file audio .mp3 yang namanya cocok ama huruf/angka hasil tebakan ocr tadi
                    audio_path = os.path.join(AUDIO_FOLDER, f"{teks_terdeteksi.upper()}.mp3")
                    if os.path.exists(audio_path):
                        pygame.mixer.music.load(audio_path) # load audionya
                        pygame.mixer.music.play() # putar suaranya lewat speaker
                
                # bersihin/hapus kanvas coretan jadi hitam lagi biar bisa dipake nulis ulang dari nol
                drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8) 
                is_drawing = False # matikan status ngegambar

    # proses penyamaran/masking gambar: ambil coretan di kanvas yang nilainya >= 5 buat digabung ke layar utama
    mask_canvas = cv2.cvtColor(drawing_canvas, cv2.COLOR_BGR2GRAY) >= 5
    output = frame_bg.copy()
    output[mask_canvas] = drawing_canvas[mask_canvas] # tumpuk coretan warna-warni ke atas background putih

    # ==========================================
    # 5. UI LAYOUT & PANEL RIWAYAT BARU
    # ==========================================
    # tulisan judul nama kelompok di bagian atas tengah layar
    cv2.putText(output, "Kelompok 4", (w//2 - 80, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,0), 2)

    # bikin kotak latar belakang menu palet warna di sebelah kiri (warna abu-abu muda)
    cv2.rectangle(output, (0, 0), (100, h), (235, 235, 235), -1) 
    for i, warna in enumerate(warna_kiri):
        y_pos = i * 80 + 40 # hitung posisi y masing-masing lingkaran warna biar berjejer ke bawah
        if brush_color == warna:
            # kasih lingkaran pembungkus abu-abu tebal sebagai tanda warna itu lagi aktif dipake
            cv2.circle(output, (50, y_pos), 25, (130, 130, 130), 3) 
        # gambar lingkaran pilihan warnanya (khusus hitam nilainya diubah visualnya biar keliatan di menu)
        cv2.circle(output, (50, y_pos), 20, (0,0,0) if warna == (1,1,1) or warna == (10,10,10) else warna, -1) 
        # cetak teks nama warnanya tepat di bawah lingkaran masing-masing
        cv2.putText(output, nama_warna[i], (25, y_pos + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)

    # set warna default tombol mode bawah (warna abu-abu biasa klo ga kepilih)
    warna_btn_huruf = (210, 210, 210)
    warna_btn_angka = (210, 210, 210)
    # ubah warna tombol jadi agak kemerahan/pink pastel klo modenya lagi aktif dipake
    if mode_sekarang == "HURUF": warna_btn_huruf = (203, 192, 255)
    if mode_sekarang == "ANGKA": warna_btn_angka = (203, 192, 255)

    # gambar bentuk tombol fisik & teks "MODE HURUF" di kiri bawah
    cv2.rectangle(output, (w//2 - 160, h - 80), (w//2 - 10, h - 20), warna_btn_huruf, -1)
    cv2.putText(output, "MODE HURUF", (w//2 - 145, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

    # gambar bentuk tombol fisik & teks "MODE ANGKA" di kanan bawah
    cv2.rectangle(output, (w//2 + 10, h - 80), (w//2 + 160, h - 20), warna_btn_angka, -1)
    cv2.putText(output, "MODE ANGKA", (w//2 + 25, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

    # kalau durasi pesan tampil masih aktif (> 0), cetak teks hasil ocr berukuran raksasa di tengah layar
    if pesan_tampil > 0:
        display_color = (0,0,0) if brush_color == (10,10,10) else brush_color
        # cetak teks bayangan luar (stroke tebal warna sesuai warna kuas)
        cv2.putText(output, teks_terdeteksi, (w//2 - 40, h//2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 7, display_color, 22) 
        # cetak isi teks utama di dalamnya warna putih biar ada efek outline estetik
        cv2.putText(output, teks_terdeteksi, (w//2 - 40, h//2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 7, (255,255,255), 6) 
        pesan_tampil -= 1 # kurangi durasi frame biar teksnya bisa ilang sendiri nanti

    # GENERATE PANEL KANAN (RIWAYAT ESTETIK)
    lebar_panel = 180 # ukuran lebar ruang tambahan buat panel riwayat disamping kanan layar utama
    output_final = np.ones((h, w + lebar_panel, 3), dtype=np.uint8) * 255 # bikin background putih luas
    output_final[:, :w] = output # masukkin tampilan kamera utama kita ke sisi sebelah kiri
    
    # gambar kotak background panel riwayat warna putih abu-abu di sisi paling kanan
    cv2.rectangle(output_final, (w, 0), (w + lebar_panel, h), (248, 248, 248), -1)
    # kasih garis pembatas abu-abu vertikal biar rapi memisahkan area kamera dan panel riwayat
    cv2.line(output_final, (w, 0), (w, h), (210, 210, 210), 2) 
    # tulis judul panel "RIWAYAT" di bagian atas panel kanan
    cv2.putText(output_final, "RIWAYAT", (w + 40, 40), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0,0,0), 2)

    # loop buat nyetak daftar isi teks riwayat deteksi yang tersimpan (maksimal 5 biji berjejer kebawah)
    for idx, item in enumerate(riwayat_deteksi):
        y_list = 100 + (idx * 55) # atur jarak baris otomatis biar ga tumpang tindih teksnya
        # cetak teks riwayatnya dengan format warna hijau tua yang adem/estetik
        cv2.putText(output_final, item, (w + 20, y_list), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 140, 30), 2, cv2.LINE_AA)

    # nampilin jendela aplikasi hasil gabungan semuanya ke layar desktop kamu
    cv2.imshow("Aplikasi Gambar Kelompok 4", output_final)
    # program bakal terus jalan kecuali kamu nekan tombol huruf 'q' di keyboard buat keluar/close
    if cv2.waitKey(1) & 0xFF == ord('q'): break 

# matikan dan bersihkan semua resource sistem (kamera, window opencv, audio mixer) pas program ditutup
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()