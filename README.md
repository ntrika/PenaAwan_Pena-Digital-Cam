# JariBunyi

Aplikasi **Pengolahan Citra Digital (PCD)** berbasis Python untuk menulis huruf dan angka di udara menggunakan gerakan jari lewat webcam. Tulisan yang digambar akan dibaca secara otomatis oleh AI dan langsung mengeluarkan suara pelafalannya.

## Fitur Utama
* **Menulis di Udara:** Melacak gerakan jari secara real-time menggunakan webcam (telunjuk + jari tengah untuk menulis).
* **Mode Huruf & Angka:** Tombol interaktif di layar untuk beralih antara mode pengenalan huruf (`A–Z`) dan angka (`0–9`).
* **Pilihan Warna Kuas:** Tersedia 5 pilihan warna di panel kiri (Merah, Hijau, Biru, Kuning, Hitam).
* **Deteksi AI Otomatis:** Membaca coretan secara otomatis saat tangan didiamkan sejenak.
* **Output Suara:** Memutar audio pelafalan (`.mp3`) sesuai huruf atau angka yang berhasil ditebak.
* **Panel Riwayat:** Menampilkan 5 riwayat deteksi terakhir di sisi kanan layar.

## Teknologi yang Digunakan
* **Python**
* **OpenCV** — Akses kamera, kanvas virtual, dan pengolahan citra
* **MediaPipe** — Deteksi *hand tracking* & kerangka jari
* **EasyOCR / Tesseract** — Pengenalan teks tulisan tangan (OCR)
* **Pygame** — Pemutar efek suara (`.mp3`)
* **NumPy** — Pemrosesan array gambar

## Cara Menjalankan
1. Install library yang dibutuhkan:
   ```bash
   pip install opencv-python numpy mediapipe easyocr pygame
