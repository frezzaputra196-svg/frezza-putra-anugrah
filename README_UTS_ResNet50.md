Nama : frezza Putra Anuigrah 
Npm : 220201014

## Penambahan untuk UTS - Transfer Learning dengan ResNet50

Pada tugas UTS ini, ditambahkan satu algoritma baru: **Transfer Learning menggunakan ResNet50**.
File baru: `model_resnet50.py`

Cara pakai:
1. Pastikan struktur dataset: `dataset/<class_name>/*.jpg`
2. Jalankan:
   ```
   python model_resnet50.py --data_dir dataset --epochs 10 --batch_size 16
   ```
3. Hasil:
   - `resnet50_finetuned.h5` (model terbaik)
   - `history_resnet50.json` (riwayat training)
   - model checkpoint di folder `checkpoints/`

Catatan:
- Script tidak menjalankan training otomatis saat di-commit; kamu harus menjalankannya di komputer/laptop yang memiliki GPU untuk kecepatan.
- Jika ingin hasil cepat tanpa training, kamu bisa mengubah `weights=None` pada ResNet50, tetapi hasil akurasi akan terpengaruh.
- Tambahkan `requirements.txt` dan gunakan virtualenv/conda.

Penyerahan:
- Buat zip proyek ini: `Klasifikasi-Daun-Herbal-UTS-ResNet50.zip`
- Upload ke GitHub dan kirim link ke dosen: agustinus@aisyahuniversity.ac.id
- Deadline: 28 Oktober 2025
