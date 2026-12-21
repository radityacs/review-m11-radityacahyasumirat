# Review Paper ML/DL: Klasifikasi Penyakit Daun Tanaman dengan Cabang Terpisah Cahaya-Warna

> Tugas review paper Machine Learning / Deep Learning
>
> Disusun oleh: **Raditya Cahya Sumirat** | [1PJJMMSI01 / 1052600040]

| Item | Keterangan |
|---|---|
| Jenis data | Citra (gambar daun tanaman) |
| Tugas ML | Klasifikasi citra multi-kelas (38 kelas) |
| Pendekatan | Deep learning, CNN (Inception V3 dua cabang pada ruang warna CIE LAB) |
| Dataset | PlantVillage (12 tanaman sehat dan 26 penyakit tanaman) |
| Paper | Reliable Deep Learning Plant Leaf Disease Classification Based on Light-Chroma Separated Branches |
| Repo sumber | https://github.com/joaopauloschuler/two-path-noise-lab-plant-disease |

## 1. Deskripsi Permasalahan

Penyakit tanaman menimbulkan kerugian ekonomi yang besar. Paper ini mengutip estimasi FAO bahwa penyakit tanaman merugikan ekonomi dunia sekitar 220 miliar dolar AS pada 2019. Karena itu, pengenalan penyakit dari foto daun secara otomatis menjadi masalah nyata yang cocok diselesaikan dengan deep learning pada data citra.

Tantangan utamanya bukan hanya akurasi. Foto daun yang diambil di lapangan, jauh dari kondisi laboratorium, sering mengalami blur, motion blur, oklusi (daun tertutup objek lain), dan variasi pencahayaan. Model yang akurat pada foto bersih belum tentu andal pada foto seperti itu. Paper ini menjawab pertanyaan: bagaimana membuat model klasifikasi penyakit daun yang ringan sekaligus **andal (reliable)** saat citra terganggu?

- **Input:** citra daun (RGB).
- **Output:** satu dari 38 kelas (jenis tanaman dan status sehat atau penyakit tertentu).
- **Tipe masalah:** klasifikasi citra multi-kelas.

## 2. Ringkasan Model ML/DL

**Baseline.** Inception V3 yang dipangkas (Toda dan Okura, 2019): 5 dari 11 blok *mixed* terakhir dibuang, input berupa citra RGB.

**Model usulan.** Citra RGB diubah ke ruang warna **CIE LAB**. Kanal **L** (kecerahan) dan kanal **AB** (warna) masuk ke dua cabang konvolusi yang terpisah pada tiga layer konvolusi pertama. Keluaran kedua cabang digabung (concat), lalu dilanjutkan oleh bagian Inception yang sama dengan baseline. Jumlah filter total tetap sama, hanya dibagi antara dua cabang. Ada tiga varian pembagian filter:

| Model | Filter layer 1 dan 2 (L - AB) | Filter layer 3 (L - AB) | Bobot 3 layer awal | FLOPs 3 layer awal |
|---|---|---|---|---|
| Baseline (RGB) | 32 | 64 | 28.512 | 701 juta |
| 20%L + 80%AB | 6 - 26 | 13 - 51 | 19.746 (hemat 31%) | 485 juta (hemat 31%) |
| 50%L + 50%AB | 16 - 16 | 32 - 32 | 14.256 (hemat 50%) | 350 juta (hemat 50%) |
| 80%L + 20%AB | 26 - 6 | 51 - 13 | 19.566 (hemat 31%) | 481 juta (hemat 31%) |

![Arsitektur baseline dan model dua cabang](03-fig1-arsitektur-model.png)

*Gambar 1. Arsitektur baseline (kiri) dan model dua cabang L+AB (kanan). Sumber: Figure 1 pada paper.*

## 3. Alur Proses: Pra-pemrosesan, Pemodelan, Evaluasi

### 3.1 Pra-pemrosesan
1. Dataset PlantVillage versi Mendeley Data diunduh, folder `Background_without_leaves` dibuang sehingga tersisa 38 kelas.
2. Citra diubah ukurannya. Paper memakai 224 x 224 piksel, sedangkan notebook di repo memakai 128 x 128 piksel agar hemat RAM.
3. Data dibagi acak 60% latih, 20% validasi, 20% uji (seed 7): 32.571 citra latih, 10.858 validasi, 10.876 uji (total 54.305 citra).
4. Untuk model usulan, citra diubah dari RGB ke CIE LAB, lalu kanal L dan AB dipisahkan. Nilai piksel dinormalisasi ke skala 0 sampai 1.
5. Bobot kelas (class weight) dihitung untuk mengatasi jumlah sampel antar kelas yang tidak seimbang.
6. Injeksi noise (salt and pepper, blur, motion blur, oklusi) hanya dipakai saat pengujian ketahanan, dilakukan sebelum konversi ke LAB, dan tidak dipakai saat pelatihan.

### 3.2 Pemodelan
- Seluruh model dilatih dari nol (tanpa transfer learning).
- Optimizer SGD dengan loss weighted categorical cross-entropy.
- Pelatihan 30 epoch, bobot dengan akurasi validasi terbaik disimpan (checkpoint). Paper memakai batch 32 dengan Keras/TensorFlow 2.2; notebook versi 2.7 memakai batch 16.

### 3.3 Evaluasi
- **Akurasi pada data uji bersih.**
- **Ketahanan terhadap gangguan:** akurasi uji diukur saat citra diberi salt and pepper (0 sampai 9% piksel), Gaussian blur (sigma 0 sampai 2), motion blur (kernel 0 sampai 9 piksel), dan oklusi kotak abu-abu (sisi hingga sekitar 110 piksel).

## 4. Hasil Utama

**Akurasi uji bersih menurut paper**

| Model | Akurasi uji |
|---|---|
| Baseline (RGB) | 99,32% |
| 20%L + 80%AB | 99,48% |
| 50%L + 50%AB | 99,11% |
| 80%L + 20%AB | 99,08% |

*Catatan: paper menyebut tiga angka varian secara berurutan dalam satu kalimat; pemetaan ke varian di sini mengikuti urutan penyebutan varian pada teks paper.*

**Ketahanan terhadap gangguan (Figure 2 dan teks paper)**
- Blur: varian 20%L-80%AB paling andal; pada sigma 1,25 sampai 1,75 unggul sekitar 10% dari baseline.
- Motion blur: varian 20%L-80%AB dan 50%L-50%AB paling andal.
- Salt and pepper: varian 20%L-80%AB paling andal pada noise di atas 3% piksel, unggul hingga sekitar 10% dari baseline. Varian 50%L-50%AB dan 80%L-20%AB justru di bawah baseline.
- Oklusi: varian 50%L-50%AB paling andal, sekitar 5% di atas varian terbaik berikutnya pada kotak lebih dari 100 piksel.

**Hasil menjalankan notebook di repo (TensorFlow 2.7, input 128 x 128, batch 16, 30 epoch)**

| Model | Akurasi uji | Loss uji |
|---|---|---|
| Dua cabang 20%L-80%AB (epoch 30, juga checkpoint terbaik) | 99,16% | 0,0322 |
| Baseline (bobot epoch terakhir) | 98,82% | 0,0495 |
| Baseline (checkpoint validasi terbaik) | 98,72% | 0,0503 |

## 5. Kelebihan dan Keterbatasan

**Kelebihan**
- Menghemat 31% sampai 50% bobot dan operasi pada layer awal, dengan akurasi pada data bersih yang setara baseline.
- Lebih tahan terhadap blur, motion blur, dan oklusi pada varian tertentu (selisih hingga sekitar 10 poin akurasi).
- Ide sederhana dan mudah ditiru: cukup mengganti ruang warna dan memisah tiga layer pertama.
- Paper open access dan kode tersedia, termasuk notebook yang dapat dijalankan di Google Colab.

**Keterbatasan**
- PlantVillage berisi foto daun yang relatif bersih. Gangguan yang diuji adalah noise sintetis, bukan foto lapangan sungguhan, sehingga klaim ketahanan di dunia nyata belum terbukti.
- Tidak ada konfigurasi yang terbaik untuk semua jenis gangguan. Misalnya varian 80%L-20%AB lebih buruk dari baseline pada blur, motion blur, dan salt and pepper.
- Perbandingan dilakukan tanpa melatih baseline dengan augmentasi noise, sehingga belum jelas apakah keunggulan tetap ada jika baseline juga dilatih agar tahan noise.
- Hanya satu arsitektur dasar (Inception V3 terpangkas). Penulis sendiri menyebut Inception V4 sebagai pekerjaan lanjutan.
- Evaluasi hanya berupa akurasi. Tidak ada confusion matrix atau analisis per kelas, dan tidak terlihat pengulangan eksperimen (simpangan baku).
- Kode asli tidak lagi berjalan di TensorFlow terbaru dan membutuhkan RAM besar. Penulis menyediakan notebook v2.7 sebagai gantinya.

## 6. Insight yang Diperoleh

1. **Akurasi tinggi pada data bersih tidak cukup.** Semua model berada di kisaran 99% pada data bersih, tetapi pada salt and pepper 9% piksel akurasinya turun ke sekitar 22% sampai 32% (Figure 2). Pengujian ketahanan perlu menjadi bagian standar evaluasi.
2. **Ruang warna adalah keputusan desain.** Memisahkan kecerahan (L) dan warna (AB) memberi model "petunjuk" bawaan: penulis mengharapkan cabang L fokus pada tekstur dan tepi daun, sedangkan cabang AB fokus pada warna daun dan lesi.
3. **Penjelasan penulis (hipotesis):** kanal AB berubah lebih halus di seluruh citra sehingga filternya memiliki jangkauan pandang yang lebih luas dan lebih sulit disesatkan oleh piksel yang rusak. Karena itu, sekitar 80% filter sebaiknya diberikan ke cabang warna agar tahan pada kebanyakan jenis noise.
4. **Reproduksi hasil.** Notebook di repo memperlihatkan arah yang sama dengan paper (dua cabang 99,16% vs baseline 98,72% sampai 98,82%), tetapi angka absolutnya berbeda dari paper karena pengaturan berbeda (ukuran input, batch, versi TensorFlow). Detail pengaturan harus dicatat saat membandingkan hasil.

## 7. Screenshot Output dari GitHub

Screenshot diambil dari halaman GitHub pada 21 Desember 2026.

![Halaman repo di GitHub](01-halaman-repo-github.png)

*Gambar 2. Halaman repo sumber di GitHub.*

![Output notebook model dua cabang](02-notebook-two-path-hasil.png)

*Gambar 3. Output notebook model dua cabang 20%L-80%AB: akurasi uji 0,9916 (99,16%) dan loss 0,0322.*

![Output notebook baseline](06-notebook-baseline-hasil.png)

*Gambar 4. Output notebook baseline: akurasi uji 0,9882 (epoch terakhir) dan 0,9872 (checkpoint terbaik).*

Gambar berikut berasal dari file PDF paper yang disimpan di repo yang sama (paper berlisensi CC BY-NC 4.0).

![Hasil uji ketahanan terhadap noise](04-fig2-hasil-uji-noise.png)

*Gambar 5. Akurasi uji empat model pada empat jenis gangguan. Sumber: Figure 2 pada paper.*

![Contoh noise pada citra daun](05-fig3-contoh-noise.png)

*Gambar 6. Contoh gangguan pada citra daun dalam ruang RGB, L, dan AB. Sumber: Figure 3 pada paper.*

## 8. Sumber

- **Paper:** J. P. Schwarz Schuler, S. Romani, M. Abdel-Nasser, H. Rashwan, D. Puig. *Reliable Deep Learning Plant Leaf Disease Classification Based on Light-Chroma Separated Branches*. Dalam: Artificial Intelligence Research and Development, IOS Press, 2021, hlm. 375-381.
- **DOI:** https://doi.org/10.3233/FAIA210157
- **File PDF paper (di repo):** https://github.com/joaopauloschuler/two-path-noise-lab-plant-disease/blob/main/Reliable_Deep_Learning_Plant_Leaf_Disease_Classification.pdf
- **Repo sumber:** https://github.com/joaopauloschuler/two-path-noise-lab-plant-disease
- **Notebook model dua cabang:** https://github.com/joaopauloschuler/two-path-noise-lab-plant-disease/blob/main/v2.7/code_example_schuler_two_paths_various_mixes_v2_7_with_results.ipynb
- **Notebook baseline:** https://github.com/joaopauloschuler/two-path-noise-lab-plant-disease/blob/main/v2.7/code_example_schuler_baseline_various_mixes_v2_7_with_results.ipynb
- **Dataset PlantVillage:** D. P. Hughes dan M. Salathe, An open access repository of images on plant health, arXiv:1511.08060, http://arxiv.org/abs/1511.08060
- **Baseline:** Y. Toda dan F. Okura, How Convolutional Neural Networks Diagnose Plant Disease, Plant Phenomics, 2019.
