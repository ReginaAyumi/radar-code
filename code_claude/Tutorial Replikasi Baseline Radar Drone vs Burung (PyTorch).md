# Tutorial Replikasi Baseline Radar Drone vs Burung (PyTorch)

Paper acuan: Larrat & Sales, *Sensors* 2025, 25(3), 721, DOI 10.3390/s25030721. Dokumen ini menjelaskan cara memasang, menjalankan, memahami, dan mengembangkan paket kode radar\_baselines.zip.

## 1. Apa yang Anda dapatkan

Paket radar\_baselines berisi enam skrip Python, README, dan requirements:

| File | Fungsi |
| --- | --- |
| data.py | Memuat pickle, menyuntik 4 jenis noise, membangun fitur, membagi data, membuat DataLoader |
| models.py | LSTM, GRU, Conv1D, Transformer, dan Multimodal Transformer (MMT) dalam PyTorch |
| train.py | Melatih dan mengevaluasi satu konfigurasi (satu model, satu kondisi noise) |
| benchmark.py | Menjalankan semua model × semua noise × beberapa seed, lalu membuat tabel ringkasan |
| inspect\_data.py | Mencetak struktur file .pkl tanpa asumsi apa pun |
| make\_synthetic.py | Membuat data PALSU untuk uji coba kode |

**Status pengujian (penting untuk dibaca).** Kode saya uji di CPU dengan data sintetis: kelima model dilatih, keempat noise berjalan, layout data alternatif (xy dan ri\_concat) berfungsi, dan benchmark menghasilkan tabel CSV. Kode BELUM diuji pada dataset asli karena dataset IEEE DataPort memerlukan login dan tidak bisa saya akses dari lingkungan kerja saya. Itu sebabnya langkah inspeksi dataset (Bagian 4) wajib Anda lakukan sebelum melatih apa pun. Selain itu, paper tidak menjelaskan semua detail (ukuran batch, jumlah epoch, pembagian data, learning rate baseline), jadi hasil Anda tidak akan identik dengan angka di paper.

## 2. Persiapan

1. Python 3.10 atau lebih baru. Disarankan membuat virtual environment.
2. Pasang dependensi:

```bash
cd radar_baselines
pip install -r requirements.txt
```

3. GPU sangat dianjurkan untuk data asli (attention 8 head dengan key\_dim 128 cukup berat). Kode otomatis memakai CUDA atau Apple MPS bila tersedia; jika tidak, memakai CPU.
4. Unduh dataset: Kang et al., Millimeter Wave 60 GHz Radar Measurements: UAS and Birds, DOI 10.21227/c8r5-6h79 (https://ieee-dataport.org/node/12665). Perlu akun IEEE gratis (tidak perlu keanggotaan IEEE). Filenya berformat .pkl dan berisi informasi amplitudo dan fase. Simpan, misalnya, di folder data/.

Keamanan: file pickle dapat menjalankan kode saat dibuka. Hanya buka pickle dari sumber tepercaya, seperti IEEE DataPort.

## 3. Smoke test (sekitar 2 menit)

Tujuannya hanya memastikan lingkungan Anda benar. Data sintetis ini bukan data radar sungguhan, jadi jangan melaporkan hasilnya.

```bash
python make_synthetic.py --out synthetic.pkl --n-per-class 200
python inspect_data.py --data synthetic.pkl
python train.py --data synthetic.pkl --model lstm --epochs 15
```

Yang diharapkan: log per epoch, lalu baris TEST dengan akurasi di atas 33% (tebakan acak untuk 3 kelas), serta folder runs/ berisi metrics.json, best.pt, dan report.png (kurva ROC, confusion matrix, dan kurva loss).

## 4. Inspeksi dataset asli (wajib)

```bash
python inspect_data.py --data data/NAMA_FILE.pkl
```

Skrip mencetak tipe, bentuk (shape), dan dtype setiap objek di dalam pickle, ditambah petunjuk. Paper menyebut data berbentuk 1000 × 128 × 168 (frame, jendela waktu, atribut yang mencakup bagian real, imajiner, amplitudo, fase, dan lainnya), tetapi halaman dataset menyatakan deskripsi rincinya belum ditulis. Karena itu, pastikan sendiri dengan hasil inspeksi.

Model membutuhkan input berbentuk (N sampel, T langkah waktu, F fitur per langkah). Terjemahkan hasil inspeksi ke flag berikut:

| Yang Anda lihat | Artinya | Flag |
| --- | --- | --- |
| Array dengan dtype complex64 atau complex128 | Sinyal I/Q kompleks | --layout complex (default) |
| Array real, sumbu terakhir berisi \[real \| imajiner\] | Bagian real dan imajiner ditumpuk | --layout ri\_concat |
| Array real, sumbu terakhir selang-seling re, im, re, im | Real dan imajiner berselang-seling | --layout ri\_interleaved |
| Array real berisi fitur siap pakai | Tidak ada I/Q yang dapat dipisah | --layout real |
| Sumbu waktu bukan sumbu 1 | Perlu ditukar | --time-axis K |
| Dict dengan kunci berupa nama kelas | Satu entri per kelas | dikenali otomatis |
| Dict dengan array sinyal dan label bernama lain | Tipe X dan y | --x-key NAMA --y-key NAMA |

Jika 168 atribut ternyata campuran (misalnya real, imajiner, amplitudo, fase), pilih bagian yang tepat di fungsi to\_samples (contoh di Bagian 11). Jika Anda tidak yakin, mulai dengan --layout real, yaitu memakai fitur apa adanya, lalu perhalus.

## 5. Cara kerja pipeline

```text
.pkl -> (X, y) -> sampel (N, T, F) -> split -> [noise] -> fitur -> scaler -> DataLoader -> model -> metrik
```

### 5.1 data.py

- **parse\_dataset**: mengenali tiga layout pickle (tuple X dan y, dict dengan kunci sinyal dan label, atau dict nama kelas ke array) lalu mengubah label menjadi bilangan bulat.
- **to\_samples**: menyeragamkan semuanya menjadi (N, T, F). Sumbu ekstra diratakan ke F.
- **Noise** (apply\_noise): empat jenis noise dari paper, diterapkan pada sinyal kompleks mentah SEBELUM fitur dihitung. Nilai default sama dengan yang dilaporkan paper:

| Noise | Cara kerja di kode | Default |
| --- | --- | --- |
| white | Gaussian, dikalikan faktor × standar deviasi sinyal | faktor 10 |
| pareto | Pareto berekor berat (tanda acak) × faktor × standar deviasi | alpha 1,5; faktor 10 |
| impulsive | Impuls Gaussian pada mask acak | rasio 1 (semua sampel); skala 10 |
| multipath | Jumlah salinan sinyal yang tertunda dan diskalakan | 10 jalur; tunda hingga 10 sampel; intensitas hingga 10 |

- **build\_features**: kind=ap menghasilkan \[amplitudo, fase\] (2F kanal) untuk keempat baseline; kind=mmt menambahkan skewness dan kurtosis sehingga menjadi 4F kanal.
- **make\_splits**: pembagian 70/15/15 berstrata. Mode block (default) mengambil blok berurutan per kelas, mode random mengacak. Lihat Bagian 9 mengenai kebocoran data.
- **Scaler**: z-score atau robust (median dan IQR), dihitung HANYA dari data latih agar tidak bocor ke validasi dan uji.

### 5.2 models.py

| Model | Arsitektur (mengikuti teks paper) |
| --- | --- |
| lstm | LSTM 64 unit, LSTM 32 unit, Linear ke jumlah kelas (langkah waktu terakhir) |
| gru | Sama seperti LSTM, dengan sel GRU |
| conv1d | Conv1D 64 filter (kernel 3), Conv1D 32 filter (kernel 3), Flatten, Linear |
| transformer | LayerNorm, MultiHeadAttention (8 head, key\_dim 128), dropout, rata-rata waktu, BatchNorm, Dense 64, Linear |
| mmt | LayerNorm, MHA (8 head), dropout 0,2, LayerNorm, rata-rata waktu, Dense 256 + LeakyReLU, dropout 0,3, Dense 128 + LeakyReLU, Linear |

Kelas MultiHeadSelfAttention meniru gaya Keras: jumlah head dan key\_dim dapat diatur terpisah dari lebar input. Keluaran model berupa logits; softmax sudah ada di dalam CrossEntropyLoss.

### 5.3 train.py

Optimizer Adam, early stopping pada loss validasi (kesabaran 10 epoch), gradient clipping 1,0, dan bobot terbaik dipulihkan sebelum evaluasi uji. Learning rate default: 1e-3 (LSTM, GRU, Conv1D), 3e-4 (Transformer), 1e-4 (MMT, sesuai paper). Untuk MMT, regularisasi L2 pada kedua lapisan dense diterapkan lewat weight decay.

Metrik pada set uji: akurasi, macro-F1, AUC one-vs-rest per kelas (paper melaporkan AUC per kelas), dan confusion matrix.

## 6. Menjalankan eksperimen

**Satu konfigurasi:**

```bash
python train.py --data data/real.pkl --model transformer --noise white
```

**Menyapu tingkat noise** (sangat dianjurkan, lihat Bagian 9):

```bash
for f in 0.1 0.3 1 3 10; do python train.py --data data/real.pkl --model mmt --noise white --noise-factor $f --quiet; done
```

**Latih bersih, uji dengan noise** (menguji ketahanan terhadap pergeseran domain):

```bash
python train.py --data data/real.pkl --model lstm --noise pareto --noise-on test
```

**Benchmark penuh** (5 model × 5 kondisi noise × 3 seed):

```bash
python benchmark.py --data data/real.pkl --seeds 0 1 2 --epochs 40
```

Flag tambahan untuk train.py dapat diteruskan setelah tanda minus ganda, misalnya: python benchmark.py --data data/real.pkl -- --layout ri\_concat --split random

Flag yang paling sering dipakai:

| Flag | Fungsi |
| --- | --- |
| --model | lstm, gru, conv1d, transformer, mmt |
| --noise | none, white, pareto, impulsive, multipath |
| --noise-factor | Kekuatan noise white, pareto, dan impulsive |
| --noise-on | all (train, val, test berderau, seperti paper) atau test |
| --split | block (default) atau random |
| --scaler | zscore atau robust |
| --class-weight | Bobot loss berbanding terbalik dengan frekuensi kelas |
| --limit-per-class N | Mode debug: hanya N sampel per kelas |
| --batch-size | Turunkan jika kehabisan memori GPU |

## 7. Membaca hasil

Setiap run menulis ke runs/NAMA\_RUN/:

- **metrics.json**: akurasi, macro-F1, AUC per kelas, confusion matrix, jumlah parameter, waktu latih, seluruh argumen, dan riwayat loss.
- **report.png**: kurva ROC, confusion matrix, dan kurva loss.
- **best.pt**: bobot terbaik.

Benchmark menulis runs/benchmark\_summary.csv berisi rata-rata dan simpangan baku antar seed. Laporkan selalu rata-rata ± simpangan baku, bukan satu seed, supaya perbandingan antar model tidak menipu.

## 8. Asumsi yang saya buat (cari kata ASSUMPTION di kode)

Paper tidak menjelaskan hal-hal berikut, jadi saya memilihnya. Setiap pilihan dapat diubah:

1. Skewness dan kurtosis dihitung sepanjang sumbu waktu dari AMPLITUDO, lalu diulang sepanjang T agar keempat blok fitur dapat digabung di dimensi terakhir.
2. Transformer dan MMT memakai koneksi residual di sekitar attention, rata-rata global sepanjang waktu, dan ReLU pada lapisan 64 unit.
3. Learning rate baseline selain MMT, ukuran batch, jumlah epoch, dan bobot L2 (1e-3) adalah nilai umum, bukan nilai dari paper.
4. Noise dihitung terhadap standar deviasi per sampel. Pareto dibuat simetris dengan tanda acak, noise impulsif berupa impuls Gaussian pada mask acak, dan multipath memakai pergeseran sirkular.
5. Pembagian data tidak dijelaskan paper; saya memakai blok berurutan per kelas.

## 9. Catatan kritis ilmiah

- **Parameter noise paper sangat ekstrem.** Faktor 10 terhadap standar deviasi sama dengan daya noise sekitar 100 kali daya sinyal (SNR sekitar -20 dB). Rasio impuls 1 berarti semua sampel terkena, sehingga praktis setara white noise. Hasil paper bahwa LSTM, GRU, dan Conv1D berada di AUC sekitar 0,49 sampai 0,50 pada white noise bisa mencerminkan kondisi ekstrem ini atau kurangnya tuning, bukan kelemahan intrinsik model. Itu sebabnya saya menyarankan penyapuan faktor noise di Bagian 6.
- **Kebocoran data.** Jika sampel berurutan berasal dari rekaman yang sama, pembagian acak membuat sampel yang hampir identik muncul di train dan test, sehingga akurasi terlalu optimistis. Gunakan --split block, atau beri --group-key bila dataset menyediakan ID rekaman.
- **Burung dalam dataset adalah bionic bird** (burung mekanis), bukan burung asli. Generalisasi ke burung sungguhan belum terbukti.
- **Klaim AUC sempurna untuk MMT** perlu direplikasi dengan seed berbeda dan pembagian yang bebas kebocoran sebelum Anda mengandalkannya.
- **Pareto dan z-score.** Noise berekor berat membuat standar deviasi membengkak sehingga z-score menekan sinyal. Coba --scaler robust.

## 10. Ide pengembangan untuk proyek Anda

1. **Baseline yang lebih adil**: tuning 1D-CNN (kernel multi-skala, residual, BatchNorm) dan bandingkan dengan Transformer pada kondisi noise yang sama.
2. **Ablation fitur MMT**: bandingkan amplitudo + fase, + skewness, + kurtosis, dan keduanya, untuk melihat kontribusi masing-masing.
3. **Penyapuan SNR**: buat kurva akurasi terhadap tingkat noise, bukan satu titik pada faktor 10.
4. **Fusi dengan representasi 2D**: ubah sinyal menjadi spektrogram (STFT), latih ResNet atau ViT, lalu gabungkan dengan cabang 1D (lihat Paper 1 sebagai pembanding spektrogram).
5. **Fitur track**: gabungkan dengan pendekatan lintasan (Paper 3, TCN-Transformer) untuk sistem fusi.
6. **Uji signifikansi**: jalankan minimal 5 seed dan laporkan interval kepercayaan.
7. **Efisiensi**: bandingkan jumlah parameter dan latensi (kode sudah mencatat jumlah parameter dan waktu latih), penting untuk implementasi sistem.

## 11. Menyesuaikan loader dengan dataset Anda

Jika 168 atribut ternyata berupa empat blok sama besar, misalnya \[real 42 | imajiner 42 | amplitudo 42 | fase 42\], ambil dua blok pertama di akhir fungsi to\_samples sebelum percabangan layout:

```python
# di data.py, fungsi to_samples(), setelah X di-reshape ke (N, T, F)
X = X[..., :84]   # ambil real + imajiner saja
# lalu jalankan train.py dengan --layout ri_concat
```

Jika satu array berisi satu rekaman panjang dan bukan kumpulan sampel, potong menjadi jendela pendek sebelum split, dan jangan lupa membuat ID grup per rekaman agar jendela dari rekaman yang sama tidak terpisah antara train dan test.

## 12. Pemecahan masalah

| Gejala | Penyebab dan solusi |
| --- | --- |
| ValueError: Could not infer the dataset layout | Jalankan inspect\_data.py, lalu beri --x-key dan --y-key |
| --layout complex needs a complex dtype | Data real; pakai ri\_concat, ri\_interleaved, atau real |
| CUDA out of memory | Turunkan --batch-size; MMT memakai 4F kanal sehingga lebih berat |
| Akurasi hampir 33% di semua model | Cek layout dan sumbu waktu; coba --scaler robust; pastikan fitur tidak seluruhnya konstan |
| Akurasi mendekati 100% sejak epoch pertama | Curigai kebocoran data; pakai --split block atau group |
| Loss menjadi NaN | Turunkan --lr, pertahankan --grad-clip 1.0, periksa NaN pada data dengan inspect\_data.py |
| Benchmark terlalu lama | Kurangi seed dan epoch, atau pakai --limit-per-class untuk uji awal |

## 13. Referensi

1. Larrat, M.; Sales, C. Classification of Flying Drones Using Millimeter-Wave Radar: Comparative Analysis of Algorithms Under Noisy Conditions. *Sensors* 2025, 25(3), 721. DOI 10.3390/s25030721.
2. Kang, S.; Forsten, H.; Semkin, V.; Rangan, S. Millimeter Wave 60 GHz Radar Measurements: UAS and Birds. IEEE DataPort, DOI 10.21227/c8r5-6h79.
3. White, D.; Jahangir, M.; Baker, C. J.; Antoniou, M. Urban Bird-Drone Classification with Synthetic Micro-Doppler Spectrograms. *IEEE Transactions on Radar Systems*, 2023. DOI 10.1109/TRS.2023.3326317.
4. Tong, F.; Zhang, K.; Liao, G.; Li, L.; Xu, J.; Jiang, K. Radar UAV/Bird Trajectory Feature Classification Based on TCN-Transformer and the PC-TimeGAN Data Augmentation Framework. *Sensors* 2026, 26(8), 2528. DOI 10.3390/s26082528.
