from pathlib import Path

# Ganti dengan path folder yang ingin dicek
folder_target = Path(r"Data\Data")
file_output = "daftar_file.txt"

# Ambil hanya file (tidak termasuk nama subfolder)
daftar_file = [f.name for f in folder_target.iterdir() if f.is_file()]

# Urutkan berdasarkan abjad (opsional)
daftar_file.sort()

# Simpan ke file .txt
with open(file_output, "w", encoding="utf-8") as f:
    for nama in daftar_file:
        f.write(nama + "\n")

print(f"Selesai! {len(daftar_file)} file berhasil dicatat di {file_output}")