# Merekam penutur Indonesia dan Melayu

Status: **rancangan, menunggu persetujuan Nabiel.** Belum ada yang direkam. Backlog V-51.

## Tujuan

Mengukur seberapa cocok score Voishy dengan penilaian manusia untuk penutur Indonesia, lalu mengatur batas "needs practice" kalau perlu. Data ini terlalu sedikit untuk melatih model.

## Yang dibutuhkan

| | Jumlah |
|---|---|
| Penutur, 18 tahun ke atas | 20, dengan kemampuan bahasa Inggris yang berbeda-beda |
| Kalimat per penutur | 10, dari satu set |
| Penilai yang paham pengucapan bahasa Inggris | 3, bekerja sendiri-sendiri |

Ada 4 set kalimat (A sampai D) di [sentences.csv](sentences.csv). Tiap set dibaca 5 penutur. Penutur Melayu dicatat terpisah.

## Urutan kerja

1. Penutur membaca dan mengisi [formulir izin](consent-form.md). Tanpa izin, jangan merekam.
2. Beri penutur sebuah kode: `S01`, `S02`, dan seterusnya. Daftar nama dan kode disimpan terpisah dari recording.
3. Penutur merekam sesuai panduan di bawah.
4. Tiap penilai mengisi satu salinan [rating-sheet.csv](rating-sheet.csv) untuk tiap penutur.
5. Semua file masuk ke folder `lab/` di laptop. **Jangan pernah commit recording, nama, atau formulir yang sudah diisi.**

## Panduan merekam

- Pakai HP di ruangan sepi, sekitar 20 cm dari mulut.
- Satu file untuk satu kalimat. Diam sekitar setengah detik sebelum dan sesudah membaca.
- Baca seperti biasa. Jangan meniru aksen orang lain dan jangan berlatih berulang kali.
- Salah baca karena terpeleset? Ulangi. Pengucapan terasa kurang bagus? Biarkan.
- WAV paling baik, M4A juga boleh karena bisa diubah nanti.
- Nama file: kode penutur, tanda hubung, kode kalimat. Contoh: `S01-A03.wav`.

## Panduan menilai

Dengarkan recording, lalu beri tiap word angka 0 sampai 10. Skalanya sama dengan data yang dipakai untuk melatih beta ([speechocean762](https://github.com/jimbozhang/speechocean762)):

| Angka | Arti |
|---|---|
| 10 | Pengucapan sempurna |
| 7–9 | Sebagian besar sound benar, tetapi ada aksen |
| 4–6 | Kurang dari 30% sound salah |
| 2–3 | Lebih dari 30% sound salah, atau terdengar seperti word lain |
| 1 | Sulit dikenali |
| 0 | Tidak diucapkan |

- Jangan melihat score Voishy atau angka penilai lain.
- Nilai yang terdengar, bukan yang Anda duga. Boleh diputar ulang.
- Mulai dengan 10 recording yang sama untuk semua penilai, lalu bicarakan perbedaannya. Sesudah itu jangan berdiskusi lagi.

## Aturan analisis

Usulan. Harus disetujui **sebelum** ada recording yang diberi score oleh Voishy.

1. Angka akhir tiap word adalah nilai tengah dari 3 penilai.
2. Penutur dibagi dua secara acak: 10 untuk mengatur batas, 10 untuk menguji. Yang menguji tidak dipakai untuk memilih apa pun.
3. Laporkan dulu seberapa cocok para penilai satu sama lain. Kalau korelasi rata-rata antar penilai di bawah 0,50, datanya tidak dipakai untuk memilih scorer.
4. Bandingkan beta dan scorer baru dengan check 1, 2, 6, 7, dan 15 dari `rubric.json`.
5. Scorer baru dianggap lebih baik kalau batas bawah rentang 95% selisih korelasi word, diambil ulang per penutur, di atas nol.
6. Hasil diterbitkan apa pun isinya. Hanya angka gabungan, tanpa recording dan tanpa data per orang.

Sepuluh penutur uji memberi rentang yang lebar. Hasilnya bisa saja "belum terjawab".
