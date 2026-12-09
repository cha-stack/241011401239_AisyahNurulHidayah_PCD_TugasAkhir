from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from detector import (
    evaluate,
    load_bool_image,
    overlay,
    resize_max,
    segment_vessels,
    vessel_area_percent,
)

st.set_page_config(
    page_title="Segmentasi Pembuluh Darah Retina",
    page_icon="🩺",
    layout="wide",
)

st.title("Segmentasi Pembuluh Darah Retina pada Citra Fundus")
st.caption(
    "Metode: Kanal Hijau → CLAHE → Gaussian Blur → Filter Frangi → Thresholding Otsu → Morfologi"
)
st.warning("Alat ini dibuat untuk keperluan penelitian/edukasi PCD, BUKAN alat diagnosis medis.")


def to_png_bytes(arr: np.ndarray) -> bytes:
    """Konversi array citra (grayscale/RGB) ke bytes PNG untuk tombol download."""
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def error_map(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Visualisasi TP (hijau), FP (merah), FN (biru) di dalam area retina."""
    h, w = pred.shape
    if gt.shape != pred.shape:
        gt = np.array(
            Image.fromarray(gt.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
        ) > 127
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    tp = pred & gt & mask
    fp = pred & (~gt) & mask
    fn = (~pred) & gt & mask
    vis[tp] = [0, 220, 100]   # Hijau: True Positive
    vis[fp] = [255, 70, 70]   # Merah: False Positive
    vis[fn] = [70, 150, 255]  # Biru: False Negative
    return vis


def discover_drive_pairs(split: str = "training"):
    """Temukan daftar citra DRIVE beserta path ground truth & FOV mask jika tersedia."""
    base = Path("DRIVE") / split
    img_dir = base / "images"
    if not img_dir.exists():
        return []
    gt_dir = base / "1st_manual"
    mask_dir = base / "mask"
    items = []
    for img_path in sorted(img_dir.glob("*.tif")):
        idx = img_path.stem.split("_")[0]
        gt_path = gt_dir / f"{idx}_manual1.gif"
        mask_path = mask_dir / f"{idx}_{split}_mask.gif"
        items.append(
            {
                "name": img_path.name,
                "image": img_path,
                "gt": gt_path if gt_path.exists() else None,
                "mask": mask_path if mask_path.exists() else None,
            }
        )
    return items


# ---- Sidebar: Pengaturan Parameter ----
st.sidebar.header("Parameter Metode")
use_clahe = st.sidebar.checkbox("Aktifkan CLAHE", value=True)
clip_limit = st.sidebar.slider(
    "CLAHE Clip Limit", 1.0, 5.0, 2.0, 0.5, disabled=not use_clahe
)

sigma_preset = st.sidebar.selectbox(
    "Skala Filter Frangi (sigmas)",
    options=[
        "Halus / Kapiler (0.5, 1, 1.5, 2, 2.5)",
        "Standar (1, 2, 3)",
        "Lebar (1, 2, 3, 4)",
    ],
    index=0,
)
SIGMA_MAP = {
    "Halus / Kapiler (0.5, 1, 1.5, 2, 2.5)": (0.5, 1.0, 1.5, 2.0, 2.5),
    "Standar (1, 2, 3)": (1, 2, 3),
    "Lebar (1, 2, 3, 4)": (1, 2, 3, 4),
}
sigmas = SIGMA_MAP[sigma_preset]

t_scale = st.sidebar.slider(
    "Pengali Threshold Otsu (kecil = lebih sensitif)", 0.3, 2.0, 0.8, 0.05
)
min_size = st.sidebar.slider(
    "Hapus Objek Kecil < (piksel)", 0, 300, 30, 10
)
use_official_mask = st.sidebar.checkbox(
    "Gunakan FOV mask bawaan DRIVE (jika ada)", value=True
)

# ---- Tabs Utama ----
tab1, tab2, tab3 = st.tabs(
    ["Segmentasi & Visualisasi", "Evaluasi Batch (DRIVE)", "Alur Metode"]
)

with tab1:
    source = st.radio(
        "Sumber Citra Fundus",
        ["Pilih dari Dataset DRIVE", "Upload Citra Sendiri"],
        horizontal=True,
    )

    rgb = None
    gt = None
    ext_mask = None
    image_label = "hasil"

    if source == "Pilih dari Dataset DRIVE":
        split = st.selectbox("Subset DRIVE", ["training", "test"], index=0)
        pairs = discover_drive_pairs(split)
        if not pairs:
            st.error(f"Folder `DRIVE/{split}/images` tidak ditemukan.")
        else:
            selected_name = st.selectbox(
                "Pilih citra fundus", [p["name"] for p in pairs]
            )
            chosen = next(p for p in pairs if p["name"] == selected_name)
            rgb = resize_max(np.array(Image.open(chosen["image"]).convert("RGB")), 1024)
            image_label = Path(chosen["name"]).stem
            if chosen["gt"] is not None:
                gt = load_bool_image(chosen["gt"])
            if use_official_mask and chosen["mask"] is not None:
                ext_mask = load_bool_image(chosen["mask"])
    else:
        file = st.file_uploader(
            "Upload citra fundus retina",
            type=["jpg", "jpeg", "png", "tif", "tiff", "gif"],
        )
        gt_file = st.file_uploader(
            "(Opsional) Upload ground truth untuk hitung metrik evaluasi",
            type=["png", "gif", "tif", "tiff", "jpg"],
        )
        if file is not None:
            rgb = resize_max(np.array(Image.open(file).convert("RGB")), 1024)
            image_label = Path(file.name).stem
        if gt_file is not None:
            gt = load_bool_image(gt_file)

    if rgb is not None:
        with st.spinner("Memproses segmentasi..."):
            res = segment_vessels(
                rgb,
                use_clahe=use_clahe,
                clip_limit=clip_limit,
                sigmas=sigmas,
                min_size=min_size,
                t_scale=t_scale,
                mask=ext_mask,
            )

        overlay_img = overlay(rgb, res["binary"])
        binary_u8 = res["binary"].astype(np.uint8) * 255

        # Visualisasi 6 tahap pipeline (2 baris x 3 kolom)
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.image(rgb, caption="1. Citra Fundus Asli (RGB)", use_container_width=True)
        r1c2.image(res["green"], caption="2. Kanal Hijau", use_container_width=True)
        r1c3.image(
            res["enhanced"],
            caption="3. Setelah CLAHE" if use_clahe else "3. Tanpa CLAHE",
            use_container_width=True,
        )

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.image(
            res["response"], caption="4. Respons Filter Frangi", use_container_width=True
        )
        r2c2.image(
            binary_u8,
            caption="5. Thresholding Otsu + Morfologi",
            use_container_width=True,
        )
        r2c3.image(
            overlay_img,
            caption="6. Overlay pada Citra Asli",
            use_container_width=True,
        )

        # Ringkasan & Download
        mc1, mc2, dl1, dl2 = st.columns(4)
        mc1.metric(
            "Area Pembuluh / Retina",
            f"{vessel_area_percent(res['binary'], res['mask']):.2f}%",
        )
        mc2.metric(
            "Threshold Otsu (efektif)",
            f"{res['threshold'] * t_scale:.4f}",
        )
        dl1.download_button(
            "Download Peta Biner (PNG)",
            data=to_png_bytes(binary_u8),
            file_name=f"{image_label}_vessel.png",
            mime="image/png",
        )
        dl2.download_button(
            "Download Overlay (PNG)",
            data=to_png_bytes(overlay_img),
            file_name=f"{image_label}_overlay.png",
            mime="image/png",
        )

        # Evaluasi jika ground truth tersedia
        if gt is not None:
            st.divider()
            st.subheader("Evaluasi terhadap Ground Truth")
            m = evaluate(res["binary"], gt, res["mask"])
            cols = st.columns(6)
            for col, (k, v) in zip(cols, m.items()):
                col.metric(k.capitalize(), f"{v:.4f}")

            ev1, ev2 = st.columns(2)
            ev1.image(
                gt.astype(np.uint8) * 255,
                caption="Ground Truth (1st_manual)",
                use_container_width=True,
            )
            ev2.image(
                error_map(res["binary"], gt, res["mask"]),
                caption="Peta Kesalahan (Hijau=TP, Merah=FP, Biru=FN)",
                use_container_width=True,
            )
    else:
        st.info("Pilih citra dari dataset DRIVE atau upload gambar fundus untuk memulai.")

with tab2:
    st.subheader("Evaluasi Batch pada Dataset DRIVE (Training - 20 Citra berlabel)")
    st.write(
        "Menjalankan pipeline dengan parameter sidebar saat ini ke seluruh 20 citra "
        "`DRIVE/training` yang memiliki *ground truth* `1st_manual`."
    )
    compare_clahe = st.checkbox(
        "Sekaligus bandingkan Dengan CLAHE vs Tanpa CLAHE", value=True
    )

    pairs_train = discover_drive_pairs("training")
    if not pairs_train:
        st.error("Dataset `DRIVE/training` tidak ditemukan.")
    elif st.button("Jalankan Evaluasi Batch", type="primary"):
        configs = [("Dengan CLAHE", True), ("Tanpa CLAHE", False)] if compare_clahe else [
            ("Dengan CLAHE" if use_clahe else "Tanpa CLAHE", use_clahe)
        ]

        all_rows = []
        progress = st.progress(0.0)
        total_steps = len(configs) * len(pairs_train)
        step = 0

        for label, clahe_flag in configs:
            for item in pairs_train:
                rgb_i = np.array(Image.open(item["image"]).convert("RGB"))
                gt_i = load_bool_image(item["gt"])
                mask_i = (
                    load_bool_image(item["mask"])
                    if (use_official_mask and item["mask"] is not None)
                    else None
                )
                res_i = segment_vessels(
                    rgb_i,
                    use_clahe=clahe_flag,
                    clip_limit=clip_limit,
                    sigmas=sigmas,
                    min_size=min_size,
                    t_scale=t_scale,
                    mask=mask_i,
                )
                metrics_i = evaluate(res_i["binary"], gt_i, res_i["mask"])
                all_rows.append({"mode": label, "image": item["name"], **metrics_i})
                step += 1
                progress.progress(step / total_steps)

        df = pd.DataFrame(all_rows)
        metric_cols = ["accuracy", "sensitivity", "specificity", "precision", "dice", "iou"]

        st.markdown("### Ringkasan Rata-rata ± Standar Deviasi")
        summary_rows = []
        for mode, grp in df.groupby("mode", sort=False):
            row = {"Mode": mode}
            for col in metric_cols:
                row[col.capitalize()] = f"{grp[col].mean():.4f} ± {grp[col].std():.4f}"
            summary_rows.append(row)
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        st.markdown("### Hasil Per Citra")
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Hasil Evaluasi (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="evaluasi_drive.csv",
            mime="text/csv",
        )

with tab3:
    st.subheader("Alur Metode Penelitian")
    st.markdown(
        """
1. **Ekstraksi Kanal Hijau (*Green Channel*):** Pembuluh darah retina memiliki kontras paling tinggi terhadap latar belakang retina pada kanal hijau dibandingkan kanal merah atau biru.
2. **CLAHE (*Contrast Limited Adaptive Histogram Equalization*):** Meningkatkan kontras lokal secara adaptif tanpa memperkuat *noise* secara berlebihan (`clipLimit` membatasi penguatan kontras).
3. **Gaussian Blur:** Menghaluskan *noise* halus sebelum perhitungan turunan orde kedua agar respons filter lebih stabil.
4. **Filter Frangi (*Multiscale Vesselness*):** Menggunakan nilai eigen matriks Hessian pada berbagai skala (`sigmas`) untuk menonjolkan struktur berbentuk garis/pembuluh gelap (`black_ridges=True`).
5. **Thresholding Otsu:** Menentukan ambang batas otomatis secara adaptif berdasarkan distribusi respons Frangi di dalam area retina (*Field of View*).
6. **Operasi Morfologi & FOV Mask:** Menghapus objek kecil (*noise*) dan menutup celah kecil (*morphological closing*), serta membuang tepi gelap di luar lingkaran fundus.
        """
    )
