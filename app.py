from io import BytesIO
from pathlib import Path

import numpy as np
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

st.set_page_config(page_title="Segmentasi Pembuluh Darah Retina", layout="wide")
st.title("Segmentasi Pembuluh Darah Retina")


def to_png_bytes(arr):
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ---- Sidebar ----
st.sidebar.header("Parameter")
use_clahe = st.sidebar.checkbox("Pakai CLAHE", value=True)
clip_limit = st.sidebar.slider("Clip Limit CLAHE", 1.0, 5.0, 2.0, 0.5)
t_scale = st.sidebar.slider("Sensitivitas Threshold (Otsu)", 0.4, 1.5, 0.8, 0.05)
min_size = st.sidebar.slider("Buang Objek Kecil (piksel)", 0, 200, 30, 10)

# ---- Pilih Sumber Gambar ----
sumber = st.radio(
    "Sumber Gambar",
    ["Dataset DRIVE", "Upload Sendiri"],
    horizontal=True,
)

rgb, gt, ext_mask = None, None, None
nama_file = "hasil"

if sumber == "Dataset DRIVE":
    img_dir = Path("DRIVE") / "training" / "images"
    files = sorted(img_dir.glob("*.tif")) if img_dir.exists() else []

    if not files:
        st.error(f"Folder {img_dir} tidak ditemukan.")
    else:
        key = "pilih_drive"
        if key not in st.session_state:
            st.session_state[key] = files[0].name

        with st.expander(f"Pilih Gambar Fundus (aktif: {st.session_state[key]})", expanded=False):
            for i in range(0, len(files), 5):
                cols = st.columns(5)
                for col, f in zip(cols, files[i : i + 5]):
                    img_thumb = Image.open(f).convert("RGB")
                    img_thumb.thumbnail((140, 140))
                    col.image(img_thumb, use_container_width=True)
                    aktif = f.name == st.session_state[key]
                    if col.button(f.name, key=f"drive_{f.name}", type="primary" if aktif else "secondary", use_container_width=True):
                        st.session_state[key] = f.name
                        st.rerun()

        chosen = img_dir / st.session_state[key]
        idx = chosen.stem.split("_")[0]
        rgb = resize_max(np.array(Image.open(chosen).convert("RGB")), 1024)
        nama_file = chosen.stem

        gt_path = Path("DRIVE") / "training" / "1st_manual" / f"{idx}_manual1.gif"
        mask_path = Path("DRIVE") / "training" / "mask" / f"{idx}_training_mask.gif"
        if gt_path.exists():
            gt = load_bool_image(gt_path)
        if mask_path.exists():
            ext_mask = load_bool_image(mask_path)
else:
    up_img = st.file_uploader("Upload citra fundus", type=["jpg", "jpeg", "png", "tif", "tiff"])
    up_gt = st.file_uploader("(Opsional) Upload ground truth", type=["png", "gif", "tif", "jpg"])
    if up_img is not None:
        rgb = resize_max(np.array(Image.open(up_img).convert("RGB")), 1024)
        nama_file = Path(up_img.name).stem
    if up_gt is not None:
        gt = load_bool_image(up_gt)

# ---- Proses & Tampilkan Hasil ----
if rgb is not None:
    res = segment_vessels(
        rgb,
        use_clahe=use_clahe,
        clip_limit=clip_limit,
        min_size=min_size,
        t_scale=t_scale,
        mask=ext_mask,
    )
    hasil_biner = res["binary"].astype(np.uint8) * 255
    hasil_overlay = overlay(rgb, res["binary"])

    st.divider()
    r1c1, r1c2, r1c3 = st.columns(3)
    r1c1.image(rgb, caption="1. Asli (RGB)", use_container_width=True)
    r1c2.image(res["green"], caption="2. Kanal Hijau", use_container_width=True)
    r1c3.image(res["enhanced"], caption="3. CLAHE" if use_clahe else "3. Tanpa CLAHE", use_container_width=True)

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.image(res["response"], caption="4. Filter Frangi", use_container_width=True)
    r2c2.image(hasil_biner, caption="5. Otsu + Morfologi", use_container_width=True)
    r2c3.image(hasil_overlay, caption="6. Overlay", use_container_width=True)

    st.write(f"Persentase area pembuluh darah: **{vessel_area_percent(res['binary'], res['mask']):.2f}%**")
    st.download_button(
        "Download Hasil Segmentasi (PNG)",
        data=to_png_bytes(hasil_biner),
        file_name=f"{nama_file}_hasil.png",
        mime="image/png",
    )

    if gt is not None:
        st.subheader("Evaluasi (vs Ground Truth)")
        m = evaluate(res["binary"], gt, res["mask"])
        cols = st.columns(6)
        for col, (k, v) in zip(cols, m.items()):
            col.metric(k.capitalize(), f"{v:.3f}")

        # Peta perbandingan: Hijau=TP, Merah=FP, Biru=FN
        h, w = res["binary"].shape
        gt_resized = gt if gt.shape == (h, w) else (
            np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
        )
        peta = np.zeros((h, w, 3), dtype=np.uint8)
        peta[res["binary"] & gt_resized & res["mask"]] = [0, 220, 100]
        peta[res["binary"] & (~gt_resized) & res["mask"]] = [255, 70, 70]
        peta[(~res["binary"]) & gt_resized & res["mask"]] = [70, 150, 255]

        g1, g2 = st.columns(2)
        g1.image(gt.astype(np.uint8) * 255, caption="Ground Truth", width=320)
        g2.image(peta, caption="Peta Kesalahan (Hijau=Benar/TP, Merah=FP, Biru=Terlewat/FN)", width=320)
