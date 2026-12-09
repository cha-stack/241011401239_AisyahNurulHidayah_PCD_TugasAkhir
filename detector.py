"""
detector.py - Segmentasi pembuluh darah retina dengan metode klasik PCD.

Pipeline:
  1. Ambil kanal hijau (kontras pembuluh paling jelas)
  2. CLAHE (peningkatan kontras lokal)
  3. Gaussian blur (kurangi noise)
  4. Filter Frangi (tonjolkan struktur garis tipis)
  5. Thresholding Otsu
  6. Morfologi (buang objek kecil, tutup celah)
  7. Masker lingkar fundus (buang tepi gelap)
"""
import cv2
import numpy as np
from PIL import Image
from skimage.filters import frangi, threshold_otsu
from skimage.morphology import remove_small_objects


def resize_max(rgb, max_side=1024):
    """Perkecil gambar yang terlalu besar supaya proses cepat."""
    h, w = rgb.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return rgb
    return cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def fov_mask(rgb):
    """Masker lingkar fundus (area retina), tepi gelap dibuang."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # isi lubang di dalam lingkaran
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    filled = cv2.erode(filled, kernel, iterations=2)
    return filled > 0


def preprocess(rgb, use_clahe=True, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Kanal hijau + (opsional) CLAHE."""
    green = rgb[:, :, 1]
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
        green = clahe.apply(green)
    return green


def segment_vessels(
    rgb,
    use_clahe=True,
    clip_limit=2.0,
    sigmas=(0.5, 1.0, 1.5, 2.0, 2.5),
    min_size=30,
    t_scale=0.8,
    mask=None,
):
    """
    Segmentasi pembuluh darah.

    rgb       : array RGB uint8
    use_clahe : pakai CLAHE atau tidak
    clip_limit: batas kontras CLAHE
    sigmas    : skala filter Frangi (ketebalan pembuluh)
    min_size  : objek lebih kecil dari ini (piksel) dibuang
    t_scale   : pengali threshold Otsu (<1 = lebih sensitif, >1 = lebih ketat)
    mask      : masker FOV boolean opsional (jika None, dibuat otomatis)

    return dict: green, enhanced, response, binary, mask, threshold
    """
    if mask is None:
        mask = fov_mask(rgb)
    else:
        mask = mask.astype(bool)
        if mask.shape != rgb.shape[:2]:
            mask = cv2.resize(mask.astype(np.uint8), (rgb.shape[1], rgb.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)

    green = rgb[:, :, 1]
    enhanced = preprocess(rgb, use_clahe=use_clahe, clip_limit=clip_limit)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # Pembuluh tampak gelap pada kanal hijau -> black_ridges=True
    resp = frangi(blurred.astype(np.float64) / 255.0, sigmas=sigmas, black_ridges=True)
    resp[~mask] = 0

    # Normalisasi (potong outlier di persentil 99) supaya Otsu stabil
    vals = resp[mask]
    hi = np.percentile(vals, 99) + 1e-12
    resp = np.clip(resp / hi, 0, 1)

    otsu_t = float(threshold_otsu(resp[mask]))
    t = otsu_t * t_scale
    binary = resp > t
    binary &= mask

    # Morfologi: buang noise kecil, tutup celah kecil
    if min_size > 1:
        binary = remove_small_objects(binary, max_size=int(min_size) - 1)
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((3, 3), np.uint8)).astype(bool)

    return {
        "green": green,
        "enhanced": enhanced,
        "response": (resp * 255).astype(np.uint8),
        "binary": binary,
        "mask": mask,
        "threshold": otsu_t,
    }


def overlay(rgb, binary, color=(255, 0, 0), alpha=0.8):
    """Tempel pembuluh hasil deteksi (berwarna) di atas gambar asli."""
    out = rgb.copy().astype(np.float32)
    out[binary] = (1 - alpha) * out[binary] + alpha * np.array(color, dtype=np.float32)
    return out.astype(np.uint8)


def vessel_area_percent(binary, mask):
    """Persentase area retina yang berupa pembuluh."""
    return 100.0 * binary.sum() / max(mask.sum(), 1)


def load_bool_image(path_or_file):
    """Baca citra ground truth / mask (gif/png/tif) jadi array boolean."""
    img = Image.open(path_or_file).convert("L")
    return np.array(img) > 127


def evaluate(pred, gt, mask):
    """Metrik terhadap ground truth, hanya di dalam area retina (mask)."""
    if pred.shape != gt.shape:
        gt = cv2.resize(gt.astype(np.uint8), (pred.shape[1], pred.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    p, g = pred[mask], gt[mask]
    tp = np.sum(p & g)
    tn = np.sum(~p & ~g)
    fp = np.sum(p & ~g)
    fn = np.sum(~p & g)
    eps = 1e-12
    return {
        "accuracy": float((tp + tn) / (tp + tn + fp + fn + eps)),
        "sensitivity": float(tp / (tp + fn + eps)),
        "specificity": float(tn / (tn + fp + eps)),
        "precision": float(tp / (tp + fp + eps)),
        "dice": float(2 * tp / (2 * tp + fp + fn + eps)),
        "iou": float(tp / (tp + fp + fn + eps)),
    }