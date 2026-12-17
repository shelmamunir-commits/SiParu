import io
import joblib
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()

rf_model = joblib.load("rf_cavity_model.pkl")
scaler = joblib.load("scaler_cavity.pkl")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

def compute_glcm_features(img_q, levels=32, distances=(1, 2, 4), angles=(0, 45, 90, 135)):
    # Hitung GLCM pakai NumPy murni (jauh lebih ringan dari skimage)
    h, w = img_q.shape
    contrasts, dissims, homogs, energies, corrs = [], [], [], [], []
    i_idx, j_idx = np.indices((levels, levels))
    diff = i_idx - j_idx
    abs_diff = np.abs(diff)
    sq_diff = diff ** 2

    for d in distances:
        for ang in angles:
            if ang == 0:
                p1, p2 = img_q[:, :-d], img_q[:, d:]
            elif ang == 90:
                p1, p2 = img_q[:-d, :], img_q[d:, :]
            elif ang == 45:
                p1, p2 = img_q[d:, :-d], img_q[:-d, d:]
            else:  # 135
                p1, p2 = img_q[:-d, :-d], img_q[d:, d:]

            glcm = np.zeros((levels, levels), dtype=np.float64)
            np.add.at(glcm, (p1.ravel(), p2.ravel()), 1)
            np.add.at(glcm, (p2.ravel(), p1.ravel()), 1)
            total = glcm.sum()
            if total > 0:
                glcm /= total

            contrasts.append(np.sum(glcm * sq_diff))
            dissims.append(np.sum(glcm * abs_diff))
            homogs.append(np.sum(glcm / (1.0 + sq_diff)))
            energies.append(np.sqrt(np.sum(glcm ** 2)))

            mu_i = np.sum(i_idx * glcm)
            mu_j = np.sum(j_idx * glcm)
            std_i = np.sqrt(np.sum(((i_idx - mu_i) ** 2) * glcm))
            std_j = np.sqrt(np.sum(((j_idx - mu_j) ** 2) * glcm))
            if std_i > 0 and std_j > 0:
                corrs.append(np.sum((i_idx - mu_i) * (j_idx - mu_j) * glcm) / (std_i * std_j))
            else:
                corrs.append(0.0)

    return (
        float(np.mean(contrasts)),
        float(np.mean(dissims)),
        float(np.mean(homogs)),
        float(np.mean(energies)),
        float(np.mean(corrs)),
    )

def extract_features_from_bytes(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((512, 512))
    gray = np.array(img, dtype=np.uint8)

    lung_mask = gray > 5
    if not np.any(lung_mask):
        lung_mask = np.ones_like(gray, dtype=bool)

    pixels = gray[lung_mask].astype(np.float64)
    mean_val = float(np.mean(pixels))
    std_val  = float(np.std(pixels))
    if std_val > 0:
        z = (pixels - mean_val) / std_val
        skew_val = float(np.mean(z ** 3))
        kurt_val = float(np.mean(z ** 4) - 3.0)
    else:
        skew_val, kurt_val = 0.0, 0.0

    p25, p50, p75, p95 = [float(x) for x in np.percentile(pixels, [25, 50, 75, 95])]

    hist, _ = np.histogram(pixels, bins=32, range=(0, 256), density=True)
    hist = hist + 1e-10
    ent_val = float(-np.sum(hist * np.log(hist)))

    img_q = (gray // 8).astype(np.uint8)
    contrast, dissimilar, homogeneity, energy, correlation = compute_glcm_features(img_q)

    return np.array([[
        mean_val, std_val, skew_val, kurt_val, ent_val,
        p25, p50, p75, p95,
        contrast, dissimilar, homogeneity, energy, correlation
    ]])
