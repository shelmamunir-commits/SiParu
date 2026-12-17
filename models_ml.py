import os
import pickle
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from skimage.feature import graycomatrix, graycoprops

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def apply_lung_clahe(bgr_img):
    """Preprocessing CLAHE untuk menonjolkan kontras jaringan paru & kavitas."""
    if len(bgr_img.shape) == 3:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr_img.copy()

    gray_512 = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_512)

    # Estimasi masker area paru (non-background hitam di tepi)
    _, lung_mask = cv2.threshold(enhanced, 15, 1, cv2.THRESH_BINARY)
    lung_mask = cv2.morphologyEx(
        lung_mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    rgb_512 = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return rgb_512, enhanced, lung_mask


def preprocess_tensor(rgb_512):
    """Normalisasi ImageNet standar untuk encoder ResNet34 U-Net."""
    img = rgb_512.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    return tensor


def get_upper_lung_mask(lung_mask):
    ys, _ = np.where(lung_mask > 0)
    if len(ys) == 0:
        return lung_mask
    y_min, y_max = ys.min(), ys.max()
    cutoff = int(y_min + 0.60 * (y_max - y_min))
    upper = lung_mask.copy()
    upper[cutoff:, :] = 0
    return upper


def extract_clean_mask(prob_map, lung_mask, thresh=0.35):
    raw = ((prob_map >= thresh) & (lung_mask == 1)).astype(np.uint8)
    if np.sum(raw) == 0:
        return raw
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    comps = [(l, stats[l, cv2.CC_STAT_AREA]) for l in range(1, num_l) if 25 <= stats[l, cv2.CC_STAT_AREA] <= 3000]
    comps = sorted(comps, key=lambda x: x[1], reverse=True)[:2]
    out = np.zeros_like(raw)
    for l, _ in comps:
        out[labels == l] = 1
    return out


def extract_features_20(g_clahe, lung, prob_orig, cand_mask):
    """Ekstraksi 20 fitur untuk Random Forest Scratch (Shelma)."""
    upper_lung = get_upper_lung_mask(lung)
    lung_area = max(np.sum(lung > 0), 1)
    cand_area = np.sum(cand_mask > 0)
    area_ratio = cand_area / lung_area

    p_lung = prob_orig[lung > 0]
    max_prob = float(np.max(p_lung)) if len(p_lung) > 0 else 0.0
    p995_prob = float(np.percentile(p_lung, 99.5)) if len(p_lung) > 0 else 0.0
    p98_prob = float(np.percentile(p_lung, 98.0)) if len(p_lung) > 0 else 0.0
    sum_prob = float(np.sum(prob_orig[prob_orig >= 0.25])) / lung_area

    roi = cand_mask if cand_area > 0 else upper_lung
    px = g_clahe[roi > 0].astype(np.float64)
    if len(px) == 0:
        px = np.array([0.0])

    mean_v, std_v = np.mean(px), np.std(px) + 1e-6
    skew_v = np.mean(((px - mean_v) / std_v) ** 3)
    kurt_v = np.mean(((px - mean_v) / std_v) ** 4)
    p10_v, _, p90_v = np.percentile(px, [10, 50, 90])

    if cand_area > 0:
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        inner = cv2.erode(cand_mask, k7, iterations=1)
        rim = cv2.subtract(cv2.dilate(cand_mask, k7, iterations=1), cand_mask)
        inner_m = np.mean(g_clahe[inner > 0]) if np.sum(inner > 0) > 0 else mean_v
        rim_m = np.mean(g_clahe[rim > 0]) if np.sum(rim > 0) > 0 else mean_v
        cav_contrast = rim_m - inner_m
        cnts, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c_max = max(cnts, key=cv2.contourArea)
        circ = (4 * np.pi * cv2.contourArea(c_max)) / ((cv2.arcLength(c_max, True) + 1e-6) ** 2)
    else:
        cav_contrast, circ = 0.0, 0.0

    grad = np.sqrt(
        cv2.Sobel(g_clahe, cv2.CV_64F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(g_clahe, cv2.CV_64F, 0, 1, ksize=3) ** 2
    )
    edge_mean = np.mean(grad[roi > 0]) if np.sum(roi > 0) > 0 else 0.0

    ys, xs = np.where(roi > 0)
    patch = g_clahe[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if len(ys) > 0 else g_clahe
    glcm = graycomatrix(
        (patch // 8).astype(np.uint8),
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_f = [
        np.mean(graycoprops(glcm, p))
        for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    ]

    return np.array(
        [
            max_prob, p995_prob, p98_prob, sum_prob, area_ratio,
            mean_v, std_v, skew_v, kurt_v, p10_v, p90_v,
            cav_contrast, circ, edge_mean, *glcm_f,
        ],
        dtype=np.float64,
    )


def extract_features_35_37(img_512, cav_prob_map, target_dim=35):
    """Ekstraksi 35 fitur (Khaira SVM Lib) & 37 fitur v4 (Fitri SVM Scratch)."""
    vals = img_512.astype(np.float32)
    mu_i = float(np.mean(vals))
    sd_i = float(np.std(vals)) + 1e-6
    norm_i = (vals - mu_i) / sd_i

    p_512 = (cav_prob_map >= 0.35).astype(np.uint8)
    roi_mask = p_512.copy()
    if roi_mask.sum() < 15:
        prob_th = max(0.15, float(np.percentile(cav_prob_map, 98.5)))
        roi_mask = (cav_prob_map >= prob_th).astype(np.uint8)
    if roi_mask.sum() < 15:
        lung_box = np.zeros_like(vals, dtype=np.uint8)
        lung_box[70:430, 80:430] = 1
        dark_th = np.percentile(vals[lung_box == 1], 18)
        roi_mask = np.logical_and(vals <= dark_th, lung_box == 1).astype(np.uint8)

    num_l, lbls, st, _ = cv2.connectedComponentsWithStats(roi_mask)
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_rg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    diffs, walls, cores, means, stds, circs = [], [], [], [], [], []
    for k in range(1, num_l):
        if st[k, cv2.CC_STAT_AREA] < 15:
            continue
        cm = (lbls == k).astype(np.uint8)
        cv_arr = norm_i[cm == 1]

        er = cv2.erode(cm, k_er, iterations=1)
        rim = np.logical_and(cm == 1, er == 0)
        c_v = float(np.mean(norm_i[er == 1])) if er.sum() >= 4 else float(np.percentile(cv_arr, 20))
        r_v = float(np.mean(norm_i[rim])) if rim.sum() >= 4 else float(np.percentile(cv_arr, 80))

        dl = cv2.dilate(cm, k_rg, iterations=1)
        rg = np.logical_and(dl == 1, cm == 0)
        w_v = float(np.median(norm_i[rg])) if rg.sum() > 0 else r_v

        diffs.append(r_v - c_v)
        walls.append(w_v - c_v)
        cores.append(c_v)
        means.append(float(np.mean(cv_arr)))
        stds.append(float(np.std(cv_arr)))

        cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            a = cv2.contourArea(cnts[0])
            p = cv2.arcLength(cnts[0], True)
            circs.append((4.0 * np.pi * a) / (p ** 2) if p > 0 else 0.0)

    if not diffs:
        diffs = walls = cores = means = stds = circs = [0.0]

    max_cav_prob = float(np.max(cav_prob_map))
    mean_cav_prob = float(np.mean(cav_prob_map[roi_mask == 1])) if roi_mask.sum() > 0 else 0.0

    # FIXED: p95_prob dan sum_prob dimasukkan SEBELUM GLCM agar urutan 37 fitur cocok dengan .pkl
    feats = [
        float(np.max(diffs)), float(np.mean(diffs)), float(np.max(walls)),
        float(np.min(cores)), float(np.min(means)), float(np.max(stds)),
        float(np.max(circs)), float(len(diffs)), float(roi_mask.sum()) / float(512 * 512),
        max_cav_prob, mean_cav_prob,
    ]
    if target_dim == 37:
        p95_prob = float(np.percentile(cav_prob_map, 95.0))
        sum_prob = float(np.sum(cav_prob_map >= 0.3)) / float(512 * 512)
        feats.extend([p95_prob, sum_prob])

    best_k = int(np.argmax(diffs)) + 1
    tm = (lbls == best_k).astype(np.uint8) if best_k < num_l else roi_mask
    ys, xs = np.where(tm == 1)
    if len(ys) > 0:
        roi = (
            img_512[max(0, ys.min() - 6) : min(512, ys.max() + 7), max(0, xs.min() - 6) : min(512, xs.max() + 7)]
            // 8
        ).astype(np.uint8)
    else:
        roi = (img_512 // 8).astype(np.uint8)
    if roi.shape[0] < 4 or roi.shape[1] < 4:
        roi = (img_512 // 8).astype(np.uint8)

    glcm = graycomatrix(
        roi,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        feats.extend(graycoprops(glcm, prop).mean(axis=0).tolist())

    return np.array(feats, dtype=np.float64)


class SiParuPredictor:
    _UNET_RF = "unet_cavity_20ep_clean.pth"
    _UNET_SVM = "siparu_unet_svmlib.pth"
    _BUNDLE_RF = "siparu_rf_bundle.pkl"
    _BUNDLE_SVM_LIB = "siparu_svm_lib.pkl"
    _BUNDLE_SVM_SCRATCH = "siparu_svm_scratch.pkl"

    def __init__(self):
        # Model dimuat secara lazy agar startup Streamlit Cloud lebih ringan.
        self._unets = {}
        self._bundles = {}

    def _get_unet(self, filename):
        if filename not in self._unets:
            self._unets[filename] = self._load_unet(filename)
        return self._unets[filename]

    def _get_bundle(self, filename):
        if filename not in self._bundles:
            self._bundles[filename] = self._load_pkl(filename)
        return self._bundles[filename]

    def _load_unet(self, filename):
        path = os.path.join(MODEL_DIR, filename)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return None
        state = torch.load(path, map_location=DEVICE)
        num_classes = state["segmentation_head.0.weight"].shape[0]
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        ).to(DEVICE)
        model.load_state_dict(state)
        model.eval()
        return model

    def _load_pkl(self, filename):
        path = os.path.join(MODEL_DIR, filename)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def _predict_rf_tree(self, x, node):
        if "leaf" in node:
            return node["leaf"]
        return self._predict_rf_tree(x, node["l"] if x[node["f"]] <= node["t"] else node["r"])

    def _predict_rf(self, feat_20, b):
        x_scaled = (feat_20 - b["mean"]) / b["scale"]
        preds = [self._predict_rf_tree(x_scaled, tree) for tree in b["trees"]]
        prob = float(np.mean(np.array(preds) == 1))
        thresh = float(b.get("threshold", 0.5))
        label = "CAVITY" if prob >= thresh else "NON-CAVITY"
        return label, prob

    def _predict_svm_lib(self, feat_35, b):
        x_scaled = b["scaler"].transform(feat_35.reshape(1, -1))
        prob = float(b["model"].predict_proba(x_scaled)[0, 1])
        thresh = float(b.get("threshold", 0.5))
        label = "CAVITY" if prob >= thresh else "NON-CAVITY"
        return label, prob

    def _predict_svm_scratch(self, feat_37, b):
        x_rob = (feat_37 - b["med"]) / b["scale_rob"]
        lo, hi = b["clip_range"]
        x_rob = np.clip(x_rob, lo, hi)
        x_std = (x_rob - b["mean"]) / b["scale"]
        x_sel = x_std[b["selected_feature_idx"]]
        diff = b["X_train"] - x_sel.reshape(1, -1)
        sq_dist = np.sum(diff ** 2, axis=1)
        K = np.exp(-float(b["gamma"]) * sq_dist)
        decision = float(np.sum(b["alpha"] * b["y_signed"] * K) + b["b"])
        prob = float(1.0 / (1.0 + np.exp(-decision)))
        label = "CAVITY" if decision >= 0.0 else "NON-CAVITY"
        return label, prob

    def predict(self, image_path, model_choice="svm_scratch", save_vis_path=None):
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError("File gambar tidak dapat dibaca.")

        rgb_512, gray_clahe, lung_mask = apply_lung_clahe(bgr)
        tensor = preprocess_tensor(rgb_512)

        # Gunakan U-Net sesuai model classifier yang dipilih
        if model_choice == "rf_scratch":
            active_unet = self._get_unet(self._UNET_RF) or self._get_unet(self._UNET_SVM)
        else:
            active_unet = self._get_unet(self._UNET_SVM) or self._get_unet(self._UNET_RF)

        if active_unet is None:
            raise FileNotFoundError("File bobot U-Net (.pth) tidak ditemukan di folder models/.")

        with torch.no_grad():
            logits = active_unet(tensor)
            if logits.shape[1] == 1:
                prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()
            else:
                # Pada model 20-channel, channel 2 merupakan channel lesi kavitas
                probs = torch.softmax(logits, dim=1)[0]
                prob_map = probs[2].cpu().numpy()

        prob_lung = prob_map * lung_mask
        cand_mask = extract_clean_mask(prob_lung, lung_mask, thresh=0.35)

        if model_choice == "rf_scratch":
            rf_bundle = self._get_bundle(self._BUNDLE_RF)
            if rf_bundle is None:
                raise FileNotFoundError("File siparu_rf_bundle.pkl tidak ditemukan di folder models/.")
            feats = extract_features_20(gray_clahe, lung_mask, prob_lung, cand_mask)
            label, prob = self._predict_rf(feats, rf_bundle)
            model_name = "Random Forest Scratch (40 Trees)"
        elif model_choice == "svm_lib":
            svm_lib_bundle = self._get_bundle(self._BUNDLE_SVM_LIB)
            if svm_lib_bundle is None:
                raise FileNotFoundError("File siparu_svm_lib.pkl tidak ditemukan di folder models/.")
            feats = extract_features_35_37(gray_clahe, prob_lung, target_dim=35)
            label, prob = self._predict_svm_lib(feats, svm_lib_bundle)
            model_name = "SVM RBF Library (Scikit-Learn)"
        else:
            svm_scratch_bundle = self._get_bundle(self._BUNDLE_SVM_SCRATCH)
            if svm_scratch_bundle is None:
                raise FileNotFoundError("File siparu_svm_scratch.pkl tidak ditemukan di folder models/.")
            feats = extract_features_35_37(gray_clahe, prob_lung, target_dim=37)
            label, prob = self._predict_svm_scratch(feats, svm_scratch_bundle)
            model_name = "SVM RBF From Scratch (Dual Optimization)"

        vis_mask = cand_mask.copy()
        if label == "CAVITY" and np.sum(vis_mask) == 0:
            p_vals = prob_lung[lung_mask > 0]
            if len(p_vals) > 0 and np.max(p_vals) > 0.05:
                adaptive_th = max(0.10, float(np.percentile(p_vals, 98.5)))
                vis_mask = extract_clean_mask(prob_lung, lung_mask, thresh=adaptive_th)

        overlay = rgb_512.copy()

        norm_prob = np.clip(prob_lung / (np.max(prob_lung) + 1e-6), 0, 1)
        heatmap = cv2.applyColorMap((norm_prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_region = (norm_prob > 0.45) & (lung_mask == 1)
        if np.any(heat_region):
            overlay[heat_region] = cv2.addWeighted(
                overlay[heat_region], 0.65, heatmap[heat_region], 0.35, 0
            )

        if np.sum(vis_mask) > 0:
            color_mask = np.zeros_like(overlay)
            color_mask[vis_mask == 1] = (45, 65, 245)
            overlay = cv2.addWeighted(overlay, 0.72, color_mask, 0.50, 0)
            cnts, _ = cv2.findContours(vis_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, (0, 235, 255), 2)

        if save_vis_path:
            cv2.imwrite(save_vis_path, overlay)

        lung_px = max(int(np.sum(lung_mask > 0)), 1)
        cav_px = int(np.sum(vis_mask > 0))
        area_pct = round((cav_px / lung_px) * 100.0, 2)
        max_unet_prob = round(float(np.max(prob_lung)) * 100.0, 1)

        return {
            "label": label,
            "confidence": round(prob * 100.0, 1) if label == "CAVITY" else round((1.0 - prob) * 100.0, 1),
            "raw_prob": round(prob * 100.0, 1),
            "model_name": model_name,
            "area_pct": area_pct,
            "max_unet_prob": max_unet_prob,
            "n_features": len(feats),
        }
