import cv2
import numpy as np


class Perceptron:
    """
    Binary Perceptron with Pocket Algorithm, Z-score feature scaling,
    and geometric margin scoring (scale-invariant decision threshold).
    """

    def __init__(self, learning_rate=0.01, epochs=200):
        self.lr = learning_rate
        self.epochs = epochs
        self.w = None
        self.b = 0.0
        self.mean = None
        self.std = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Standardize features so color histograms and edge grids share the same scale
        self.mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std = np.where(std < 1e-6, 1.0, std)
        X_norm = (X - self.mean) / self.std

        w = np.zeros(n_features, dtype=np.float32)
        b = 0.0
        best_w = w.copy()
        best_b = b
        best_errors = n_samples + 1

        for _ in range(self.epochs):
            indices = np.random.permutation(n_samples)
            for idx in indices:
                score = float(np.dot(X_norm[idx], w) + b)
                pred = 1 if score >= 0.0 else -1
                if pred != y[idx]:
                    w += self.lr * y[idx] * X_norm[idx]
                    b += self.lr * y[idx]

            preds = np.where(X_norm @ w + b >= 0.0, 1, -1)
            errors = int(np.sum(preds != y))
            if errors < best_errors:
                best_errors = errors
                best_w = w.copy()
                best_b = b
            if errors == 0:
                break

        self.w = best_w
        self.b = best_b
        return (n_samples - best_errors) / n_samples

    def decision_function(self, X):
        """Return signed geometric distance to the hyperplane: (w·x + b) / ||w||."""
        X_norm = (X - self.mean) / self.std
        norm_w = float(np.linalg.norm(self.w)) + 1e-6
        return (X_norm @ self.w + self.b) / norm_w


def extract_features_from_maps(hsv_crop, gray_crop):
    """
    Build a 116-D shift-tolerant feature vector from HSV and grayscale crops:
      - 32 HSV color histogram bins (robust to shifts & rotation)
      - 48 spatial HSV color grid values (4x4x3 coarse layout)
      - 36 Sobel edge-magnitude values (6x6 coarse shape)
    """
    # 1. Normalized HSV histograms
    h_hist = cv2.calcHist([hsv_crop], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv_crop], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv_crop], [2], None, [8], [0, 256]).flatten()
    h_hist /= h_hist.sum() + 1e-6
    s_hist /= s_hist.sum() + 1e-6
    v_hist /= v_hist.sum() + 1e-6

    # 2. Coarse 4x4 spatial HSV grid
    hsv_small = cv2.resize(hsv_crop, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    hsv_small[:, :, 0] /= 180.0
    hsv_small[:, :, 1] /= 255.0
    hsv_small[:, :, 2] /= 255.0
    spatial_hsv = hsv_small.flatten()

    # 3. Coarse 6x6 Sobel edge-magnitude grid
    gray_small = cv2.resize(gray_crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_grid = cv2.resize(mag, (6, 6), interpolation=cv2.INTER_AREA).flatten()

    return np.concatenate([h_hist, s_hist, v_hist, spatial_hsv, edge_grid]).astype(np.float32)


def extract_features(bgr_patch):
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY)
    return extract_features_from_maps(hsv, gray)


def compute_iou(box_a, box_b):
    """Intersection-over-Union for boxes formatted as (x1, y1, x2, y2)."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter + 1e-6)


def find_object_in_frame(frame, model, threshold=1.5, return_heatmap=False):
    """
    Scan the entire frame across multiple window scales, merge overlapping
    high-scoring windows around the strongest peak, and return (x1, y1, x2, y2).
    """
    orig_h, orig_w = frame.shape[:2]
    scan_w = 320
    scan_h = int(orig_h * (scan_w / orig_w))
    small = cv2.resize(frame, (scan_w, scan_h), interpolation=cv2.INTER_AREA)

    # Precompute color/gray maps once per frame for speed
    hsv_scan = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray_scan = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    window_sizes = (56, 84, 120, 160)
    stride = 20

    features = []
    boxes = []

    for ws in window_sizes:
        if ws > scan_h or ws > scan_w:
            continue
        for y in range(0, scan_h - ws + 1, stride):
            for x in range(0, scan_w - ws + 1, stride):
                feat = extract_features_from_maps(
                    hsv_scan[y : y + ws, x : x + ws],
                    gray_scan[y : y + ws, x : x + ws],
                )
                features.append(feat)
                boxes.append((x, y, x + ws, y + ws))

    if not features:
        return None, 0.0, None

    X_windows = np.array(features, dtype=np.float32)
    scores = model.decision_function(X_windows)

    heatmap = None
    if return_heatmap:
        heatmap = np.zeros((scan_h, scan_w), dtype=np.float32)
        for (x1, y1, x2, y2), sc in zip(boxes, scores):
            if sc > 0:
                heatmap[y1:y2, x1:x2] = np.maximum(heatmap[y1:y2, x1:x2], sc)
        heatmap = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score < threshold:
        return None, best_score, heatmap

    # Fuse all positive windows overlapping the peak detection for tighter localization
    peak_box = boxes[best_idx]
    cluster_boxes = []
    cluster_weights = []
    for box, sc in zip(boxes, scores):
        if sc >= threshold and compute_iou(box, peak_box) >= 0.25:
            cluster_boxes.append(box)
            cluster_weights.append(float(sc - threshold + 0.1))

    weights = np.array(cluster_weights, dtype=np.float32)
    weights /= weights.sum()
    merged = np.sum(np.array(cluster_boxes, dtype=np.float32) * weights[:, None], axis=0)

    # Map coordinates from scan resolution back to full camera frame
    scale_x = orig_w / float(scan_w)
    scale_y = orig_h / float(scan_h)
    x1 = int(np.clip(merged[0] * scale_x, 0, orig_w - 1))
    y1 = int(np.clip(merged[1] * scale_y, 0, orig_h - 1))
    x2 = int(np.clip(merged[2] * scale_x, 0, orig_w - 1))
    y2 = int(np.clip(merged[3] * scale_y, 0, orig_h - 1))

    return (x1, y1, x2, y2), best_score, heatmap


def augment_positive(frame, x1, y1, x2, y2):
    """Generate 4 variations (original, flip, zoom, shifted) from one positive capture."""
    h, w = frame.shape[:2]
    crop = frame[y1:y2, x1:x2]
    samples = [extract_features(crop), extract_features(cv2.flip(crop, 1))]

    # Slightly tighter inner crop (helps scale robustness)
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = max(4, bw // 12), max(4, bh // 12)
    inner = frame[y1 + pad_y : y2 - pad_y, x1 + pad_x : x2 - pad_x]
    if inner.size > 0:
        samples.append(extract_features(inner))

    # Slightly shifted crop (helps sliding-window alignment)
    shift = max(8, bw // 10)
    sx1, sx2 = max(0, x1 - shift), min(w, x2 - shift)
    if sx2 - sx1 > 20:
        samples.append(extract_features(frame[y1:y2, sx1:sx2]))

    return samples


def sweep_full_frame_negatives(frame):
    """Tile the whole empty frame at 2 scales to capture ~24 background negatives at once."""
    h, w = frame.shape[:2]
    samples = []
    for ws in (min(120, h // 2), min(200, h - 20)):
        step_x = max(1, (w - ws) // 4)
        step_y = max(1, (h - ws) // 3)
        for y in range(0, h - ws + 1, step_y):
            for x in range(0, w - ws + 1, step_x):
                samples.append(extract_features(frame[y : y + ws, x : x + ws]))
    return samples


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    model = Perceptron(learning_rate=0.01, epochs=200)
    X_data, y_data = [], []

    mode = "TRAIN"
    threshold = 1.5
    box_size = 180
    show_heatmap = False

    # Temporal smoother keeps the green box steady while tracking
    smooth_box = None
    miss_streak = 0
    last_box = None

    status_msg = "1) Press [B] on empty background  2) Hold object in box & press [P]  3) Press [T]"

    print("--- Controls ---")
    print("[B] Auto-capture full-frame background negatives (object out of view)")
    print("[P] Capture Positive sample (+3 augmentations) inside blue box")
    print("[N] Capture single Negative sample inside blue box")
    print("[ [ / ] ] Shrink / grow blue training box")
    print("[T] Train Perceptron & start full-frame detection")
    print("[X] (Detect Mode) Mark current green box as FALSE POSITIVE & retrain")
    print("[H] (Detect Mode) Toggle Perceptron score heatmap overlay")
    print("[+ / -] Raise / lower detection threshold")
    print("[M] Return to Training Mode | [R] Reset | [Q] Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()
        h, w = frame.shape[:2]

        box_size = int(np.clip(box_size, 80, min(h, w) - 40))
        gx1 = (w - box_size) // 2
        gy1 = (h - box_size) // 2
        gx2, gy2 = gx1 + box_size, gy1 + box_size

        pos_count = sum(1 for lbl in y_data if lbl == 1)
        neg_count = sum(1 for lbl in y_data if lbl == -1)

        if mode == "TRAIN":
            cv2.rectangle(display, (gx1, gy1), (gx2, gy2), (255, 180, 0), 2)
            cv2.putText(
                display,
                f"OBJECT BOX ({box_size}px) - [ / ] to resize",
                (gx1, max(gy1 - 10, 75)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 180, 0),
                2,
            )

        elif mode == "DETECT":
            box, score, heatmap = find_object_in_frame(
                frame, model, threshold=threshold, return_heatmap=show_heatmap
            )

            if show_heatmap and heatmap is not None and heatmap.max() > 0:
                norm_map = np.clip(heatmap / max(threshold * 2.0, 1e-3), 0, 1)
                color_map = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
                display = cv2.addWeighted(display, 0.72, color_map, 0.28, 0)

            if box is not None:
                miss_streak = 0
                if smooth_box is None:
                    smooth_box = np.array(box, dtype=np.float32)
                else:
                    # Smoothly track object movement across frames
                    smooth_box = 0.55 * smooth_box + 0.45 * np.array(box, dtype=np.float32)

                bx1, by1, bx2, by2 = smooth_box.astype(int)
                last_box = (bx1, by1, bx2, by2)

                # Green bounding box tracking the object anywhere in the frame
                cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 255, 0), 3)
                cv2.putText(
                    display,
                    f"FOUND (margin: {score:.2f})",
                    (bx1, max(by1 - 10, 78)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
            else:
                miss_streak += 1
                if miss_streak >= 3:
                    smooth_box = None
                    last_box = None
                cv2.putText(
                    display,
                    f"Searching frame... (max margin: {score:.2f}, thresh: {threshold:.1f})",
                    (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (180, 180, 180),
                    2,
                )

        # Top HUD bar
        cv2.rectangle(display, (0, 0), (w, 65), (25, 25, 25), -1)
        cv2.putText(
            display,
            f"MODE: {mode} | Pos: {pos_count} | Neg: {neg_count} | Thresh: {threshold:.1f}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            status_msg,
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 225, 255),
            1,
        )

        cv2.imshow("Perceptron Full-Frame Object Finder", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("[") and mode == "TRAIN":
            box_size -= 20

        elif key == ord("]") and mode == "TRAIN":
            box_size += 20

        elif key == ord("b") and mode == "TRAIN":
            negs = sweep_full_frame_negatives(frame)
            X_data.extend(negs)
            y_data.extend([-1] * len(negs))
            status_msg = f"Captured {len(negs)} full-frame background negatives!"

        elif key == ord("p") and mode == "TRAIN":
            samples = augment_positive(frame, gx1, gy1, gx2, gy2)
            X_data.extend(samples)
            y_data.extend([1] * len(samples))
            status_msg = f"Captured object (+{len(samples)} augmented positives)"

        elif key == ord("n") and mode == "TRAIN":
            X_data.append(extract_features(frame[gy1:gy2, gx1:gx2]))
            y_data.append(-1)
            status_msg = f"Captured single negative sample (#{neg_count + 1})"

        elif key == ord("t"):
            if pos_count < 4 or neg_count < 4:
                status_msg = "Press [B] for background and [P] at least twice for your object first!"
            else:
                acc = model.fit(np.array(X_data, dtype=np.float32), np.array(y_data, dtype=np.int32))
                smooth_box = None
                last_box = None
                mode = "DETECT"
                status_msg = f"Trained ({acc * 100:.1f}% acc) | [X] fixes false box | [H] heatmap"

        elif key == ord("x") and mode == "DETECT" and last_box is not None:
            bx1, by1, bx2, by2 = last_box
            crop = frame[by1:by2, bx1:bx2]
            if crop.size > 0:
                X_data.append(extract_features(crop))
                y_data.append(-1)
                acc = model.fit(np.array(X_data, dtype=np.float32), np.array(y_data, dtype=np.int32))
                smooth_box = None
                status_msg = f"Added hard negative & retrained ({acc * 100:.1f}% acc)"

        elif key == ord("h") and mode == "DETECT":
            show_heatmap = not show_heatmap
            status_msg = f"Heatmap {'ON' if show_heatmap else 'OFF'}"

        elif key == ord("m"):
            mode = "TRAIN"
            status_msg = "Training Mode: [B] background sweep, [P] positive, [T] retrain"

        elif key in (ord("+"), ord("=")):
            threshold += 0.25
            status_msg = f"Threshold increased to {threshold:.2f}"

        elif key == ord("-"):
            threshold = max(0.0, threshold - 0.25)
            status_msg = f"Threshold decreased to {threshold:.2f}"

        elif key == ord("r"):
            X_data.clear()
            y_data.clear()
            smooth_box = None
            last_box = None
            mode = "TRAIN"
            status_msg = "Dataset cleared. Press [B] on empty background, then [P] on object."

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()