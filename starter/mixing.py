"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            errs.append(m.sum() / n * abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    return float(sum(errs)) if errs else 0.0


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0 <= alpha <= 0.95:
        raise ValueError('alpha outside [0, 0.95]')
    b = len(real_y)
    if not alpha or not len(synth_y):
        return real_X.copy(), real_y.copy(), np.ones(b)
    w = np.concatenate((np.full(b, 1.0 - alpha), np.full(len(synth_y), alpha * b / len(synth_y))))
    return np.vstack((real_X, synth_X)), np.concatenate((real_y, synth_y)), w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def guard(row):
        return row.get('day_clear_f1', row['day_clear_recall'])

    rows = sorted(sweep_rows, key=lambda r: r['alpha'])
    base = rows[0]
    limit = guard(base) - max_day_drop
    eligible, rejected = [], []
    for row in rows:
        if (guard(row) + 1e-12 >= limit and
                row['day_clear_recall'] + 1e-12 >= base['day_clear_recall'] - max_day_drop):
            eligible.append(row)
        else:
            rejected.append(row['alpha'])
    peak = max(r['night_rain_recall'] for r in eligible)
    best = next(r for r in eligible if r['night_rain_recall'] >= peak - 1e-9)
    return dict(selected_alpha=best['alpha'], baseline_day_clear_f1=guard(base),
                min_allowed_day_clear_f1=limit, selected_day_clear_f1=guard(best),
                selected_day_clear_recall=best['day_clear_recall'],
                selected_night_rain_recall=best['night_rain_recall'],
                eligible_alphas=[r['alpha'] for r in eligible], rejected_alphas=rejected)


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    from starter.audit import _binary_prf

    neg = (slice_ids == 0) & (y_true == 0)
    nr = slice_ids == 3
    rows = []
    for i in range(15, 86, 5):
        pred = y_prob >= i / 100
        scores = _binary_prf(y_true[nr], pred[nr])
        rows.append(dict(threshold=i / 100, night_rain_f1=scores['f1'],
                         night_rain_recall=scores['recall'],
                         day_clear_fpr=float(pred[neg].mean()) if neg.any() else 0.0))
    limit = max(max_day_fpr, min(r['day_clear_fpr'] for r in rows))
    valid = [r for r in rows if r['day_clear_fpr'] <= limit]
    peak = max(r['night_rain_f1'] for r in valid)
    return min((r for r in valid if r['night_rain_f1'] >= peak - 1e-9),
               key=lambda r: abs(round(100 * r['threshold']) - 50))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    keep, _ = curation.dedup_and_decontaminate(gen_pack['emb'], trusted, real_val_X)
    sx, sy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    if len(sx) and len(real_unlabeled_nr):
        gap = sim_adapt.estimate_real_gap(sx, real_unlabeled_nr)
        sx = sim_adapt.apply_targeted_dr(sx, gap, seed=12)
    x = np.vstack((gen_pack['emb'][keep], sx))
    y = np.concatenate((gen_pack['label'][keep], sy))
    # Balance synthetic classes without discarding minority examples.
    best_score = -np.inf
    for alpha in (0, .05, .1, .15, .2, .25, .3, .4, .5, .6, .75):
        features, labels, weights = make_same_budget_mix(real_train_X, real_train_y, x, y, alpha)
        if alpha and len(np.unique(y)) == 2:
            weights[len(real_train_y):] *= len(y) / (2 * np.bincount(y.astype(int))[y.astype(int)])
        model = train_detector_head(features, labels, weights)
        p = model.predict_proba(real_val_X)
        ece = expected_calibration_error(real_val_y, p)
        for t in (.5, .45, .55, .4, .6, .35, .65):
            metrics = audit.slice_metrics(real_val_y, p, real_val_slices, t)['per_slice']
            day = metrics['day_clear']['f1']
            if alpha == 0 and t == .5:
                floor = day - .02
            score = metrics['night_rain']['f1'] + .4 * day - .6 * ece
            if day >= floor and score > best_score:
                best_score = score
                best = dict(w=model.w.copy(), b=float(model.b), threshold=t)
    return best
