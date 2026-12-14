from pathlib import Path
import numpy as np
from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt
from run import ALPHAS

pack = load_pack(Path('data/my_data'))
r, g, s = pack.real, pack.gen, pack.sim
val = r['honest_val_mask'].astype(bool)
x, y = r['emb'][~val], r['label'][~val]
sx, sy, _ = sim_adapt.sanitize_sim_pool(s['emb'], s['label'])
gap = sim_adapt.estimate_real_gap(sx, r['unlabeled_night_rain_emb'])
sx = sim_adapt.apply_targeted_dr(sx, gap, seed=12)


def pool(iou=.6, score=.55):
    trusted, _ = label_trust.filter_label_trust(g, iou, score)
    mask, _ = curation.dedup_and_decontaminate(g['emb'], trusted, r['emb'][val])
    return np.vstack((g['emb'][mask], sx)), np.r_[g['label'][mask], sy]


def sweep(features, labels):
    rows = []
    for a in ALPHAS:
        model = train_detector_head(*mixing.make_same_budget_mix(x, y, features, labels, a))
        p = model.predict_proba(r['emb'][val])
        m = audit.slice_metrics(r['label'][val], p, r['slice_id'][val])['per_slice']
        rows.append(dict(alpha=a, day_clear_f1=m['day_clear']['f1'],
                         day_clear_recall=m['day_clear']['recall'], night_rain_recall=m['night_rain']['recall']))
    for row in rows:
        print(*(round(v, 5) for v in row.values()))
    choice = mixing.select_mix_ratio(rows, .04)
    print('alpha, recall', choice['selected_alpha'], choice['selected_night_rain_recall'])


if __name__ == '__main__':
    candidates = []
    for i in range(30, 91, 5):
        for j in range(30, 91, 5):
            keep, _ = label_trust.filter_label_trust(g, i/100, j/100)
            q = label_trust.audit_filter_quality(keep, g['audit_mask'], g['audit_is_clean'])
            if q['clean_precision_kept'] >= .98:
                candidates.append((q['kept_in_audit'], int(keep.sum()), i, j))
    n, total, i, j = max(candidates)
    print(g['audit_mask'].sum(), n, total, i, j)
    sweep(*pool())
    sweep(*pool(i/100, j/100))
