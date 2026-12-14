import numpy as np
from lib.model import train_detector_head
from stretch.tune_trust import pool, sweep, x, y

if __name__ == '__main__':
    features, labels = pool()
    k = len(labels) // 2
    p = train_detector_head(x, y).predict_proba(features)
    hard = np.argsort(np.abs(p - .5), kind='stable')[:k]
    random = np.random.default_rng(42).choice(len(labels), k, replace=False)
    for ids in (random, hard):
        print(k, np.abs(p[ids] - .5).mean())
        sweep(features[ids], labels[ids])
