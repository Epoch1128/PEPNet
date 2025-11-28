import pickle as pkl
import numpy as np
from scipy import stats
from glob import glob
from sklearn.metrics import roc_auc_score

def mean_ci_t(x, confidence=0.95):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]          # 去除缺失
    n  = x.size
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)  # 标准误
    alpha = 1 - confidence
    tcrit = stats.t.ppf(1 - alpha/2, df=n-1)
    half_width = tcrit * se
    return mean, (mean - half_width, mean + half_width)

auc_list = []
for file_pth in glob('/data1/data/heart/results_update1023/res50_cls/*/best.pkl'):
    save_name = file_pth.split('/')[-2]
    with open(file_pth, 'rb') as file:
        val_res = pkl.load(file)

    auc = roc_auc_score(val_res['gt_disease'], val_res['pred_disease'][:, 1])
    auc_list.append(auc)

    import pandas as pd

    pd.DataFrame(
        {
            'gt': val_res['gt_disease'], 'pred': val_res['pred_disease'][:, 1]
        }
    ).to_csv(f'./roc_curve/res50_{save_name}.tsv', sep='\t')

# mean, (lo, hi) = mean_ci_t(np.array(auc_list), confidence=0.95)
# print(f"average AUC: {mean:.4f}")
# print(f"95% CI: {lo:.4f}-{hi:.4f}")