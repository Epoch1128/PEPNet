import pickle as pkl
import os
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from data import UltraDataTamp
from model import ResU_Net
from tqdm import tqdm
from utils import calc_metrics
from sklearn.metrics import roc_auc_score


parser = argparse.ArgumentParser(description="Prediction with Spots Images")
parser.add_argument('--checkpoints', type=str)
parser.add_argument('--gpu', default='0', type=str)
args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
with open('./split_all.pkl', 'rb') as file:
    prefixs = pkl.load(file)

val_prefix = prefixs["val"][0]
print("Load Dataset...")

test_data = UltraDataTamp(val_prefix)

print(f'length of test data: {len(test_data)}')
test_loader = DataLoader(test_data, batch_size=4, shuffle=False, num_workers=8, pin_memory=True)
save_dir = os.path.join("./")
os.makedirs(save_dir, exist_ok=True)

model = ResU_Net(1, 1, 5)

model_state_dict = torch.load(args.checkpoints)['state_dict']
model.load_state_dict(model_state_dict)


model.to(device)
print("Start inference...")
model.eval()

prob_list, gt_list, pred_mask_list, gt_mask_list = [], [], [], []
pred_ct_list, gt_ct_list = [], []
name_list = []
for data in tqdm(test_loader):
    img = data[0].to(device)
    label, mask, gtct = data[1]['label'], data[1]['mask'], data[1]['ct']
    name_list.extend(data[1]['name'])
    
    pred_mask, pred_view, pred_ct = model(img)
    pred_mask = pred_mask.detach().cpu().numpy().squeeze(1)
    pred_view = pred_view.detach().cpu().numpy()
    pred_ct = pred_ct.detach().cpu().numpy()
    prob_list.append(pred_view)
    gt_list.append(label)
    pred_mask_list.append(pred_mask)
    gt_mask_list.append(mask.squeeze(1))
    pred_ct_list.append(pred_ct)
    gt_ct_list.append(gtct.numpy())

prob_mat = np.concatenate(prob_list, axis=0)
gt_mat = np.concatenate(gt_list, axis=0)
pred_mask_mat = np.concatenate(pred_mask_list, axis=0)
gt_mask_mat = np.concatenate(gt_mask_list, axis=0)
pred_ct_mat = np.concatenate(pred_ct_list)
gt_ct_mat = np.concatenate(gt_ct_list)
save_dict = {
    'prob': prob_mat,
    'gt': gt_mat,
    'pred_mask': pred_mask_mat,
    'gt_mask': gt_mask_mat,
    'pred_ct': pred_ct_mat,
    'gt_ct': gt_ct_mat
}
metric_dict, dice_scores = calc_metrics(save_dict, num_classes=5)
auc = roc_auc_score(save_dict['gt_ct'], save_dict['pred_ct'][:, 1])
save_dict.update(
    {
        'dice': dice_scores
    }
)
metric_dict.update(
    {
        'ct_auc': auc
    }
)
save_df = pd.DataFrame(
    {
        'dice': dice_scores
    }, index=name_list
)
save_df.to_csv('./results/dice.tsv', sep='\t')
