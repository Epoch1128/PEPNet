import torch
import os
import argparse
import numpy as np
import pickle as pkl
import json
import warnings
warnings.filterwarnings("ignore")
from data import UltraDataTamp, TwoStreamBatchSampler
from torch.utils.data import DataLoader
from model import ResU_Net, SwinFCNWithClassification
from tqdm import tqdm
from utils import save_checkpoint, setup_seed
from torch.optim import Adam
from utils import calc_loss, calc_metrics, softmax_kl_loss
from sklearn.metrics import f1_score, roc_auc_score
from torch.nn import functional as F
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

def main():
    parser = argparse.ArgumentParser(description="Prediction with Spots Images")
    parser.add_argument('--seed', default=47, type=int)
    parser.add_argument('--gpu', default='0', type=str)

    # data
    # parser.add_argument('--root_dir', type=str, default='./')
    parser.add_argument('--save_dir', type=str, help='Directory to save the model')
    
    # train
    parser.add_argument('--model_desc', type=str, help='Model description', default='Baseline')
    parser.add_argument('--batch', type=int, help='Batch size', default=32)
    parser.add_argument('--exclude_unlabeled', action='store_true')
    parser.add_argument('--lr', type=float, help='Learning rate', default=1e-5)
    parser.add_argument('--epoch', type=int, help='Learning rate', default=100)

    # model
    parser.add_argument('--model', type=str, default='SwinFCN', help="model selection for training")
    parser.add_argument('--trained_model', type=str, default=None, help="model parameters for training")
    parser.add_argument('--k_class', type=int, help='View classification', default=4)

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    setup_seed(args.seed)
    print(f"Model details: {args.model_desc}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
            print("Using 1 gpu")
    else:
        print("Using cpu")
    with open('/root/workspace/cardiac/split/split_update_0901.pkl', 'rb') as file:
        prefixs = pkl.load(file)

    with open('/root/workspace/cardiac/split/split_normal.json', 'r') as file:
        normal_prefixs = json.load(file)
    print('Training')
    for fold_idx, (train_prefix, val_prefix) in enumerate(zip(prefixs["train"], prefixs["val"])):
        print("Load Dataset...")
        print(f"processing fold {fold_idx}")
        train_data = UltraDataTamp(train_prefix, unlabeled_dir='/data1/data/heart/retrospective/unlabeled')
        test_data = UltraDataTamp(val_prefix)

        labeled_idxs, unlabeled_idxs = train_data.get_labeled_idx()
        if args.exclude_unlabeled:
            sampler = SubsetRandomSampler(labeled_idxs)
            batch_sampler = BatchSampler(sampler, args.batch, drop_last=True)
        else:
            batch_sampler = TwoStreamBatchSampler(
                unlabeled_idxs, labeled_idxs, args.batch)
        print(f'length of training data: {len(train_data)}')
        print(f'length of test data: {len(test_data)}')
        train_loader = DataLoader(train_data, num_workers=8, pin_memory=True, batch_sampler=batch_sampler)
        test_loader = DataLoader(test_data, batch_size=args.batch // 2, shuffle=False, num_workers=8, pin_memory=True)
        save_dir = os.path.join(args.save_dir, args.model_desc, f"fold{fold_idx}")
        os.makedirs(save_dir, exist_ok=True)

        print("Load Model...")
        if args.model in ['ResUNet']:
            model = ResU_Net(1, 1, args.k_class)
            ema_model = ResU_Net(1, 1, args.k_class)
        elif args.model in ['SwinFCN_small']:
            model = SwinFCNWithClassification(depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24], num_classes_classifier=args.k_class)
            ema_model = SwinFCNWithClassification(depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24], num_classes_classifier=args.k_class)
        elif args.model in ['SwinFCN_base']:
            model = SwinFCNWithClassification(depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], num_classes_classifier=args.k_class)
            ema_model = SwinFCNWithClassification(depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], num_classes_classifier=args.k_class)
        else:
            raise NotImplementedError()
        
        for param in ema_model.parameters():
            param.detach_()

        optimizer = Adam(model.parameters(), lr=args.lr)

        if args.trained_model is not None:
            model_state_dict = torch.load(args.trained_model)['state_dict']
            model.load_state_dict(model_state_dict)
            ema_model.load_state_dict(model_state_dict)

        model.to(device)
        ema_model.to(device)
        max_metric = {
            'dice': 0.5,
            'F1': 0.5,
            'AUC': 0.5
        }
        global_step = 0
        for iter in range(0, args.epoch):
            loss_value, global_step = train_loop(iter, model, ema_model, train_loader, optimizer, device, global_step)
            metric_dict, result_dict = val_loop(model, test_loader, device)
            if metric_dict['dice'] > max_metric['dice']:
                save_checkpoint(model, optimizer, os.path.join(save_dir, 'best.ckpt'))
                with open(os.path.join(save_dir, 'best.pkl'), 'wb') as file:
                    pkl.dump(result_dict, file)
            print(metric_dict)

        break


def train_loop(epoch, model, ema_model, train_loader, opt, device, global_step):
    model.train()
    ema_model.train()
    train_bar = tqdm(train_loader, desc="epoch " + str(epoch), total=len(train_loader),
                            unit="batch", dynamic_ncols=True)
    loss_sum, bnum = 0, 0
    for idx, data in enumerate(train_bar):
        img = data[0].to(device)
        ema_img = img.clone()
        pred_mask, pred_view, pred_ct, pred_disease = model(img)
        ema_pred_mask, ema_pred_view, ema_pred_ct, ema_pred_disease = ema_model(ema_img)
        con_mask = torch.sum((pred_mask - ema_pred_mask)**2) / (pred_mask.shape[-1] * pred_mask.shape[-2])
        con_kl = softmax_kl_loss(ema_pred_view, pred_view) + softmax_kl_loss(pred_ct, ema_pred_ct)
        consist_loss = con_mask + con_kl
        
        if len(data[1]) > 0:   # Supervised
            label, mask, gtct, gt_disease = data[1]['label'].to(device), data[1]['mask'].to(device), data[1]['ct'].to(device), data[1]['disease'].to(device)
            # import ipdb; ipdb.set_trace()
            loss_out = calc_loss(pred_mask, mask) + \
                F.cross_entropy(pred_view, label, ignore_index=-1) + F.cross_entropy(pred_ct, gtct) + \
                consist_loss + F.cross_entropy(pred_disease, gt_disease)
            ema_loss = calc_loss(ema_pred_mask, mask) + \
                F.cross_entropy(ema_pred_view, label, ignore_index=-1) + F.cross_entropy(ema_pred_ct, gtct) + \
                consist_loss + F.cross_entropy(ema_pred_disease, gt_disease)
        else:   # Unlabeled
            loss_out = consist_loss
            ema_loss = consist_loss
        loss_out.backward()
        opt.step()
        opt.zero_grad()
        global_step += 1
        update_ema_variables(model, ema_model, 0.99, global_step)

        loss_value = loss_out.item()
        loss_sum += loss_value
        bnum += 1
        train_bar.set_description('epoch:{} iter:{} loss:{} ema_loss: {}'.format(epoch, idx, round(loss_value, 3), round(ema_loss.item(), 3)))
    return loss_sum / bnum, global_step


def val_loop(model, val_loader, device):
    model.eval()

    prob_list, gt_list, pred_mask_list, gt_mask_list = [], [], [], []
    pred_ct_list, gt_ct_list = [], []
    pred_disease_list, gt_disease_list = [], []
    for data in tqdm(val_loader):
        img = data[0].to(device)
        label, mask, gtct, gtdisease = data[1]['label'], data[1]['mask'], data[1]['ct'], data[1]['disease']
        
        pred_mask, pred_view, pred_ct, pred_disease = model(img)
        pred_mask = pred_mask.detach().cpu().numpy().squeeze(1)
        pred_view = pred_view.detach().cpu().numpy()
        pred_ct = pred_ct.detach().cpu().numpy()
        pred_disease = pred_disease.detach().cpu().numpy()
        prob_list.append(pred_view)
        gt_list.append(label)
        pred_mask_list.append(pred_mask)
        gt_mask_list.append(mask.squeeze(1))
        pred_ct_list.append(pred_ct)
        gt_ct_list.append(gtct.numpy())
        pred_disease_list.append(pred_disease)
        gt_disease_list.append(gtdisease.numpy())

    prob_mat = np.concatenate(prob_list, axis=0)
    gt_mat = np.concatenate(gt_list, axis=0)
    pred_mask_mat = np.concatenate(pred_mask_list, axis=0)
    gt_mask_mat = np.concatenate(gt_mask_list, axis=0)
    pred_ct_mat = np.concatenate(pred_ct_list)
    gt_ct_mat = np.concatenate(gt_ct_list)
    pred_disease_mat = np.concatenate(pred_disease_list)
    gt_disease_mat = np.concatenate(gt_disease_list)

    save_dict = {
        'prob': prob_mat,
        'gt': gt_mat,
        'pred_mask': pred_mask_mat,
        'gt_mask': gt_mask_mat,
        'pred_ct': pred_ct_mat,
        'gt_ct': gt_ct_mat,
        'pred_disease': pred_disease_mat,
        'gt_disease': gt_disease_mat
    }
    metric_dict, dice_scores = calc_metrics(save_dict, num_classes=5, average=True)
    auc = roc_auc_score(save_dict['gt_ct'], save_dict['pred_ct'][:, 1])
    disease_auc = roc_auc_score(save_dict['gt_disease'], save_dict['pred_disease'][:, 1])
    save_dict.update(
        {
            'dice': dice_scores
        }
    )
    metric_dict.update(
        {
            'ct_auc': auc,
            'disease_auc': disease_auc
        }
    )
    return metric_dict, save_dict

def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

if __name__ == '__main__':
    main()