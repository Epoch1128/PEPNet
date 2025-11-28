import json
import numpy as np
import cv2
from torchvision import transforms
import random
import torch
from PIL import Image
from torch.nn import functional as F
from sklearn.metrics import f1_score, roc_auc_score


def load_json(json_pth):
    with open(json_pth, 'r') as file:
        label_dict = json.load(file)
    h, w = label_dict['imageHeight'], label_dict['imageWidth']
    label_mask = np.zeros((h, w), dtype=np.int32)
    facet, ct = None, None
    for inst_dict in label_dict['shapes']:
        if inst_dict['label'].endswith(' depth'):
            continue

        if inst_dict['shape_type'] not in ['polygon']:
            continue

        boundary_points = np.array(inst_dict['points'], dtype=np.int32)
        facet = inst_dict['label'].split('-')[1].split(' ')[0]
        ct = inst_dict['label'].split('-')[0]
        label_mask = cv2.fillPoly(label_mask, [boundary_points], 1)
    return facet, ct, label_mask


class PairedTransform:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        assert img.size == mask.size, "Size of image and mask must be the same"
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask

class RandomHorizontalFlip:
    def __call__(self, img, mask):
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        return img, mask

class RandomRotation:
    def __init__(self, degrees):
        self.degrees = degrees

    def __call__(self, img, mask):
        angle = random.uniform(-self.degrees, self.degrees)
        img = img.rotate(angle)
        mask = mask.rotate(angle)
        return img, mask

class ToTensor:
    def __call__(self, img, mask):
        img = transforms.ToTensor()(img)
        mask = transforms.ToTensor()(mask)
        return img, mask

class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, img, mask):
        img = transforms.Normalize(mean=self.mean, std=self.std)(img)
        # 对于mask不做归一化，保持原样
        return img, mask
    
class Resize:
    def __init__(self, size):
        self.size = size

    def __call__(self, img, mask):
        img = img.resize(self.size, Image.BILINEAR)
        mask = mask.resize(self.size, Image.NEAREST)  # NEAREST to preserve mask values
        return img, mask
    
class NumpyToPIL:
    def __call__(self, img, mask):
        img = Image.fromarray(img)
        mask = Image.fromarray(mask)
        return img, mask

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def save_checkpoint(model, optimizer, save_dir):
    print(f"Saving checkpoint to {save_dir}")
    checkpoint = {
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict()
    }
    torch.save(checkpoint, save_dir)

def dice_loss(prediction, target):
    """Calculating the dice loss
    Args:
        prediction = predicted image
        target = Targeted image
    Output:
        dice_loss"""

    smooth = 1.0

    i_flat = prediction.view(-1)
    t_flat = target.view(-1)

    intersection = (i_flat * t_flat).sum()

    return 1 - ((2. * intersection + smooth) / (i_flat.sum() + t_flat.sum() + smooth))

def calc_loss(prediction, target, bce_weight=0.5):
    """Calculating the loss and metrics
    Args:
        prediction = predicted image
        target = Targeted image
        metrics = Metrics printed
        bce_weight = 0.5 (default)
    Output:
        loss : dice loss of the epoch """
    bce = F.binary_cross_entropy_with_logits(prediction, target)
    prediction = F.sigmoid(prediction)
    dice = dice_loss(prediction, target)

    loss = bce * bce_weight + dice * (1 - bce_weight)

    return loss


import numpy as np
from scipy import spatial


def dice_coeff(im1, im2, empty_score=1.0):
    """Calculates the dice coefficient for the images"""

    # im1 = np.asarray(im1).astype(np.bool)
    # im2 = np.asarray(im2).astype(np.bool)

    if im1.shape != im2.shape:
        raise ValueError("Shape mismatch: im1 and im2 must have the same shape.")

    im1 = im1 > 0.5
    im2 = im2 > 0.5

    im_sum = im1.sum() + im2.sum()
    if im_sum == 0:
        return empty_score

    # Compute Dice coefficient
    intersection = np.logical_and(im1, im2)
    #print(im_sum)

    return 2. * intersection.sum() / im_sum


def calculate_classwise_metrics(y_true, y_pred, num_classes):
    f1_scores = {}
    auc_scores = {}

    for i in range(num_classes):
        y_true_binary = (y_true == i).astype(int)
        y_pred_binary = y_pred[:, i]

        f1 = f1_score(y_true_binary, (y_pred_binary > 0.5).astype(int))
        cat = np.unique(y_true_binary)
        if cat.shape[0] <= 1:
            auc = None
        else:
            auc = roc_auc_score(y_true_binary, y_pred_binary)
        # auc = 0

        f1_scores[i] = f1
        auc_scores[i] = auc

    return f1_scores, auc_scores


def calc_metrics(save_dict, num_classes=5, average=False):
    dice_scores = []
    for pred_mask, gt_mask in zip(save_dict['pred_mask'], save_dict['gt_mask']):
        dice_scores.append(dice_coeff(pred_mask, gt_mask))

    # dice_score = dice_coeff(save_dict['pred_mask'], save_dict['gt_mask'])
    if average:
        dice_score = np.mean(dice_scores)
    else:
        dice_score = dice_scores
    f1s, aucs = calculate_classwise_metrics(save_dict['gt'], save_dict['prob'], num_classes=num_classes)
    return {
        'dice': dice_score,
        'F1': f1s,
        'AUC': aucs
    }, dice_score


def softmax_kl_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_log_softmax = F.log_softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)
    return F.kl_div(input_log_softmax, target_softmax, size_average=False)