import os
import cv2
from torch.utils.data import Dataset
from glob import glob
from utils import *
from tqdm import tqdm
import itertools
import os.path
from torchvision import transforms
import numpy as np
from torch.utils.data.sampler import Sampler

label_map = {
    'PLAX': 0,
    'PSAX': 1,
    'A4C': 2,
    'SC': 3,
    'other': 4
}
class UltraData(Dataset):
    def __init__(self, root_dir):
        sample_list, img_list, label_list, mask_list = [], [], [], []
        for json_file in tqdm(glob(os.path.join(root_dir, '*/*.json'))):
            patient_id = json_file.split('/')[-2]
            sample_name = json_file.split('/')[-1].split('.')[0]
            facet, ct, label_mask = load_json(json_file)
            # image = cv2.imread(os.path.join(root_dir, f'{patient_id}/{sample_name}.jpg'), cv2.IMREAD_GRAYSCALE)
            img_path = os.path.join(root_dir, f'{patient_id}/{sample_name}.jpg')
            if not os.path.exists(img_path):
                continue
            sample_list.append(f'{patient_id}_{sample_name}')
            img_list.append(img_path)
            label_list.append(label_map[facet])
            mask_list.append(label_mask)

        self.sample_list = sample_list
        self.img_list = img_list
        self.label_list = label_list
        self.mask_list = mask_list

        self.trans_i = PairedTransform([
            NumpyToPIL(),
            Resize((512, 384)),
            RandomHorizontalFlip(),
            RandomRotation(10),
            ToTensor(),
            Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, index):
        img_pth = self.img_list[index]
        img = cv2.imread(img_pth, cv2.IMREAD_GRAYSCALE)
        mask = self.mask_list[index].astype(np.float32)
        name = self.sample_list[index]
        label = self.label_list[index]
        img, mask = self.trans_i(img, mask)
        return {
            'image': img,
            'mask': mask,
            'name': name,
            'label': label
        }


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)

class TwoStreamBatchSampler(Sampler):
    def __init__(self, labeled_indices, unlabeled_indices, batch_size):
        self.labeled_indices = labeled_indices
        self.unlabeled_indices = unlabeled_indices
        self.batch_size = batch_size

    def __iter__(self):
        labeled_batches = list(grouper(iterate_once(self.labeled_indices), self.batch_size))
        unlabeled_batches = list(grouper(iterate_once(self.unlabeled_indices), self.batch_size))

        batches = labeled_batches + unlabeled_batches
        random.shuffle(batches)
        
        for batch in batches:
            yield batch

    def __len__(self):
        return (len(self.labeled_indices) // self.batch_size) + (len(self.unlabeled_indices) // self.batch_size)


class UltraDataTamp(Dataset):
    def __init__(self, prefixs, unlabeled_dir=None, normal_prefixs=None):
        self.unlabeled = unlabeled_dir is None
        sample_list, img_list, label_list, mask_list = [], [], [], []
        tamp_list = []
        disease_list = []
        print("Processing disease sample...")
        for prefix in tqdm(prefixs):
            # sub_prefix = prefix.split('../data/')[-1]
            for json_file in glob(os.path.join(prefix, '*.json')):
                patient_id = json_file.split('/')[-2]
                sample_name = json_file.split('/')[-1].split('.')[0]
                tamp = json_file.split('/')[-3]
                facet, ct, label_mask = load_json(json_file)
                if facet is None:
                    continue
                # image = cv2.imread(os.path.join(root_dir, f'{patient_id}/{sample_name}.jpg'), cv2.IMREAD_GRAYSCALE)
                img_path = os.path.join(prefix, f'{sample_name}.jpg')
                if not os.path.exists(img_path):
                    continue
                sample_list.append(f'{patient_id}_{sample_name}')
                img_list.append(img_path)
                label_list.append(label_map[facet])
                mask_list.append(label_mask)
                tamp_list.append(int(ct == 'CT'))
                disease_list.append(True)

        if unlabeled_dir is not None:
            # for img_path in random.sample(glob(os.path.join(unlabeled_dir, '*/*.jpg')), 1000):
            for img_path in glob(os.path.join(unlabeled_dir, '*/*.jpg')):  
                patient_id = img_path.split('/')[-2]
                sample_name = img_path.split('/')[-1].split('.')[0]
                sample_list.append(f'{patient_id}_{sample_name}')
                img_list.append(img_path)
                label_list.append(None)
                mask_list.append(None)
                tamp_list.append(None)
                disease_list.append(True)

        print("Processing normal sample...")
        if normal_prefixs is not None:
            for normal_prefix in tqdm(normal_prefixs):
                # sub_prefix = prefix.split('../data/')[-1]
                for img_path in glob(os.path.join(normal_prefix, '*.jpg')):
                    patient_id = img_path.split('/')[-2]
                    sample_name = img_path.split('/')[-1].split('.')[0]
                    facet, ct, label_mask = load_json(json_file)
                    sample_list.append(f'{patient_id}_{sample_name}')
                    img_list.append(img_path)
                    label_list.append(-1)   # Use mask
                    mask_list.append(None)
                    tamp_list.append(False)
                    disease_list.append(False)

        self.sample_list = sample_list
        self.img_list = img_list
        self.label_list = label_list
        self.mask_list = mask_list
        self.tamp_list = tamp_list
        self.disease_list = disease_list

        self.trans_i = PairedTransform([
            NumpyToPIL(),
            Resize((256, 256)),
            RandomHorizontalFlip(),
            RandomRotation(10),
            ToTensor(),
            Normalize(mean=[0.5], std=[0.5])
        ])

    def get_labeled_idx(self):
        unlabeled_idxs = [i for i, x in enumerate(self.tamp_list) if x is None]
        labeled_idxs = [i for i, x in enumerate(self.tamp_list) if x is not None]
        return labeled_idxs, unlabeled_idxs

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, index):
        img_pth = self.img_list[index]
        img = cv2.imread(img_pth, cv2.IMREAD_GRAYSCALE)
        name = self.sample_list[index]

        ct = self.tamp_list[index]
        disease = self.disease_list[index]
        if ct is None:
            img, _ = self.trans_i(img, img)
            return img, {}, name  # Unlabeled data
        
        mask = self.mask_list[index]
        if mask is None:
            mask = np.zeros([img.shape[0], img.shape[1]], dtype=np.float32)   # Normal data
        else:
            mask = mask.astype(np.float32)
        label = self.label_list[index]
        img, mask = self.trans_i(img, mask)
        ct = int(ct)
        labels = {
            'mask': mask,
            'name': name,
            'label': label,
            'ct': ct,
            'disease': int(disease)
        }
        return img, labels, name
    

class UltraDataCLS(Dataset):
    def __init__(self, prefixs, unlabeled_dir=None, normal_prefixs=None, mode='train'):
        self.unlabeled = unlabeled_dir is None
        sample_list, img_list, label_list, mask_list = [], [], [], []
        self.mode = mode
        disease_list = []
        print("Processing disease sample...")
        for prefix in tqdm(prefixs):
            # sub_prefix = prefix.split('../data/')[-1]
            for json_file in glob(os.path.join(prefix, '*.json')):
                patient_id = json_file.split('/')[-2]
                sample_name = json_file.split('/')[-1].split('.')[0]
                img_path = os.path.join(prefix, f'{sample_name}.jpg')
                if not os.path.exists(img_path):
                    continue
                sample_list.append(f'{patient_id}_{sample_name}')
                img_list.append(img_path)
                disease_list.append(True)

        if unlabeled_dir is not None:
            # for img_path in random.sample(glob(os.path.join(unlabeled_dir, '*/*.jpg')), 1000):
            for img_path in glob(os.path.join(unlabeled_dir, '*/*.jpg')):  
                patient_id = img_path.split('/')[-2]
                sample_name = img_path.split('/')[-1].split('.')[0]
                sample_list.append(f'{patient_id}_{sample_name}')
                img_list.append(img_path)
                disease_list.append(True)

        print("Processing normal sample...")
        if normal_prefixs is not None:
            for normal_prefix in tqdm(normal_prefixs):
                # sub_prefix = prefix.split('../data/')[-1]
                for img_path in glob(os.path.join(normal_prefix, '*.jpg')):
                    patient_id = img_path.split('/')[-2]
                    sample_name = img_path.split('/')[-1].split('.')[0]
                    sample_list.append(f'{patient_id}_{sample_name}')
                    img_list.append(img_path)
                    disease_list.append(False)

        self.sample_list = sample_list
        self.img_list = img_list
        self.disease_list = disease_list

        self.trans_train = transforms.Compose([
            transforms.ToPILImage(),  # 自动处理 numpy 数组转换为 PIL 图像
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        self.trans_val = transforms.Compose([
            transforms.ToPILImage(),  # 自动处理 numpy 数组转换为 PIL 图像
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, index):
        img_pth = self.img_list[index]
        img = cv2.imread(img_pth, cv2.IMREAD_GRAYSCALE)

        labels = {
            'disease': int(self.disease_list[index])
        }

        if self.mode in ['train']:
            img = self.trans_train(img)

        else:
            img = self.trans_val(img)
        return img, labels


import os
import cv2
from torch.utils.data import Dataset
from glob import glob
from utils import *
from tqdm import tqdm
import itertools
import os.path
from torchvision import transforms
import numpy as np
from torch.utils.data.sampler import Sampler

label_map = {
    'PLAX': 0,
    'PSAX': 1,
    'A4C': 2,
    'SC': 3,
    'other': 4
}
class UltraData(Dataset):
    def __init__(self, root_dir):
        sample_list, img_list, label_list, mask_list = [], [], [], []
        for json_file in tqdm(glob(os.path.join(root_dir, '*/*.json'))):
            patient_id = json_file.split('/')[-2]
            sample_name = json_file.split('/')[-1].split('.')[0]
            facet, ct, label_mask = load_json(json_file)
            # image = cv2.imread(os.path.join(root_dir, f'{patient_id}/{sample_name}.jpg'), cv2.IMREAD_GRAYSCALE)
            img_path = os.path.join(root_dir, f'{patient_id}/{sample_name}.jpg')
            if not os.path.exists(img_path):
                continue
            sample_list.append(f'{patient_id}_{sample_name}')
            img_list.append(img_path)
            label_list.append(label_map[facet])
            mask_list.append(label_mask)

        self.sample_list = sample_list
        self.img_list = img_list
        self.label_list = label_list
        self.mask_list = mask_list

        self.trans_i = PairedTransform([
            NumpyToPIL(),
            Resize((512, 384)),
            RandomHorizontalFlip(),
            RandomRotation(10),
            ToTensor(),
            Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, index):
        img_pth = self.img_list[index]
        img = cv2.imread(img_pth, cv2.IMREAD_GRAYSCALE)
        mask = self.mask_list[index].astype(np.float32)
        name = self.sample_list[index]
        label = self.label_list[index]
        img, mask = self.trans_i(img, mask)
        return {
            'image': img,
            'mask': mask,
            'name': name,
            'label': label
        }


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)

class TwoStreamBatchSampler(Sampler):
    def __init__(self, labeled_indices, unlabeled_indices, batch_size):
        self.labeled_indices = labeled_indices
        self.unlabeled_indices = unlabeled_indices
        self.batch_size = batch_size

    def __iter__(self):
        labeled_batches = list(grouper(iterate_once(self.labeled_indices), self.batch_size))
        unlabeled_batches = list(grouper(iterate_once(self.unlabeled_indices), self.batch_size))

        batches = labeled_batches + unlabeled_batches
        random.shuffle(batches)
        
        for batch in batches:
            yield batch

    def __len__(self):
        return (len(self.labeled_indices) // self.batch_size) + (len(self.unlabeled_indices) // self.batch_size)


class UltraDataTamp(Dataset):
    def __init__(self, prefixs, unlabeled_dir=None, normal_prefixs=None):
        self.unlabeled = unlabeled_dir is None
        sample_list, img_list, label_list, mask_list = [], [], [], []
        tamp_list = []
        disease_list = []
        print("Processing disease sample...")
        for prefix in tqdm(prefixs):
            # sub_prefix = prefix.split('../data/')[-1]
            for json_file in glob(os.path.join(prefix, '*.json')):
                patient_id = json_file.split('/')[-2]
                sample_name = json_file.split('/')[-1].split('.')[0]
                tamp = json_file.split('/')[-3]
                facet, ct, label_mask = load_json(json_file)
                if facet is None:
                    continue
                # image = cv2.imread(os.path.join(root_dir, f'{patient_id}/{sample_name}.jpg'), cv2.IMREAD_GRAYSCALE)
                img_path = os.path.join(prefix, f'{sample_name}.jpg')
                if not os.path.exists(img_path):
                    continue
                sample_list.append(f'{patient_id}_{sample_name}')
                img_list.append(img_path)
                label_list.append(label_map[facet])
                mask_list.append(label_mask)
                tamp_list.append(int(ct == 'CT'))
                disease_list.append(True)

        if unlabeled_dir is not None:
            # for img_path in random.sample(glob(os.path.join(unlabeled_dir, '*/*.jpg')), 1000):
            for img_path in glob(os.path.join(unlabeled_dir, '*/*.jpg')):  
                patient_id = img_path.split('/')[-2]
                sample_name = img_path.split('/')[-1].split('.')[0]
                sample_list.append(f'{patient_id}_{sample_name}')
                img_list.append(img_path)
                label_list.append(None)
                mask_list.append(None)
                tamp_list.append(None)
                disease_list.append(True)

        print("Processing normal sample...")
        if normal_prefixs is not None:
            for normal_prefix in tqdm(normal_prefixs):
                # sub_prefix = prefix.split('../data/')[-1]
                for img_path in glob(os.path.join(normal_prefix, '*.jpg')):
                    patient_id = img_path.split('/')[-2]
                    sample_name = img_path.split('/')[-1].split('.')[0]
                    facet, ct, label_mask = load_json(json_file)
                    sample_list.append(f'{patient_id}_{sample_name}')
                    img_list.append(img_path)
                    label_list.append(-1)   # Use mask
                    mask_list.append(None)
                    tamp_list.append(False)
                    disease_list.append(False)

        self.sample_list = sample_list
        self.img_list = img_list
        self.label_list = label_list
        self.mask_list = mask_list
        self.tamp_list = tamp_list
        self.disease_list = disease_list

        self.trans_i = PairedTransform([
            NumpyToPIL(),
            Resize((256, 256)),
            RandomHorizontalFlip(),
            RandomRotation(10),
            ToTensor(),
            Normalize(mean=[0.5], std=[0.5])
        ])

    def get_labeled_idx(self):
        unlabeled_idxs = [i for i, x in enumerate(self.tamp_list) if x is None]
        labeled_idxs = [i for i, x in enumerate(self.tamp_list) if x is not None]
        return labeled_idxs, unlabeled_idxs

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, index):
        img_pth = self.img_list[index]
        img = cv2.imread(img_pth, cv2.IMREAD_GRAYSCALE)
        name = self.sample_list[index]

        ct = self.tamp_list[index]
        disease = self.disease_list[index]
        if ct is None:
            img, _ = self.trans_i(img, img)
            return img, {}, name  # Unlabeled data
        
        mask = self.mask_list[index]
        if mask is None:
            mask = np.zeros([img.shape[0], img.shape[1]], dtype=np.float32)   # Normal data
        else:
            mask = mask.astype(np.float32)
        label = self.label_list[index]
        img, mask = self.trans_i(img, mask)
        ct = int(ct)
        labels = {
            'mask': mask,
            'name': name,
            'label': label,
            'ct': ct,
            'disease': int(disease)
        }
        return img, labels, name
    

class UltraDataCLSTest(Dataset):
    def __init__(self, disease_prefixs: list, normal_prefixs=None):
        self.sample_list = disease_prefixs.copy()
        self.sample_list.extend(normal_prefixs)

        self.label_list = [1] * len(disease_prefixs)
        self.label_list.extend([0] * len(normal_prefixs))
        self.trans_val = transforms.Compose([
            transforms.ToPILImage(),  # 自动处理 numpy 数组转换为 PIL 图像
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, index):
        img_pth = self.sample_list[index]
        img = cv2.imread(img_pth, cv2.IMREAD_GRAYSCALE)

        labels = {
            'disease': int(self.label_list[index])
        }
        img = self.trans_val(img)
        return img, labels