import os
import json
import numpy as np
import argparse
from PIL import Image
from os.path import join

L3_CLASSES = [
    "road","parking","drivable fallback","sidewalk","non-drivable fallback",
    "person","animal","rider","motorcycle","bicycle","autorickshaw","car",
    "truck","bus","caravan","vehicle fallback","curb","wall","fence",
    "guard rail","billboard","traffic sign","traffic light","pole",
    "obs-str-bar-fallback","building","bridge","vegetation","sky","fallback background"
]

class SemanticHierarchy:
    def __init__(self):
        self.d = {}

    def add_class(self, class_name, N1=[], N2=[], N3=[]):
        self.d[class_name] = {'N1': N1, 'N2': N2, 'N3': N3}

    def initialize_hierarchy(self):
        # Drivable / Non-drivable
        self.add_class('road', N2=['drivable fallback', 'parking'])
        self.add_class('parking', N2=['road', 'drivable fallback'])
        self.add_class('drivable fallback', N2=['road', 'parking'])
        self.add_class('sidewalk', N2=['non-drivable fallback'])
        self.add_class('non-drivable fallback', N2=['sidewalk'])

        # Living things
        self.add_class('person', N2=['rider'])
        self.add_class('rider', N2=['person'])
        self.add_class('animal', N2=['person', 'rider'])

        # Vehicles
        self.add_class('motorcycle', N1=['bicycle'], N2=['autorickshaw', 'car', 'truck', 'bus', 'vehicle fallback'])
        self.add_class('bicycle', N1=['motorcycle'], N2=['autorickshaw', 'car', 'truck', 'bus', 'vehicle fallback'])
        self.add_class('autorickshaw', N1=['car'], N2=['bicycle', 'motorcycle', 'truck', 'bus', 'vehicle fallback'])
        self.add_class('car', N1=['autorickshaw'], N2=['bicycle', 'motorcycle', 'truck', 'bus', 'vehicle fallback'])
        self.add_class('truck', N1=['bus', 'vehicle fallback'], N2=['motorcycle', 'bicycle', 'autorickshaw', 'car'])
        self.add_class('bus', N1=['truck', 'vehicle fallback'], N2=['motorcycle', 'bicycle', 'autorickshaw', 'car'])
        self.add_class('caravan', N1=['truck', 'bus'], N2=['vehicle fallback'])
        self.add_class('vehicle fallback', N1=['truck', 'bus'], N2=['motorcycle', 'bicycle', 'autorickshaw', 'car'])

        # Roadside objects
        self.add_class('curb', N1=['wall'], N2=['fence', 'guard rail', 'billboard', 'traffic sign', 'traffic light'])
        self.add_class('wall', N1=['curb'], N2=['fence', 'guard rail', 'billboard', 'traffic sign', 'traffic light'])
        self.add_class('fence', N1=['guard rail'], N2=['curb', 'wall', 'billboard', 'traffic sign', 'traffic light'])
        self.add_class('guard rail', N1=['fence'], N2=['curb', 'wall', 'billboard', 'traffic sign', 'traffic light'])
        self.add_class('billboard', N1=['traffic sign', 'traffic light'], N2=['curb', 'wall', 'fence', 'guard rail'])
        self.add_class('traffic sign', N1=['billboard', 'traffic light'], N2=['curb', 'wall', 'fence', 'guard rail'])
        self.add_class('traffic light', N1=['billboard', 'traffic sign'], N2=['curb', 'wall', 'fence', 'guard rail'])
        self.add_class('pole', N1=['obs-str-bar-fallback'], N2=['curb','wall','fence','guard rail','billboard','traffic light','traffic sign'])
        self.add_class('obs-str-bar-fallback', N1=['pole'], N2=['curb','wall','fence','guard rail','billboard','traffic light','traffic sign'])

        # Far / background
        self.add_class('building', N1=['bridge'], N2=['vegetation'])
        self.add_class('bridge', N1=['building'], N2=['vegetation'])
        self.add_class('vegetation', N2=['bridge', 'building'])
        self.add_class('sky')
        self.add_class('fallback background')

    def generate_N3_classes(self, L3_CLASSES):
        for class_name in L3_CLASSES:
            cu_classes = [class_name] + self.d.get(class_name, {}).get('N1', []) + self.d.get(class_name, {}).get('N2', [])
            self.d[class_name]['N3'] = [x for x in L3_CLASSES if x not in cu_classes]

    def get_important_classes(self, IMP_CLASSES, L3_CLASSES):
        return [i for i, cls in enumerate(L3_CLASSES) if cls in IMP_CLASSES]

    def class_to_id_mapping(self, L3_CLASSES):
        return {cls: i for i, cls in enumerate(L3_CLASSES)}

def fast_hist(a, b, n):
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)

def per_class_iu(hist, class_mapping, IMP_CLASSES, ind_of_imp_classes, num_classes=len(L3_CLASSES)):
    ious, safe_ious = [], []
    den = hist.sum(1) + hist.sum(0) - np.diag(hist)

    for i in range(num_classes):
        current_class = L3_CLASSES[i]
        D, N = den[i], hist[i][i]
        if D == 0:
            ious.append(np.nan)
            safe_ious.append(np.nan)
            continue

        T1 = T2 = T3 = 0
        for c in hierarchy.d[current_class].get('N1', []):
            T1 += hist[i][class_mapping[c]]
        for c in hierarchy.d[current_class].get('N2', []):
            T2 += hist[i][class_mapping[c]]
        for c in hierarchy.d[current_class].get('N3', []):
            T3 += hist[i][class_mapping[c]]

        W = [1/3, 2/3, 3/3]
        penalty = (W[0]*T1) + (W[1]*T2) + (W[2]*T3)
        iou = N / D
        safe_iou = max(0, (N - penalty) / D)
        ious.append(iou)
        safe_ious.append(safe_iou)
    return ious, safe_ious

def label_mapping(input, mapping):
    output = np.copy(input)
    for ind in range(len(mapping)):
        output[input == mapping[ind][0]] = mapping[ind][1]
    return np.array(output, dtype=np.int64)

def compute_mIoU(gt_dir, pred_dir, hierarchy, class_mapping, IMP_CLASSES, ind_of_imp_classes, L3_CLASSES, devkit_dir=''):
    with open(join(devkit_dir, 'info.json'), 'r') as fp:
        info = json.load(fp)
    num_classes = int(info['classes'])
    mapping = np.array(info['label2train'], dtype=int)
    hist = np.zeros((num_classes, num_classes))

    gt_imgs = sorted(os.listdir(gt_dir))
    pred_imgs = sorted(os.listdir(pred_dir))

    for gt_name, pred_name in zip(gt_imgs, pred_imgs):
        label = np.array(Image.open(join(gt_dir, gt_name)))
        pred = np.array(Image.open(join(pred_dir, pred_name)))
        label = label_mapping(label, mapping)

        if label.shape != pred.shape:
            pred = np.array(Image.fromarray(pred).resize(label.shape[::-1], resample=Image.NEAREST))
        hist += fast_hist(label.flatten(), pred.flatten(), num_classes)

    mIoUs, SmIoUs = per_class_iu(hist, class_mapping, IMP_CLASSES, ind_of_imp_classes, num_classes)
    print(f"\nResults for: {pred_dir}")
    for i, cls in enumerate(L3_CLASSES):
        print(f"===> {cls:<20}: {round(mIoUs[i]*100 if not np.isnan(mIoUs[i]) else 0,2):>5}% | Safe: {round(SmIoUs[i]*100 if not np.isnan(SmIoUs[i]) else 0,2):>5}%")
    print(f"\n===> mIoU: {round(np.nanmean(mIoUs)*100,2)} | Safe mIoU: {round(np.nanmean(SmIoUs)*100,2)}")
    print(f"===> Main-class mIoU: {round(np.nanmean([mIoUs[i] for i in ind_of_imp_classes])*100,2)} | Safe: {round(np.nanmean([SmIoUs[i] for i in ind_of_imp_classes])*100,2)}")
    print("="*60)

def main(args):
    hierarchy.initialize_hierarchy()
    hierarchy.generate_N3_classes(L3_CLASSES)
    IMP_CLASSES = ['person','rider','motorcycle','bicycle','autorickshaw','car','truck','bus']
    ind_of_imp_classes = hierarchy.get_important_classes(IMP_CLASSES, L3_CLASSES)
    class_mapping = hierarchy.class_to_id_mapping(L3_CLASSES)
    compute_mIoU(args.gt_masks_fused_ED, args.predictions_fused_ED, hierarchy, class_mapping, IMP_CLASSES, ind_of_imp_classes, L3_CLASSES, args.devkit_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_masks_fused_ED', default='gt_masks_fused_ED', type=str)
    parser.add_argument('--predictions_fused_ED', default='predictions_fused_ED', type=str)
    parser.add_argument('--devkit_dir', default='iddaw', type=str)
    args = parser.parse_args()

    hierarchy = SemanticHierarchy()
    main(args)