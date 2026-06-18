import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
from SAM2.build_fsmedsam2 import build_fsmedsam2_video_predictor
import matplotlib.patches as patches
from dino_select import DinoSelector
from utils.npz_loader import group_sup_img_parts, normalize_img
from skimage.exposure import match_histograms
import seaborn as sns
from scipy.ndimage import binary_erosion
import time

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

parser = argparse.ArgumentParser(description="MedPro")
parser.add_argument('--config', type=str, default='', help='path to config file')
args = parser.parse_args()
cfg = load_config(args.config)
dataset = cfg['common']['dataset']
saved_npz_path = cfg[dataset]['data_root']
ckpt_path = cfg['common']['ckpt_path']
os.environ["CUDA_VISIBLE_DEVICES"] = cfg['common']['gpu_id']


def get_roi_bbox_from_masks(masks_list, padding=50):
    y_mins, y_maxs, x_mins, x_maxs = [], [], [], []
    for m in masks_list:
        coords = np.where(m[0] > 0)
        if len(coords[0]) > 0:
            y_mins.append(coords[0].min())
            y_maxs.append(coords[0].max())
            x_mins.append(coords[1].min())
            x_maxs.append(coords[1].max())
    if not y_mins:
        return None

    H, W = masks_list[0].shape[-2:]
    y1, y2 = max(0, min(y_mins) - padding), min(H, max(y_maxs) + padding)
    x1, x2 = max(0, min(x_mins) - padding), min(W, max(x_maxs) + padding)
    return (int(y1), int(y2), int(x1), int(x2))

def calculate_dice_compo(prediction, groundtruth):
    tp = np.sum((prediction == 1) & (groundtruth == 1))
    fp = np.sum((prediction == 1) & (groundtruth == 0))
    fn = np.sum((prediction == 0) & (groundtruth == 1))
    return tp, fp, fn


import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

data_dict = {}
for i, group in enumerate(group_sup_img_parts(saved_npz_path)):
    exp_data = np.load(os.path.join(saved_npz_path, group['files'][0]))
    case_id = group['case_id']
    if case_id not in data_dict:
        data_dict[case_id] = []

    sup_img_part = normalize_img(exp_data['sup_img_part'])
    sup_fgm_part = exp_data['sup_fgm_part']
    label_id = exp_data['labels'][0]

    query_imgs = []
    query_labels = []
    query_names = group['files']

    for name in query_names:
        q_data = np.load(os.path.join(saved_npz_path, name))
        query_imgs.append(normalize_img(q_data['query_images']))
        query_labels.append(q_data['query_labels'])

    data_dict[case_id].append({
        'sup_img': sup_img_part,
        'sup_label': sup_fgm_part,
        'label_id': label_id,
        'query_imgs': query_imgs,
        'query_labels': query_labels,
        'query_names': query_names
    })

selector = DinoSelector(device=device)

model_type_dict = {'sam2_hiera_s': 'sam2_hiera_small'}

for k, v in model_type_dict.items():
    total_metric_dict = {}
    predictor = build_fsmedsam2_video_predictor(f"{k}.yaml", os.path.join(ckpt_path, f'{v}.pt'), device=device)

    for case_id in data_dict:
        data_list = data_dict[case_id]
        sup_img_list1, sup_label_list1 = [], []
        query_imgs_list, query_labels_list, query_names_list = [], [], []
        label_id = data_list[0]['label_id']

        for sub in data_list:
            sup_img_list1.append(sub['sup_img'])
            sup_label_list1.append(sub['sup_label'])
            query_imgs_list.extend(sub['query_imgs'])
            query_labels_list.extend(sub['query_labels'])
            query_names_list.extend(sub['query_names'])

        combined = list(zip(query_imgs_list, query_labels_list, query_names_list))
        combined_sorted = sorted(combined, key=lambda x: int(x[2].split('_z')[1].split('.')[0]))
        query_imgs_list, query_labels_list, query_names_list = zip(*combined_sorted)

        orig_H, orig_W = query_imgs_list[0].shape[-2:]
        video_segments = np.zeros((len(query_imgs_list), orig_H, orig_W), dtype=np.uint8)
        all_labels = np.concatenate(query_labels_list, axis=0)

        padding_list = cfg[dataset]['padding']

        for i in range(len(query_imgs_list)):
            current_query_img = query_imgs_list[i]

            ratio = cfg[dataset]['ratio']
            if i < len(query_imgs_list) / ratio:
                sup_img_list = [sup_img_list1[0]]
                sup_label_list = [sup_label_list1[0]]
            elif i < (ratio - 1) * len(query_imgs_list) / ratio:
                sup_img_list = [sup_img_list1[1]]
                sup_label_list = [sup_label_list1[1]]
            else:
                sup_img_list = [sup_img_list1[2]]
                sup_label_list = [sup_label_list1[2]]

            s_img_np = sup_img_list[0]
            s_mask_np = sup_label_list[0]
            s_img_t = torch.from_numpy(s_img_np).to(device)
            q_img_t = torch.from_numpy(current_query_img).to(device)
            s_mask_t = torch.from_numpy(s_mask_np).to(device)

            matched_sup_list = []
            for s_img in sup_img_list:
                s_img_np = s_img.squeeze(0).transpose(1, 2, 0)
                q_img_np = current_query_img.squeeze(0).transpose(1, 2, 0)
                matched_s_np = match_histograms(s_img_np, q_img_np, channel_axis=-1)
                matched_s_tensor = matched_s_np.transpose(2, 0, 1)[np.newaxis, ...]
                matched_sup_list.append(matched_s_tensor)
            all_imgs_full = np.concatenate(sup_img_list + [current_query_img], axis=0)
            state_full = predictor.init_state_by_np_data(images_np=all_imgs_full)
            predictor.reset_state(state_full)
            for j in range(len(sup_img_list)):
                predictor.add_new_mask(state_full, frame_idx=j, obj_id=1, mask=sup_label_list[j][0])
            global_logits = None
            for _, _, out_mask_logits in predictor.propagate_in_video(state_full, start_frame_idx=len(sup_img_list)):
                global_logits = out_mask_logits[0].cpu().numpy().astype(np.float32)
                global_mask_only = (global_logits > 0.0).astype(np.uint8).squeeze(0)
                candidate_masks = [global_mask_only]

            for p_val in padding_list:
                roi = get_roi_bbox_from_masks(sup_label_list1, padding=p_val)
                y1, y2, x1, x2 = roi if roi else (0, orig_H, 0, orig_W)

                if cfg[dataset]["ismatched"]:
                    cropped_sup_imgs = [img[:, :, y1:y2, x1:x2] for img in matched_sup_list]
                else:
                    cropped_sup_imgs = [img[:, :, y1:y2, x1:x2] for img in sup_img_list]
                cropped_query_img = current_query_img[:, :, y1:y2, x1:x2]
                cropped_sup_labels = [lbl[:, y1:y2, x1:x2] for lbl in sup_label_list]

                all_imgs_roi = np.concatenate(cropped_sup_imgs + [cropped_query_img], axis=0)
                state_roi = predictor.init_state_by_np_data(images_np=all_imgs_roi)
                predictor.reset_state(state_roi)
                for j in range(len(cropped_sup_imgs)):
                    predictor.add_new_mask(state_roi, frame_idx=j, obj_id=1, mask=cropped_sup_labels[j][0])

                local_logits_roi = None
                for _, _, out_mask_logits in predictor.propagate_in_video(state_roi,
                                                                          start_frame_idx=len(cropped_sup_imgs)):
                    local_logits_roi = out_mask_logits[0].cpu().numpy().astype(np.float32)

                local_mask_full = np.zeros((orig_H, orig_W), dtype=np.uint8)
                local_mask_full[y1:y2, x1:x2] = (local_logits_roi > 0.0).astype(np.uint8)
                candidate_masks.append(local_mask_full)


            with torch.no_grad():
                selector.set_reference(s_img_t.unsqueeze(0), s_mask_t.unsqueeze(0))
                best_mask = selector.select_best_mask(q_img_t.unsqueeze(0), candidate_masks)
            video_segments[i] = best_mask

        for i in range(len(query_imgs_list)):
            tp, fp, fn = calculate_dice_compo(video_segments[i], all_labels[i].squeeze())
            if label_id not in total_metric_dict:
                total_metric_dict[label_id] = {"tp": 0, "fp": 0, "fn": 0}
            total_metric_dict[label_id]["tp"] += tp
            total_metric_dict[label_id]["fp"] += fp
            total_metric_dict[label_id]["fn"] += fn

    print(f"\nFinal Statistics for {k}:")
    for lid, m in total_metric_dict.items():
        total_dice = 2 * m['tp'] / (2 * m['tp'] + m['fp'] + m['fn'] + 1e-8)
        print(f"Label: {lid}, Total Dice: {total_dice:.4f}")