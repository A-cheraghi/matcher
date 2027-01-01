import numpy as np
import torch
import torch.nn as nn
from lib.datasets.utils import class2angle
from utils import box_ops


def decode_detections(dets, info, calibs, cls_mean_size, threshold, iou_threshold=0.25,
                      score_mode='sigma_iou'):
    '''
    NOTE: THIS IS A NUMPY FUNCTION
    input: dets, numpy array, shape in [batch x max_dets x dim]
    input: img_info, dict, necessary information of input images
    input: calibs, corresponding calibs for the input batch
    output:
    '''
    # Detections carry an extra predicted-IoU column after sigma when the
    # IoU quality head is present (38 columns instead of the legacy 37).
    has_iou = dets.shape[2] >= 38
    # Final-score formula, selectable from the tester config:
    #   sigma_iou       -> sigma x pred_iou                 (default)
    #   iou             -> pred_iou
    #   sigma           -> sigma
    #   class           -> class probability
    #   class_sigma     -> class x sigma                    (original repo)
    #   class_iou       -> class x pred_iou
    #   product         -> class x sigma x pred_iou
    # Modes that need pred_iou fall back to class_sigma on legacy
    # detections without an IoU column.
    mode = str(score_mode or 'sigma_iou').lower()
    if mode == 'base':
        mode = 'class_sigma'
    elif mode == 'class_sigma_iou':
        mode = 'product'
    # score_mode changes ranking only; the two-gate filter below is fixed.
    results = {}
    for i in range(dets.shape[0]):  # batch
        preds = []
        for j in range(dets.shape[1]):  # max_dets
            cls_id = int(dets[i, j, 0])
            score = dets[i, j, 1]
            if score < threshold:
                continue
            pred_iou = float(dets[i, j, -1]) if has_iou else None
            # Fixed two-gate filter, independent of score_mode: the class
            # gate above decides which label a box may carry, and this
            # quality gate removes boxes the IoU head scores as misaligned.
            # score_mode only changes how surviving boxes are ranked.
            if has_iou and pred_iou < iou_threshold:
                continue

            # 2d bboxs decoding
            x = dets[i, j, 2] * info['img_size'][i][0]
            y = dets[i, j, 3] * info['img_size'][i][1]
            w = dets[i, j, 4] * info['img_size'][i][0]
            h = dets[i, j, 5] * info['img_size'][i][1]
            bbox = [x-w/2, y-h/2, x+w/2, y+h/2]

            # 3d bboxs decoding
            # depth decoding
            depth = dets[i, j, 6]

            # dimensions decoding
            dimensions = dets[i, j, 31:34]
            dimensions += cls_mean_size[int(cls_id)]

            # positions decoding
            x3d = dets[i, j, 34] * info['img_size'][i][0]
            y3d = dets[i, j, 35] * info['img_size'][i][1]
            locations = calibs[i].img_to_rect(x3d, y3d, depth).reshape(-1)
            locations[1] += dimensions[0] / 2

            # heading angle decoding
            alpha = get_heading_angle(dets[i, j, 7:31])
            ry = calibs[i].alpha2ry(alpha, x)


            # Final score from the selected mode (see tester.score_mode).
            # The class probability above is always used as the
            # identity/existence gate (and to choose the label); whether it
            # also ranks boxes depends on the selected mode.
            sigma = float(dets[i, j, -2] if has_iou else dets[i, j, -1])
            class_score = float(score)
            if mode == 'sigma_iou' and has_iou:
                score = sigma * pred_iou
            elif mode == 'iou' and has_iou:
                score = pred_iou
            elif mode == 'sigma':
                score = sigma
            elif mode == 'class':
                score = class_score
            elif mode == 'class_iou' and has_iou:
                score = class_score * pred_iou
            elif mode == 'product' and has_iou:
                score = class_score * sigma * pred_iou
            else:  # class_sigma (original repo score) and fallbacks
                score = class_score * sigma
            preds.append([cls_id, alpha] + bbox + dimensions.tolist() + locations.tolist() + [ry, score])
        results[info['img_id'][i]] = preds
    return results


def extract_dets_from_outputs(outputs, K=50, topk=50):
    # get src outputs

    # b, q, c
    out_logits = outputs['pred_logits']
    out_bbox = outputs['pred_boxes']

    prob = out_logits.sigmoid()
    topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), topk, dim=1)

    # final scores
    scores = topk_values
    # final indexes
    topk_boxes = (topk_indexes // out_logits.shape[2]).unsqueeze(-1)
    # final labels
    labels = topk_indexes % out_logits.shape[2]
    
    heading = outputs['pred_angle']
    size_3d = outputs['pred_3d_dim']
    depth = outputs['pred_depth'][:, :, 0: 1]
    sigma = outputs['pred_depth'][:, :, 1: 2]
    sigma = torch.exp(-sigma)


    # decode
    boxes = torch.gather(out_bbox, 1, topk_boxes.repeat(1, 1, 6))  # b, q', 6

    xs3d = boxes[:, :, 0: 1] 
    ys3d = boxes[:, :, 1: 2] 

    heading = torch.gather(heading, 1, topk_boxes.repeat(1, 1, 24))
    depth = torch.gather(depth, 1, topk_boxes)
    sigma = torch.gather(sigma, 1, topk_boxes)
    if 'pred_iou' in outputs:
        pred_iou = outputs['pred_iou'].float().sigmoid()
        pred_iou = torch.gather(pred_iou, 1, topk_boxes)
    else:
        pred_iou = None
    size_3d = torch.gather(size_3d, 1, topk_boxes.repeat(1, 1, 3))

    corner_2d = box_ops.box_cxcylrtb_to_xyxy(boxes)

    xywh_2d = box_ops.box_xyxy_to_cxcywh(corner_2d)
    size_2d = xywh_2d[:, :, 2: 4]
    
    xs2d = xywh_2d[:, :, 0: 1]
    ys2d = xywh_2d[:, :, 1: 2]

    batch = out_logits.shape[0]
    labels = labels.view(batch, -1, 1)
    scores = scores.view(batch, -1, 1)
    xs2d = xs2d.view(batch, -1, 1)
    ys2d = ys2d.view(batch, -1, 1)
    xs3d = xs3d.view(batch, -1, 1)
    ys3d = ys3d.view(batch, -1, 1)

    # Column layout: 0 label, 1 class score, 2-3 center2d, 4-5 size2d,
    # 6 depth, 7-30 heading, 31-33 size3d, 34-35 center3d, 36 sigma,
    # 37 predicted IoU quality (only when the IoU head is present)
    parts = [labels, scores, xs2d, ys2d, size_2d, depth, heading, size_3d, xs3d, ys3d, sigma]
    if pred_iou is not None:
        parts.append(pred_iou)
    detections = torch.cat(parts, dim=2)

    return detections


############### 3D NMS (added for duplicate-box suppression) ############


def _pred_to_box7(pred):
    # Decoded pred layout: [cls, alpha, x1, y1, x2, y2, h, w, l, x, y, z, ry, score]
    # Evaluator box format:  [x, y, z, h, w, l, ry].  Dimensions are clamped
    # to a sane minimum so a degenerate prediction cannot poison the IoU.
    return [pred[9], pred[10], pred[11],
            max(float(pred[6]), 0.05), max(float(pred[7]), 0.05), max(float(pred[8]), 0.05),
            pred[12]]


def nms_3d(preds, iou_threshold):
    """Greedy 3D NMS for one image's decoded predictions.

    Suppression is per class, highest score first.  Overlap uses the repo
    evaluator's rotated 3D IoU (the same overlap the AP metric uses), so a
    lower-scored box is removed only when its real 3D IoU with a kept box
    is strictly greater than iou_threshold.
    """
    if len(preds) == 0:
        return []

    # Import here: resolve the evaluator IoU lazily, only when NMS runs.
    from lib.models.monodgp.iou3d import compute_iou3d_matrix

    keep_idx = []
    for cls in sorted(set(int(p[0]) for p in preds)):
        idxs = [i for i, p in enumerate(preds) if int(p[0]) == cls]
        idxs.sort(key=lambda i: preds[i][-1], reverse=True)
        boxes7 = np.asarray([_pred_to_box7(preds[i]) for i in idxs], dtype=np.float32)

        kept = []
        remaining = list(range(len(idxs)))
        while remaining:
            cur = remaining.pop(0)
            kept.append(cur)
            if not remaining:
                break
            iou = compute_iou3d_matrix(boxes7[cur:cur + 1], boxes7[remaining])[0]
            remaining = [r for r, v in zip(remaining, iou) if v <= iou_threshold]
        keep_idx.extend(idxs[k] for k in kept)

    keep_idx.sort()
    return [preds[i] for i in keep_idx]


def apply_nms(results, iou_threshold):
    """Apply nms_3d to every image in a decode_detections results dict."""
    return {img_id: nms_3d(preds, iou_threshold) for img_id, preds in results.items()}


############### auxiliary function ############


def _nms(heatmap, kernel=3):
    padding = (kernel - 1) // 2
    heatmapmax = nn.functional.max_pool2d(heatmap, (kernel, kernel), stride=1, padding=padding)
    keep = (heatmapmax == heatmap).float()
    return heatmap * keep


def _topk(heatmap, K=50):
    batch, cat, height, width = heatmap.size()

    # batch * cls_ids * 50
    topk_scores, topk_inds = torch.topk(heatmap.view(batch, cat, -1), K)

    topk_inds = topk_inds % (height * width)
    topk_ys = (topk_inds / width).int().float()
    topk_xs = (topk_inds % width).int().float()

    # batch * cls_ids * 50
    topk_score, topk_ind = torch.topk(topk_scores.view(batch, -1), K)
    topk_cls_ids = (topk_ind / K).int()
    topk_inds = _gather_feat(topk_inds.view(batch, -1, 1), topk_ind).view(batch, K)
    topk_ys = _gather_feat(topk_ys.view(batch, -1, 1), topk_ind).view(batch, K)
    topk_xs = _gather_feat(topk_xs.view(batch, -1, 1), topk_ind).view(batch, K)

    return topk_score, topk_inds, topk_cls_ids, topk_xs, topk_ys


def _gather_feat(feat, ind, mask=None):
    '''
    Args:
        feat: tensor shaped in B * (H*W) * C
        ind:  tensor shaped in B * K (default: 50)
        mask: tensor shaped in B * K (default: 50)

    Returns: tensor shaped in B * K or B * sum(mask)
    '''
    dim  = feat.size(2)  # get channel dim
    ind  = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)  # B*len(ind) --> B*len(ind)*1 --> B*len(ind)*C
    feat = feat.gather(1, ind)  # B*(HW)*C ---> B*K*C
    if mask is not None:
        mask = mask.unsqueeze(2).expand_as(feat)  # B*50 ---> B*K*1 --> B*K*C
        feat = feat[mask]
        feat = feat.view(-1, dim)
    return feat


def _transpose_and_gather_feat(feat, ind):
    '''
    Args:
        feat: feature maps shaped in B * C * H * W
        ind: indices tensor shaped in B * K
    Returns:
    '''
    feat = feat.permute(0, 2, 3, 1).contiguous()   # B * C * H * W ---> B * H * W * C
    feat = feat.view(feat.size(0), -1, feat.size(3))   # B * H * W * C ---> B * (H*W) * C
    feat = _gather_feat(feat, ind)     # B * len(ind) * C
    return feat


def get_heading_angle(heading):
    heading_bin, heading_res = heading[0:12], heading[12:24]
    cls = np.argmax(heading_bin)
    res = heading_res[cls]
    return class2angle(cls, res, to_label_format=True)
