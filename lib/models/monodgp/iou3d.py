"""3D IoU helpers for training-time IoU targets.

The overlap computation itself reuses the KITTI evaluation code that already
lives in this repository (`d3_box_overlap`).  This file only adapts MonoDGP
model outputs / prepared training targets into the [x, y, z, h, w, l, ry]
box format expected by that evaluator code.  All functions here are used
under no_grad semantics: IoU values are teacher targets, not differentiable
predictions.
"""

import numpy as np
import torch


def _wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _alpha_from_bin_res(heading_bin, heading_res):
    """Convert heading bin/residual tensors to alpha in [-pi, pi]."""
    angle_per_class = 2 * np.pi / 12.0
    alpha = heading_bin.float() * angle_per_class + heading_res.float()
    return (alpha + np.pi) % (2 * np.pi) - np.pi


def _alpha_from_pred_angle(pred_angle):
    """Convert MonoDGP pred_angle [Q, 24] to alpha [Q]."""
    bin_logits = pred_angle[:, 0:12]
    residuals = pred_angle[:, 12:24]
    bin_idx = torch.argmax(bin_logits, dim=1)
    residual = residuals.gather(1, bin_idx.unsqueeze(1)).squeeze(1)
    return _alpha_from_bin_res(bin_idx.float(), residual)


def _backproject_centers(center_px, depth, calib_p2):
    """Back-project image centers at a given depth with a P2 matrix.

    center_px: [N, 2] pixel coordinates (u, v)
    depth: [N] rectified camera depth (z)
    calib_p2: [3, 4] or [N, 3, 4] projection matrix rows
    Returns camera-coordinate centers [N, 3] before the bottom-center
    y-offset is applied.
    """
    center_px = center_px.float()
    depth = depth.float().clamp(min=0.1)
    if calib_p2.dim() == 2:
        fu = calib_p2[0, 0]
        fv = calib_p2[1, 1]
        cu = calib_p2[0, 2]
        cv = calib_p2[1, 2]
    else:
        fu = calib_p2[:, 0, 0]
        fv = calib_p2[:, 1, 1]
        cu = calib_p2[:, 0, 2]
        cv = calib_p2[:, 1, 2]
    x = ((center_px[:, 0] - cu) * depth) / fu.clamp(min=1e-6)
    y = ((center_px[:, 1] - cv) * depth) / fv.clamp(min=1e-6)
    z = depth
    return torch.stack([x, y, z], dim=1)


def _ry_from_alpha(alpha, center_px, calib_p2):
    if calib_p2.dim() == 2:
        fu = calib_p2[0, 0]
        cu = calib_p2[0, 2]
    else:
        fu = calib_p2[:, 0, 0]
        cu = calib_p2[:, 0, 2]
    ry = alpha + torch.atan2(center_px[:, 0] - cu, fu.clamp(min=1e-6))
    return (ry + np.pi) % (2 * np.pi) - np.pi


def build_gt_boxes3d(target, img_size, cls_mean_size):
    """Build evaluator-format GT boxes [G, 7] = [x, y, z, h, w, l, ry]."""
    # Keep labels on the target device: every tensor below is moved to this
    # device explicitly, so nothing mixes CPU/CUDA.  (Moving labels to CPU
    # first and then taking device from them was a bug: the other tensors
    # stay on CUDA and the multiplication fails.)
    labels = target['labels'].detach().long()
    if labels.numel() == 0:
        return np.zeros((0, 7), dtype=np.float32)

    device = labels.device
    img_size = img_size.detach().to(device=device, dtype=torch.float32).reshape(1, 2)
    cls_mean_size = cls_mean_size.detach().to(device=device, dtype=torch.float32)
    calib = target['calibs'].detach().to(device=device, dtype=torch.float32)

    center_px = target['boxes_3d'].detach().to(device=device, dtype=torch.float32)[:, 0:2] * img_size
    depth = target['depth'].detach().to(device=device, dtype=torch.float32).reshape(-1)
    dims = target['size_3d'].detach().to(device=device, dtype=torch.float32) + cls_mean_size[labels]
    dims = dims.clamp(min=0.05).reshape(-1, 3)

    centers = _backproject_centers(center_px, depth, calib)
    centers[:, 1] = centers[:, 1] + dims[:, 0] * 0.5  # center -> bottom center

    # NOTE: the dataset stores heading_bin/heading_res with shape [G, 1];
    # flatten them, otherwise alpha broadcasts into a [G, G] matrix.
    alpha = _alpha_from_bin_res(
        target['heading_bin'].detach().to(device=device).reshape(-1),
        target['heading_res'].detach().to(device=device, dtype=torch.float32).reshape(-1),
    )
    ry = _ry_from_alpha(alpha, center_px, calib).reshape(-1)

    boxes = torch.cat([centers, dims, ry.unsqueeze(1)], dim=1)
    return boxes.detach().cpu().numpy().astype(np.float32)


def build_pred_boxes3d(outputs_one_image, img_size, calib_p2, cls_mean_size):
    """Build evaluator-format predicted boxes [Q, 7] for one image."""
    device = outputs_one_image['pred_boxes'].device
    img_size = img_size.detach().to(device=device, dtype=torch.float32).reshape(1, 2)
    cls_mean_size = cls_mean_size.detach().to(device=device, dtype=torch.float32)
    calib_p2 = calib_p2.detach().to(device=device, dtype=torch.float32)

    with torch.no_grad():
        pred_boxes = outputs_one_image['pred_boxes'].detach().float()
        pred_depth = outputs_one_image['pred_depth'].detach().float()
        pred_dim = outputs_one_image['pred_3d_dim'].detach().float()
        pred_angle = outputs_one_image['pred_angle'].detach().float()
        pred_logits = outputs_one_image['pred_logits'].detach().float()

    if pred_boxes.numel() == 0:
        return np.zeros((0, 7), dtype=np.float32)

    pred_labels = torch.argmax(pred_logits, dim=1).long()
    dims = (pred_dim + cls_mean_size[pred_labels]).clamp(min=0.05)
    center_px = pred_boxes[:, 0:2] * img_size
    depth = pred_depth[:, 0].clamp(min=0.1)

    centers = _backproject_centers(center_px, depth, calib_p2)
    centers[:, 1] = centers[:, 1] + dims[:, 0] * 0.5  # center -> bottom center

    alpha = _alpha_from_pred_angle(pred_angle)
    ry = _ry_from_alpha(alpha, center_px, calib_p2)

    boxes = torch.cat([centers, dims, ry.unsqueeze(1)], dim=1)
    return boxes.detach().cpu().numpy().astype(np.float32)


def compute_iou3d_matrix(gt_boxes7, pred_boxes7):
    """Return IoU3D matrix [num_gt, num_pred] using the repo evaluator code."""
    gt_boxes7 = np.asarray(gt_boxes7, dtype=np.float32)
    pred_boxes7 = np.asarray(pred_boxes7, dtype=np.float32)
    if gt_boxes7.size == 0 or pred_boxes7.size == 0:
        return np.zeros((len(gt_boxes7), len(pred_boxes7)), dtype=np.float32)

    # Import here so importing this helper does not require numba/CUDA unless
    # an IoU target is actually requested.
    from lib.datasets.kitti.kitti_eval_python.eval import d3_box_overlap

    overlap = d3_box_overlap(
        np.ascontiguousarray(gt_boxes7, dtype=np.float32),
        np.ascontiguousarray(pred_boxes7, dtype=np.float32),
    )
    return np.nan_to_num(overlap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def compute_iou3d_targets(outputs, targets, indices, device=None):
    """Return per-query IoU3D targets [B, Q] for the IoU quality head.

    For a matched query the target is the IoU with its assigned GT (the
    Hungarian winner or a rescued duplicate).  For an unmatched query the
    target is its maximum IoU over all GT boxes in the image (0 for pure
    background), so two geometrically identical boxes receive the same
    quality target regardless of the assignment outcome.  Values are
    detached teacher targets.
    """
    if device is None:
        device = outputs['pred_boxes'].device

    batch_size, num_queries = outputs['pred_boxes'].shape[0], outputs['pred_boxes'].shape[1]
    num_classes = outputs['pred_logits'].shape[-1]
    all_targets = torch.zeros((batch_size, num_queries), dtype=torch.float32, device=device)

    with torch.no_grad():
        for batch_idx, target in enumerate(targets):
            if len(target.get('labels', [])) == 0:
                continue

            if 'img_size' in target:
                img_size = target['img_size']
            else:
                img_size = torch.tensor([1280.0, 384.0], device=device)

            if 'cls_mean_size' in target:
                cls_mean_size = target['cls_mean_size']
            else:
                cls_mean_size = torch.zeros((num_classes, 3), device=device)

            one_outputs = {
                'pred_boxes': outputs['pred_boxes'][batch_idx],
                'pred_depth': outputs['pred_depth'][batch_idx],
                'pred_3d_dim': outputs['pred_3d_dim'][batch_idx],
                'pred_angle': outputs['pred_angle'][batch_idx],
                'pred_logits': outputs['pred_logits'][batch_idx],
            }
            gt_boxes = build_gt_boxes3d(target, img_size, cls_mean_size)
            pred_boxes = build_pred_boxes3d(
                one_outputs,
                img_size,
                target['calibs'][0],
                cls_mean_size,
            )
            iou_matrix = compute_iou3d_matrix(gt_boxes, pred_boxes)  # [G, Q]
            if iou_matrix.size == 0:
                continue

            query_target = iou_matrix.max(axis=0)  # [Q], best overlap anywhere

            # Matched queries use the IoU with their assigned GT instead.
            src_idx, tgt_idx = indices[batch_idx]
            if len(src_idx) > 0:
                src_cpu = src_idx.detach().cpu().numpy().astype(int)
                tgt_cpu = tgt_idx.detach().cpu().numpy().astype(int)
                query_target[src_cpu] = iou_matrix[tgt_cpu, src_cpu]

            all_targets[batch_idx] = torch.as_tensor(
                query_target, dtype=torch.float32, device=device)

    return all_targets.clamp(min=0.0, max=1.0)


def compute_iou3d_for_pairs(outputs, targets, indices, device=None):
    """Compute detached IoU3D targets for matched (query, GT) pairs.

    The pair order matches SetCriterion._get_src_permutation_idx(indices):
    image by image, in the order returned by the matcher.
    """
    if device is None:
        device = outputs['pred_boxes'].device

    num_classes = outputs['pred_logits'].shape[-1]
    pair_values = []

    with torch.no_grad():
        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue

            target = targets[batch_idx]
            if len(target['labels']) == 0:
                continue

            if 'img_size' in target:
                img_size = target['img_size']
            else:
                img_size = torch.tensor([1280.0, 384.0], device=device)

            if 'cls_mean_size' in target:
                cls_mean_size = target['cls_mean_size']
            else:
                cls_mean_size = torch.zeros((num_classes, 3), device=device)

            one_outputs = {
                'pred_boxes': outputs['pred_boxes'][batch_idx],
                'pred_depth': outputs['pred_depth'][batch_idx],
                'pred_3d_dim': outputs['pred_3d_dim'][batch_idx],
                'pred_angle': outputs['pred_angle'][batch_idx],
                'pred_logits': outputs['pred_logits'][batch_idx],
            }
            gt_boxes = build_gt_boxes3d(target, img_size, cls_mean_size)
            pred_boxes = build_pred_boxes3d(
                one_outputs,
                img_size,
                target['calibs'][0],
                cls_mean_size,
            )
            iou_matrix = compute_iou3d_matrix(gt_boxes, pred_boxes)  # [G, Q]
            src_cpu = src_idx.detach().cpu().numpy().astype(int)
            tgt_cpu = tgt_idx.detach().cpu().numpy().astype(int)
            values = iou_matrix[tgt_cpu, src_cpu]
            pair_values.append(torch.as_tensor(values, dtype=torch.float32, device=device))

    if pair_values:
        return torch.cat(pair_values, dim=0)
    return torch.zeros((0,), dtype=torch.float32, device=device)
