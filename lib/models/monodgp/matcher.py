# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
import numpy as np

from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou, box_xyxy_to_cxcywh, box_cxcylrtb_to_xyxy, box_iou


class QuerySelection(nn.Module):
    def __init__(self, group_num_all=11, queries_all=50, group_num_select=6, queries_select=50):
        """
        Initializes the QuerySelection module.
        
        Parameters:
            group_num_all: Total number of groups in the input queries (e.g., 11).
            queries_all: Number of queries in each group (e.g., 50).
            group_num_select: Number of groups to select (e.g., 6).
            queries_select: Number of queries to select in each selected group (e.g., 50).
        """
        super(QuerySelection, self).__init__()
        self.group_num_all = group_num_all
        self.queries_all = queries_all
        self.group_num_select = group_num_select
        self.queries_select = queries_select

    def forward(self, outputs, targets, C):
        """
        Performs the query selection based on the cost matrix C.
        
        Parameters:
            C: Cost matrix of shape [batch_size, total_queries, total_targets], 
               where total_queries = group_num_all * queries_all.
        
        Returns:
            selected_queries: Tensor containing indices of the selected queries.
        """
        bs, num_queries = outputs["pred_boxes"].shape[:2]

        # We flatten to compute the cost matrices in a batch
        
        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()  # [batch_size * num_queries, num_classes]
        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets]).long()

        # Compute the classification cost.
        alpha = 0.25
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

        out_3dcenter = outputs["pred_boxes"][:, :, 0: 2].flatten(0, 1)  # [batch_size * num_queries, 4]
        tgt_3dcenter = torch.cat([v["boxes_3d"][:, 0: 2] for v in targets])

        # Compute the 3dcenter cost between boxes
        cost_3dcenter = torch.cdist(out_3dcenter, tgt_3dcenter, p=1)

        out_2dbbox = outputs["pred_boxes"][:, :, 2: 6].flatten(0, 1)  # [batch_size * num_queries, 4]
        tgt_2dbbox = torch.cat([v["boxes_3d"][:, 2: 6] for v in targets])

        # Compute the L1 cost between boxes
        cost_bbox = torch.cdist(out_2dbbox, tgt_2dbbox, p=1)

        # Compute the giou cost betwen boxes
        out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]
        tgt_bbox = torch.cat([v["boxes_3d"] for v in targets])
        cost_giou = -generalized_box_iou(box_cxcylrtb_to_xyxy(out_bbox), box_cxcylrtb_to_xyxy(tgt_bbox))

        # Final cost matrix
        C = self.cost_bbox * cost_bbox + self.cost_3dcenter * cost_3dcenter + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()
        
        total_queries = num_queries
        assert total_queries == self.group_num_all * self.queries_all, "Mismatch in total number of queries"

        # Step 1: Reshape or split the cost matrix into groups
        C_grouped = C.view(bs, self.group_num_all, self.queries_all, -1)  # [batch_size, group_num_all, queries_all, total_targets]

        # Step 2: Select the groups with the lowest costs
        # Compute some form of group-wise cost (e.g., sum or mean over the queries and targets)
        group_costs = C_grouped.mean(dim=(2, 3))  # [batch_size, group_num_all]

        # Step 3: Identify the indices of the top `group_num_select` groups with the lowest costs
        _, top_group_indices = torch.topk(group_costs, self.group_num_select, dim=1, largest=False)

        # Step 4: Gather the corresponding queries from these groups
        selected_queries = []
        for batch_idx in range(bs):
            top_groups = top_group_indices[batch_idx]
            queries_from_selected_groups = [C_grouped[batch_idx, g] for g in top_groups]
            selected_queries_batch = torch.cat(queries_from_selected_groups, dim=0)  # [group_num_select * queries_select, total_targets]
            selected_queries.append(selected_queries_batch)

        selected_queries = torch.stack(selected_queries)  # [batch_size, group_num_select * queries_select, total_targets]

        return selected_queries
    
    
class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network
    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, cost_class: float = 1, cost_3dcenter: float = 1, cost_bbox: float = 1, cost_giou: float = 1):
        """Creates the matcher
        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_3dcenter = cost_3dcenter
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets, group_num=11):
        """ Performs the matching
        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates
            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates
        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        bs, num_queries = outputs["pred_boxes"].shape[:2]

        # We flatten to compute the cost matrices in a batch
        
        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()  # [batch_size * num_queries, num_classes]
        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets]).long()

        # Compute the classification cost.
        alpha = 0.25
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

        out_3dcenter = outputs["pred_boxes"][:, :, 0: 2].flatten(0, 1)  # [batch_size * num_queries, 4]
        tgt_3dcenter = torch.cat([v["boxes_3d"][:, 0: 2] for v in targets])

        # Compute the 3dcenter cost between boxes
        cost_3dcenter = torch.cdist(out_3dcenter, tgt_3dcenter, p=1)

        out_2dbbox = outputs["pred_boxes"][:, :, 2: 6].flatten(0, 1)  # [batch_size * num_queries, 4]
        tgt_2dbbox = torch.cat([v["boxes_3d"][:, 2: 6] for v in targets])

        # Compute the L1 cost between boxes
        cost_bbox = torch.cdist(out_2dbbox, tgt_2dbbox, p=1)

        # Compute the giou cost betwen boxes
        out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]
        tgt_bbox = torch.cat([v["boxes_3d"] for v in targets])
        cost_giou = -generalized_box_iou(box_cxcylrtb_to_xyxy(out_bbox), box_cxcylrtb_to_xyxy(tgt_bbox))

        # Final cost matrix
        C = self.cost_bbox * cost_bbox + self.cost_3dcenter * cost_3dcenter + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()
        C = torch.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
        sizes = [len(v["boxes"]) for v in targets]
        #indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        indices = []
        g_num_queries = num_queries // group_num
        C_list = C.split(g_num_queries, dim=1)
        for g_i in range(group_num):
            C_g = C_list[g_i]
            indices_g = [linear_sum_assignment(c[i]) for i, c in enumerate(C_g.split(sizes, -1))]
            if g_i == 0:
                indices = indices_g
            else:
                indices = [
                    (np.concatenate([indice1[0], indice2[0] + g_num_queries * g_i]), np.concatenate([indice1[1], indice2[1]]))
                    for indice1, indice2 in zip(indices, indices_g)
                ]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


def expand_indices_with_duplicates(outputs, targets, indices, group_num=11,
                                   use_3d_iou=True, iou_threshold=0.5,
                                   max_positives_per_gt=4):
    """Rescue good duplicate queries after the one-to-one Hungarian matching.

    The base Hungarian assignment is left unchanged: it still picks exactly
    one winner query per ground-truth box in each query group.  Afterwards,
    any *unmatched* query from the same group whose box really overlaps that
    ground-truth box (IoU >= iou_threshold) is added as an extra positive for
    the same ground truth, until the per-GT-per-group positive cap
    (max_positives_per_gt, winner included) is reached.  Candidates are taken
    in descending real-IoU order; a query already matched to another GT, or
    already claimed as a duplicate, is never reused.  Everything runs under
    no_grad: the IoU here is a detached teacher signal, not a differentiable
    prediction.

    For 3D stages (aux/final outputs) the overlap is the real 3D IoU from the
    KITTI evaluator code via iou3d.py.  For the 2D inter stages, which only
    predict 2D boxes, the overlap is the plain 2D IoU between predicted and
    GT image boxes.

    Args:
        outputs: prediction dict of one decoder stage for the full batch.
        targets: prepared training targets, one dict per image.
        indices: output of HungarianMatcher.forward, a list of
            (src_query_idx, tgt_idx) tensor pairs per image,
            with src indices in [0, group_num * queries_per_group).
        group_num: number of query groups inside outputs['pred_boxes'].
        use_3d_iou: True for 3D stages, False for the 2D inter stages.
        iou_threshold: minimum real IoU for a duplicate to be rescued.
        max_positives_per_gt: cap on positives per GT per group, winner
            included (4 means winner + up to 3 rescued duplicates).  Setting
            it to 1 disables the rescue entirely.

    Returns:
        A new indices list in the same format, with the rescued duplicate
        pairs appended per image (src/tgt order stays pairwise consistent).
    """
    if max_positives_per_gt is None or int(max_positives_per_gt) <= 1:
        return indices

    bs, num_queries = outputs["pred_boxes"].shape[:2]
    if group_num is None or int(group_num) <= 0:
        group_num = 1
    queries_per_group = max(1, num_queries // int(group_num))

    expanded = []
    with torch.no_grad():
        for batch_idx, target in enumerate(targets):
            src_idx = torch.as_tensor(indices[batch_idx][0], dtype=torch.int64).cpu()
            tgt_idx = torch.as_tensor(indices[batch_idx][1], dtype=torch.int64).cpu()
            num_gt = len(target["labels"]) if "labels" in target else 0
            if num_gt == 0 or src_idx.numel() == 0:
                expanded.append((src_idx, tgt_idx))
                continue

            # Real-overlap matrix, shape [num_gt, num_queries].
            if use_3d_iou:
                from .iou3d import build_gt_boxes3d, build_pred_boxes3d, compute_iou3d_matrix

                device = outputs["pred_boxes"].device
                if "img_size" in target:
                    img_size = target["img_size"]
                else:
                    img_size = torch.tensor([1280.0, 384.0], device=device)
                if "cls_mean_size" in target:
                    cls_mean_size = target["cls_mean_size"]
                else:
                    num_classes = outputs["pred_logits"].shape[-1]
                    cls_mean_size = torch.zeros((num_classes, 3), device=device)

                one_outputs = {
                    "pred_boxes": outputs["pred_boxes"][batch_idx],
                    "pred_depth": outputs["pred_depth"][batch_idx],
                    "pred_3d_dim": outputs["pred_3d_dim"][batch_idx],
                    "pred_angle": outputs["pred_angle"][batch_idx],
                    "pred_logits": outputs["pred_logits"][batch_idx],
                }
                gt_boxes = build_gt_boxes3d(target, img_size, cls_mean_size)
                pred_boxes = build_pred_boxes3d(
                    one_outputs, img_size, target["calibs"][0], cls_mean_size)
                iou_matrix = compute_iou3d_matrix(gt_boxes, pred_boxes)  # [G, Q]
            else:
                pred_xyxy = box_cxcylrtb_to_xyxy(outputs["pred_boxes"][batch_idx].detach().float())
                gt_xyxy = box_cxcylrtb_to_xyxy(target["boxes_3d"].detach().float())
                iou_qg, _ = box_iou(pred_xyxy, gt_xyxy)  # [Q, G]
                iou_matrix = torch.nan_to_num(
                    iou_qg.t(), nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy().astype(np.float32)

            # A query that is a Hungarian winner for some GT (in any group) or
            # already claimed as a duplicate can never become a duplicate of
            # another GT.
            claimed = set(src_idx.tolist())
            extra_src = []
            extra_tgt = []
            for winner_q, gt_idx in zip(src_idx.tolist(), tgt_idx.tolist()):
                group_start = (winner_q // queries_per_group) * queries_per_group
                group_end = min(group_start + queries_per_group, num_queries)

                candidates = []
                for q in range(group_start, group_end):
                    if q in claimed:
                        continue
                    value = float(iou_matrix[gt_idx, q])
                    if value >= iou_threshold:
                        candidates.append((q, value))
                # Best real overlap first; lower query index breaks ties.
                candidates.sort(key=lambda item: (-item[1], item[0]))

                for q, _value in candidates[: int(max_positives_per_gt) - 1]:
                    if q in claimed:
                        continue
                    claimed.add(q)
                    extra_src.append(q)
                    extra_tgt.append(gt_idx)

            if extra_src:
                src_idx = torch.cat([src_idx, torch.as_tensor(extra_src, dtype=torch.int64)])
                tgt_idx = torch.cat([tgt_idx, torch.as_tensor(extra_tgt, dtype=torch.int64)])
            expanded.append((src_idx, tgt_idx))

    return expanded


def build_matcher(cfg):
    return HungarianMatcher(
        cost_class=cfg['set_cost_class'],
        cost_bbox=cfg['set_cost_bbox'],
        cost_3dcenter=cfg['set_cost_3dcenter'],
        cost_giou=cfg['set_cost_giou'])
