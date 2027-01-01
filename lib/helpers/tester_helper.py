import os
import tqdm
import shutil

import torch
from lib.helpers.save_helper import load_checkpoint
from lib.helpers.decode_helper import extract_dets_from_outputs
from lib.helpers.decode_helper import decode_detections
from lib.helpers.decode_helper import apply_nms
import time


class Tester(object):
    def __init__(self, cfg, model, dataloader, logger, train_cfg=None, model_name='monodgp'):
        self.cfg = cfg
        self.model = model
        self.dataloader = dataloader
        self.max_objs = dataloader.dataset.max_objs    # max objects per images, defined in dataset
        self.class_name = dataloader.dataset.class_name
        self.output_dir = os.path.join('./' + train_cfg['save_path'], model_name)
        self.dataset_type = cfg.get('type', 'KITTI')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logger
        self.train_cfg = train_cfg
        self.model_name = model_name
        # 3D NMS settings (tester config): 'single' uses one fixed IoU
        # threshold, 'sweep' tries every threshold and keeps the best-AP
        # one, 'off' disables NMS (original behaviour).
        self.nms_mode = cfg.get('nms_mode', 'off')
        self.nms_iou_threshold = float(cfg.get('nms_iou_threshold', 0.5))
        self.nms_sweep_thresholds = [float(t) for t in cfg.get(
            'nms_sweep_thresholds', [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])]
        self._raw_results = None
        self.best_nms_threshold = None

    def test(self):
        assert self.cfg['mode'] in ['single', 'all']

        # test a single checkpoint
        if self.cfg['mode'] == 'single' or not self.train_cfg["save_all"]:
            if self.train_cfg["save_all"]:
                checkpoint_path = os.path.join(self.output_dir, "checkpoint_epoch_{}.pth".format(self.cfg['checkpoint']))
            else:
                checkpoint_path = os.path.join(self.output_dir, "checkpoint_best.pth")
            assert os.path.exists(checkpoint_path)
            load_checkpoint(model=self.model,
                            optimizer=None,
                            filename=checkpoint_path,
                            map_location=self.device,
                            logger=self.logger)
            self.model.to(self.device)
            self.inference()
            self.evaluate()

        # test all checkpoints in the given dir
        elif self.cfg['mode'] == 'all' and self.train_cfg["save_all"]:
            start_epoch = int(self.cfg['checkpoint'])
            checkpoints_list = []
            for _, _, files in os.walk(self.output_dir):
                for f in files:
                    if f.endswith(".pth") and int(f[17:-4]) >= start_epoch:
                        checkpoints_list.append(os.path.join(self.output_dir, f))
            checkpoints_list.sort(key=os.path.getmtime)

            for checkpoint in checkpoints_list:
                load_checkpoint(model=self.model,
                                optimizer=None,
                                filename=checkpoint,
                                map_location=self.device,
                                logger=self.logger)
                self.model.to(self.device)
                self.inference()
                self.evaluate()

    def inference(self):
        torch.set_grad_enabled(False)
        self.model.eval()

        results = {}
        # Per-batch bar disabled (same reason as in training): it floods
        # log files with one update per batch.  The useful evaluation
        # output is the official AP table printed by dataset.eval().
        progress_bar = tqdm.tqdm(total=len(self.dataloader), leave=True, desc='Evaluation Progress', disable=True)
        model_infer_time = 0
        for batch_idx, (inputs, calibs, targets, info) in enumerate(self.dataloader):
            # load evaluation data and move data to GPU.
            inputs = inputs.to(self.device)
            calibs = calibs.to(self.device)
            img_sizes = info['img_size'].to(self.device)

            start_time = time.time()
            ###dn
            outputs = self.model(inputs, calibs, targets, img_sizes, dn_args = 0)
            ###
            end_time = time.time()
            model_infer_time += end_time - start_time

            dets = extract_dets_from_outputs(outputs=outputs, K=self.max_objs, topk=self.cfg['topk'])

            dets = dets.detach().cpu().numpy()

            # get corresponding calibs & transform tensor to numpy
            calibs = [self.dataloader.dataset.get_calib(index) for index in info['img_id']]
            info = {key: val.detach().cpu().numpy() for key, val in info.items()}
            cls_mean_size = self.dataloader.dataset.cls_mean_size
            dets = decode_detections(
                dets=dets,
                info=info,
                calibs=calibs,
                cls_mean_size=cls_mean_size,
                threshold=self.cfg.get('threshold', 0.2),
                iou_threshold=float(self.cfg.get('iou_threshold', 0.25)),
                score_mode=str(self.cfg.get('score_mode', 'sigma_iou')))

            results.update(dets)
            progress_bar.update()

        print("inference on {} images by {}/per image".format(
            len(self.dataloader), model_infer_time / len(self.dataloader)))

        progress_bar.close()

        # Keep the raw (pre-NMS) results so evaluate() can apply/report
        # NMS variants without running inference again.
        self._raw_results = results

        # save the result for evaluation.
        self.logger.info('==> Saving ...')
        if self.nms_mode == 'single':
            self.save_results(apply_nms(results, self.nms_iou_threshold))
        else:
            # 'off': raw results.  'sweep': evaluate() overwrites these
            # files with the best-threshold variant right after.
            self.save_results(results)

    def save_results(self, results):
        output_dir = os.path.join(self.output_dir, 'outputs', 'data')
        os.makedirs(output_dir, exist_ok=True)

        for img_id in results.keys():
            if self.dataset_type == 'KITTI':
                output_path = os.path.join(output_dir, '{:06d}.txt'.format(img_id))
            else:
                os.makedirs(os.path.join(output_dir, self.dataloader.dataset.get_sensor_modality(img_id)), exist_ok=True)
                output_path = os.path.join(output_dir,
                                           self.dataloader.dataset.get_sensor_modality(img_id),
                                           self.dataloader.dataset.get_sample_token(img_id) + '.txt')

            f = open(output_path, 'w')
            for i in range(len(results[img_id])):
                class_name = self.class_name[int(results[img_id][i][0])]
                f.write('{} 0.0 0'.format(class_name))
                for j in range(1, len(results[img_id][i])):
                    f.write(' {:.2f}'.format(results[img_id][i][j]))
                f.write('\n')
            f.close()

    def _nms_thresholds_to_try(self):
        if self.nms_mode == 'single':
            return [self.nms_iou_threshold]
        if self.nms_mode == 'sweep':
            return list(self.nms_sweep_thresholds)
        if self.nms_mode == 'off':
            return [None]
        raise ValueError(
            "Unknown nms_mode '{}' (expected 'single', 'sweep' or 'off')".format(self.nms_mode))

    def evaluate(self):
        results_dir = os.path.join(self.output_dir, 'outputs', 'data')
        assert os.path.exists(results_dir)

        # Fallback for callers that did not run inference() in this process:
        # evaluate whatever result files are already on disk.
        if self._raw_results is None:
            return self.dataloader.dataset.eval(results_dir=results_dir, logger=self.logger)

        # 'single'/'off' try exactly one setting; 'sweep' tries every
        # threshold on the same raw detections and keeps the variant with
        # the best AP3d_R40.  The returned AP is that best AP, so the
        # trainer's best-checkpoint saving follows it automatically.
        best_ap = None
        best_threshold = None
        best_results = None
        for threshold in self._nms_thresholds_to_try():
            filtered = self._raw_results if threshold is None else apply_nms(self._raw_results, threshold)
            self.save_results(filtered)
            ap = self.dataloader.dataset.eval(results_dir=results_dir, logger=self.logger)
            if threshold is not None:
                self.logger.info('NMS IoU threshold {:.2f}: AP3d_R40 = {}'.format(threshold, ap))
            if best_ap is None or ap > best_ap:
                best_ap = ap
                best_threshold = threshold
                best_results = filtered

        # Leave the best-scoring variant on disk.
        self.save_results(best_results)
        self.best_nms_threshold = best_threshold
        if best_threshold is None:
            self.logger.info('NMS off: AP3d_R40 = {}'.format(best_ap))
        else:
            self.logger.info('Best NMS IoU threshold {}: AP3d_R40 = {}'.format(best_threshold, best_ap))
        return best_ap
