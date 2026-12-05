# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.nn.functional as F

import argparse
import yaml
import os
import json
import numpy as np
import lpips
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

import sys
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAE_SRC = os.path.join(PROJECT_ROOT, "RAE", "src")
if RAE_SRC not in sys.path:
    sys.path.append(RAE_SRC)
from RAE.src.utils.model_utils import instantiate_from_config
from RAE.src.utils.train_utils import parse_configs
from RAE.src.stage1.rae import RAE
from RAE.src.stage2.transport.transport import Transport, ModelType, PathType, WeightType, Sampler
import math
from datetime import datetime

### evo evaluation library ###
from evo.core.trajectory import PoseTrajectory3D
from evo.core import sync, metrics
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.core.metrics import PoseRelation

from diffusion import create_diffusion
from datasets import TrajectoryEvalDataset
from infer import load_model_checkpoint, make_latent_noise
from misc import (
    calculate_delta_yaw, get_action_torch, log_viz_single, normalize_data,
    save_planning_pred, transform, unnormalize_data, wrap_yaw,
)
from evaluate import save_metric_to_disk
import distributed as dist
from models import CDiT_models


with open("config/data_config.yaml", "r") as f:
    data_config = yaml.safe_load(f)

with open("config/data_hyperparams_plan.yaml", "r") as f:
    data_hyperparams = yaml.safe_load(f)

ACTION_STATS_TORCH = {}
for key in data_config['action_stats']:
    ACTION_STATS_TORCH[key] = torch.tensor(data_config['action_stats'][key])


def build_body_frame_actions_from_start_deltas(deltas_xy_norm, delta_yaw, action_stats):
    """Rotate each start-frame displacement into the heading before that step."""
    stats = {key: action_stats[key].to(deltas_xy_norm) for key in ('min', 'max')}
    deltas_xy = unnormalize_data(deltas_xy_norm, stats)
    if delta_yaw.ndim == deltas_xy.ndim:
        delta_yaw = delta_yaw.squeeze(-1)
    delta_yaw = wrap_yaw(delta_yaw)
    previous_yaw = F.pad(delta_yaw.cumsum(dim=-1), (1, 0))[..., :-1]
    cos_yaw, sin_yaw = previous_yaw.cos(), previous_yaw.sin()
    dx, dy = deltas_xy.unbind(dim=-1)
    body_xy = torch.stack((cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy), dim=-1)
    body_xy_norm = normalize_data(body_xy, stats)
    return torch.cat((body_xy_norm, delta_yaw.unsqueeze(-1)), dim=-1)


def compose_se2_chunks(body_actions, rollout_stride):
    """Compose consecutive body-frame actions with XY in shared linear units."""
    num_steps = body_actions.shape[-2]
    if rollout_stride <= 0 or num_steps == 0 or num_steps % rollout_stride:
        raise ValueError("rollout_stride must be positive and divide the non-empty action sequence")

    chunks = body_actions.unflatten(-2, (-1, rollout_stride))
    dx, dy, delta_yaw = chunks.unbind(dim=-1)
    yaw = delta_yaw.cumsum(dim=-1)
    previous_yaw = F.pad(yaw, (1, 0))[..., :-1]
    cos_yaw, sin_yaw = previous_yaw.cos(), previous_yaw.sin()
    x = (cos_yaw * dx - sin_yaw * dy).sum(dim=-1)
    y = (sin_yaw * dx + cos_yaw * dy).sum(dim=-1)
    return torch.stack((x, y, wrap_yaw(yaw[..., -1])), dim=-1)


def plot_images_with_losses(preds, losses, save_path="predictions_with_losses.png"):
    preds = (preds + 1) / 2
    ncol = int(preds.size(0) ** 0.5)
    nrow = preds.size(0) // ncol
    if ncol * nrow < preds.size(0):
        nrow += 1
    grid = vutils.make_grid(preds, nrow=ncol, padding=2)
    np_grid = (grid.clamp(0, 1).mul(255).permute(1, 2, 0).byte().cpu().numpy())
    H, W = np_grid.shape[:2]
    img = Image.fromarray(np_grid, mode="RGB")
    draw = ImageDraw.Draw(img)
    img_height = H // nrow
    img_width = W // ncol
    for idx, loss in enumerate(losses):
        row = idx // ncol
        col = idx % ncol
        x = col * img_width + img_width // 2
        y = row * img_height + 15
        text = "GT Goal" if idx == 0 else f"ID: {idx - 1}  Loss: {loss:.2f}"
        draw.text((x, y), text, fill=(255, 255, 255))
    img.save(save_path)

def plot_batch_final(init_imgs, pred_imgs, goal_imgs, idxs, losses, save_path="final_plan.png"):
    imgs_for_plotting = torch.cat([init_imgs, pred_imgs, goal_imgs])
    imgs_for_plotting = (imgs_for_plotting + 1) / 2
    ncol = init_imgs.shape[0]
    grid = vutils.make_grid(imgs_for_plotting, nrow=ncol, padding=2)
    np_grid = (grid.clamp(0, 1).mul(255).permute(1, 2, 0).byte().cpu().numpy())
    H, W = np_grid.shape[:2]
    img = Image.fromarray(np_grid, mode="RGB")
    draw = ImageDraw.Draw(img)
    img_height = H // 3
    img_width = W // ncol
    for i in range(ncol):
        x = i * img_width + img_width // 2
        y_pred = img_height
        draw.text((x, y_pred + 15), f"ID: {int(idxs[i].item())} Loss: {losses[i]:.2f}", fill=(255, 255, 255))
    img.save(save_path)

def get_dataset_eval(config, dataset_name, predefined_index=True, subset_items=None, subset_seed=0):
    data_config = config["eval_datasets"][dataset_name]
    
    if subset_items is not None and subset_items > 0:
        predefined_index = None
    elif predefined_index:
        nav_idx = f"data_splits/{dataset_name}/test/navigation_eval.pkl"
        predefined_index = nav_idx if os.path.isfile(nav_idx) else None
    else:
        predefined_index = None

    split_root = data_config["test"]
    traj_file = "rollout_traj_names.txt"
    if not os.path.exists(os.path.join(split_root, traj_file)):
        traj_file = "traj_names.txt"

    dataset = TrajectoryEvalDataset(
                data_folder=data_config["data_folder"],
                data_split_folder=split_root,
                dataset_name=dataset_name,
                image_size=config["image_size"],
                min_dist_cat=config["trajectory_eval_distance"]["min_dist_cat"],
                max_dist_cat=config["trajectory_eval_distance"]["max_dist_cat"],
                len_traj_pred=config["trajectory_eval_len_traj_pred"],
                traj_stride=config["traj_stride"], 
                context_size=config["trajectory_eval_context_size"],
                normalize=config["normalize"],
                transform=transform,
                predefined_index=predefined_index,
                traj_names=traj_file
            )
    
    if subset_items is not None and subset_items > 0:
        import random
        print(f"Sampling {subset_items} items from {len(dataset)} items with seed {subset_seed}...")
        rng = random.Random(subset_seed)
        rng.shuffle(dataset.index_to_data)
        dataset.index_to_data = dataset.index_to_data[:min(subset_items, len(dataset.index_to_data))]
        print(f"Dataset size after subset: {len(dataset)}")
        
    return dataset

class WM_Planning_Evaluator:
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.exp = args.exp
        self.prior_mix = float(getattr(self.args, "prior_mix", 0.0) or 0.0)
        self.backtrack_allow = float(getattr(self.args, "backtrack_allow", 0.0) or 0.0)
        self.prior_beta = float(getattr(self.args, "prior_beta", 0.8) or 0.8)

        _, _, gpu, _ = dist.init_distributed()
        self.local_rank = int(gpu)
        self.device = torch.device(f"cuda:{self.local_rank}")

        num_tasks = dist.get_world_size()
        global_rank = dist.get_rank()

        self.exp_eval = self.exp

        with open("config/eval_config.yaml", "r") as f:
            default_config = yaml.safe_load(f)
        self.config = default_config

        with open(self.exp_eval, "r") as f:
            user_config = yaml.safe_load(f)
        self.config.update(user_config)

        self.score_type = str(args.score_type or self.config.get("planning_score_type") or "dino").strip().lower()
        if self.score_type not in {"dino", "lpips"}:
            raise ValueError(f"Unsupported score_type: {self.score_type}")
        self.base_score_type = self.score_type

        self.planning_score_type = self.score_type
        self.planning_base_score_type = self.base_score_type

        cfg_traj_sampler = str(self.config.get("planning_traj_sampler", "") or "").strip().lower()
        if not cfg_traj_sampler:
            cfg_traj_sampler = "curve"
        arg_traj_sampler = str(getattr(self.args, "traj_sampler", "") or "").strip().lower()
        if not arg_traj_sampler:
            self.args.traj_sampler = cfg_traj_sampler
        else:
            self.args.traj_sampler = arg_traj_sampler

        self.get_eval_name()

        latent_size = self.config['image_size'] // 14
        self.latent_size = latent_size
        self.num_cond = self.config['eval_context_size']
        
        exp_name = os.path.basename(self.args.exp).split('.')[0]
        run_tag = str(getattr(self.args, 'run_tag', '') or '').strip()
        if not run_tag:
            shared_tag = [datetime.now().strftime('%Y%m%d_%H%M%S') if global_rank == 0 else None]
            if num_tasks > 1:
                torch.distributed.broadcast_object_list(shared_tag, src=0)
            run_tag = shared_tag[0]
        traj_sampler = str(getattr(self.args, "traj_sampler", "curve") or "curve").strip().lower()
        if traj_sampler not in {"curve", "line"}:
            traj_sampler = "curve"
        self.run_name = f"{traj_sampler}_{self.eval_name}_{run_tag}"
        self.args.save_output_dir = os.path.join(args.output_dir, exp_name, self.run_name)
        os.makedirs(self.args.save_output_dir, exist_ok=True)

        if dist.is_main_process():
            with open(os.path.join(self.args.save_output_dir, "traj_sampler.txt"), "w") as f:
                f.write(str(getattr(self.args, "traj_sampler", "")))
            with open(os.path.join(self.args.save_output_dir, "run_meta.json"), "w") as f:
                json.dump(
                    {
                        "traj_sampler": str(getattr(self.args, "traj_sampler", "")),
                        "score_type": str(getattr(self, "score_type", "")),
                        "eval_name": str(getattr(self, "eval_name", "")),
                        "run_name": str(getattr(self, "run_name", "")),
                        "exp": str(getattr(self.args, "exp", "")),
                        "cmd": " ".join(sys.argv),
                    },
                    f,
                    indent=2,
                )
            with open(os.path.join(self.args.save_output_dir, "config_used.yaml"), "w") as f:
                yaml.safe_dump(self.config, f, sort_keys=False)
                
        # Loading Datasets
        self.dataset_names = self.args.datasets.split(',')
        self.datasets = {}
        for dataset_name in self.dataset_names:
            dataset_val = get_dataset_eval(self.config, dataset_name, predefined_index=True, subset_items=getattr(self.args, 'subset_items', None), subset_seed=getattr(self.args, 'subset_seed', 0))
            
            sampler_val = range(global_rank, len(dataset_val), num_tasks)

            curr_data_loader = torch.utils.data.DataLoader(
                                            dataset_val, sampler=sampler_val,
                                            batch_size=self.args.batch_size,
                                            num_workers=self.args.num_workers,
                                            pin_memory=True,
                                            drop_last=False
                                        )
            self.datasets[dataset_name] = curr_data_loader
        
        # Loading Model
        print("loading")
        config_path = self.config.get('config_path', 'RAE/configs/stage1/pretrained/DINOv2-B.yaml')
        rae_config, *_ = parse_configs(config_path)
        self.rae = instantiate_from_config(rae_config).to(self.device).eval()
        model = CDiT_models[self.config['model']](
            context_size=self.num_cond,
            input_size=latent_size,
            in_channels=self.rae.latent_dim,
            head_width=self.config.get('head_width', self.rae.latent_dim),
            head_depth=int(self.config.get('head_depth', 2)),
            head_num_heads=int(self.config.get('head_num_heads', 16)),
            learn_sigma=bool(self.config.get('learn_sigma', False)),
        )
        checkpoint_path = None
        if hasattr(args, 'checkpoint_path') and args.checkpoint_path:
            checkpoint_path = args.checkpoint_path
            print(f"Using checkpoint from --checkpoint_path: {checkpoint_path}")
        elif self.config.get('checkpoint_path'):
            checkpoint_path = self.config['checkpoint_path']
            print(f"Using checkpoint_path from config: {checkpoint_path}")
        elif self.config.get('checkpoint_name'):
            checkpoint_path = f'{self.config["results_dir"]}/{self.config["run_name"]}/checkpoints/{self.config["checkpoint_name"]}.pth.tar'
            print(f"Using checkpoint_name from config: {self.config['checkpoint_name']}")
        else:
            checkpoint_path = f'{self.config["results_dir"]}/{self.config["run_name"]}/checkpoints/{args.ckp}.pth.tar'
            print(f"Using fallback --ckp: {args.ckp}")
        load_model_checkpoint(model, checkpoint_path)
        model.eval()
        model.to(self.device)
        self.model = model if args.no_compile else torch.compile(model)
        self.model = torch.nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[self.local_rank],
            output_device=self.local_rank,
            find_unused_parameters=False,
        )
        tp = self.config.get('transport', {})
        shift_dim = self.rae.latent_dim * self.latent_size * self.latent_size
        shift_base = float(tp.get('time_dist_shift_base', 4096))
        time_dist_shift = math.sqrt(shift_dim / shift_base)
        if tp.get('time_dist_shift') is not None:
            time_dist_shift = float(tp['time_dist_shift'])
        if tp.get('time_dist_shift_disable', False):
            time_dist_shift = 1.0
        self.transport = Transport(
            model_type=getattr(ModelType, str(tp.get('model_type', 'velocity')).upper()),
            path_type=getattr(PathType, str(tp.get('path_type', 'linear')).upper()),
            loss_type=getattr(WeightType, str(tp.get('loss_type', 'velocity')).upper()),
            time_dist_type=str(tp.get('time_dist_type', 'uniform')),
            time_dist_shift=time_dist_shift,
            train_eps=1e-3,
            sample_eps=1e-3
        )
        self.sampler = Sampler(self.transport)
        self.model_without_ddp = self.model.module
         
        self.loss_fn = None
        if self.base_score_type == "lpips":
            self.loss_fn = lpips.LPIPS(net="alex").to(self.device)

        self.mode = 'cem' # assume CEM for planning
        self.num_samples = self.args.num_samples
        self.topk = self.args.topk
        self.opt_steps = self.args.opt_steps
        self.num_repeat_eval = self.args.num_repeat_eval
        self.action_dim = 3

    def init_mu_sigma(self, obs_0, num_control_points, dataset_name):
        n_evals = obs_0.shape[0]
        mu = torch.zeros(n_evals, num_control_points, self.action_dim)
        sigma = torch.ones(n_evals, num_control_points, self.action_dim)
        
        base_mu = torch.tensor(data_hyperparams[dataset_name]['mu'])
        base_var = torch.tensor(data_hyperparams[dataset_name]['var_scale'])
        
        mu[:] = base_mu
        sigma[:] = base_var
        
        return mu, sigma

    def init_mu_sigma_line(self, obs_0, dataset_name):
        n_evals = obs_0.shape[0]
        mu = torch.zeros(n_evals, self.action_dim)
        sigma = torch.ones(n_evals, self.action_dim)
        base_mu = torch.tensor(data_hyperparams[dataset_name]['mu'])
        base_var = torch.tensor(data_hyperparams[dataset_name]['var_scale'])
        mu[:] = base_mu
        sigma[:] = base_var
        return mu, sigma

    def apply_motion_prior(self, dxy: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        beta = float(self.prior_beta)
        backtrack_allow = float(self.backtrack_allow)

        out = dxy.clone()
        if out.numel() == 0:
            return out

        out = out.to(dtype=torch.float32)
        n, t, _ = out.shape

        if t <= 1:
            return out.to(dtype=dxy.dtype)

        d0 = out[:, 0]
        n0 = d0.norm(dim=-1, keepdim=True)
        d1 = out[:, 1]
        n1 = d1.norm(dim=-1, keepdim=True)
        dir0 = torch.where(n0 > float(eps), d0 / (n0 + float(eps)), d1 / (n1 + float(eps)))
        dir0 = torch.nan_to_num(dir0)

        dir = dir0
        for ti in range(1, t):
            prev = out[:, ti - 1]
            prev_n = prev.norm(dim=-1, keepdim=True)
            prev_dir = prev / (prev_n + float(eps))
            prev_dir = torch.nan_to_num(prev_dir)

            dir_new = beta * dir + (1.0 - beta) * prev_dir
            dir_n = dir_new.norm(dim=-1, keepdim=True)
            dir = torch.where(dir_n > float(eps), dir_new / (dir_n + float(eps)), dir)
            dir = torch.nan_to_num(dir)

            step = out[:, ti]
            proj0 = (step * dir).sum(dim=-1, keepdim=True)
            perp = step - proj0 * dir
            proj = proj0.clamp(min=-backtrack_allow)
            out[:, ti] = perp + proj * dir

        return out.to(dtype=dxy.dtype)

    def encode_to_latent(self, img_norm):
        img_norm = img_norm.to(self.device)
        with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda', dtype=torch.bfloat16):
            x_pix = img_norm * 0.5 + 0.5
            return self.rae.encode(x_pix)

    def encode_obs_seq(self, obs_image):
        return self.encode_to_latent(obs_image.flatten(0, 1)).unflatten(0, obs_image.shape[:2])

    def dino_latent_loss_flat(self, pred_latent, goal_latent):
        pred = pred_latent.float().flatten(2).transpose(1, 2)
        goal = goal_latent.float().flatten(2).transpose(1, 2)
        pred = F.normalize(pred, dim=-1)
        goal = F.normalize(goal, dim=-1)
        dist = 1.0 - (pred * goal).sum(dim=-1)
        return dist.mean(dim=-1)

    def dino_latent_loss(self, pred_latent, goal_latent):
        pred = F.normalize(pred_latent.float(), dim=1)
        goal = F.normalize(goal_latent.float(), dim=1)
        dist = 1.0 - (pred * goal).sum(dim=1)
        return dist.mean(dim=(1, 2))

    def decode_latent_to_img(self, latents, target_h, target_w):
        with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda', dtype=torch.bfloat16):
            samples = self.rae.decode(latents).float()
        samples = torch.nan_to_num(samples)
        if samples.shape[-2:] != (target_h, target_w):
            samples = F.interpolate(
                samples,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            )
        samples = torch.clamp(samples, 0.0, 1.0)
        return samples * 2.0 - 1.0

    def autoregressive_rollout_latent(
        self, obs_image, deltas, rollout_stride, return_sequence=True,
        input_is_latent=False, sample_ids=None, noise_epoch=0,
    ):
        if rollout_stride <= 0 or deltas.shape[1] == 0 or deltas.shape[1] % rollout_stride:
            raise ValueError("rollout_stride must be positive and divide the non-empty action sequence")
        device = self.device
        deltas = deltas.to(device)
        if self.args.legacy_action_frame:
            deltas = deltas.unflatten(1, (-1, rollout_stride)).sum(2)
        elif rollout_stride > 1:
            # Compose in waypoint units before normalizing the resulting displacement.
            stats = {key: value.to(deltas) for key, value in ACTION_STATS_TORCH.items()}
            xy = unnormalize_data(deltas[..., :2], stats)
            chunks = compose_se2_chunks(torch.cat((xy, deltas[..., 2:]), dim=-1), rollout_stride)
            deltas = torch.cat((normalize_data(chunks[..., :2], stats), chunks[..., 2:]), dim=-1)

        curr_latents = obs_image.to(device) if input_is_latent else self.encode_obs_seq(obs_image)
        batch_size = curr_latents.shape[0]
        sample_ids = list(range(batch_size)) if sample_ids is None else [int(idx) for idx in sample_ids]
        unique_ids = list(dict.fromkeys(sample_ids))
        noise_index = None
        if len(unique_ids) < batch_size:
            noise_rows = {sample_id: i for i, sample_id in enumerate(unique_ids)}
            noise_index = torch.tensor([noise_rows[sample_id] for sample_id in sample_ids], device=device)
        noise_shape = (self.rae.latent_dim, self.latent_size, self.latent_size)
        num_steps = deltas.shape[1]
        rel_t = torch.full((batch_size,), rollout_stride / 128.0, device=device)
        sample_fn = self.sampler.sample_ode(
            sampling_method=self.args.sampling_method,
            num_steps=self.args.num_steps,
            atol=1e-6,
            rtol=1e-3,
            reverse=False,
            t1_override=self.args.ode_t1,
        )

        pred_latents = [] if return_sequence else None
        for i, y in enumerate(deltas.unbind(dim=1)):
            z = make_latent_noise(
                unique_ids, noise_epoch * num_steps + i, 1, noise_shape,
                device, self.args.seed, self.args.noise_source,
            )
            if noise_index is not None:
                z = z.index_select(0, noise_index)
            with torch.amp.autocast('cuda', enabled=device.type == 'cuda', dtype=torch.bfloat16):
                xs = sample_fn(
                    z,
                    self.model_without_ddp,
                    y=y,
                    x_cond=curr_latents[:, :self.num_cond],
                    rel_t=rel_t,
                    return_final_only=True,
                )
                samples_latent = xs[-1].clone()
                del xs

            if return_sequence:
                pred_latents.append(samples_latent)
            if i + 1 < num_steps:
                curr_latents = torch.cat((curr_latents[:, 1:], samples_latent.unsqueeze(1)), dim=1)

        return torch.stack(pred_latents, dim=1) if return_sequence else samples_latent
        
    def _run_rollout_latent(self, obs_image, obs_latent, deltas, *, return_sequence, sample_ids, noise_epoch):
        rollout_stride = self.args.rollout_stride
        if obs_latent is None:
            # Legacy subclass overrides accept RGB observations and the original arguments.
            return self.autoregressive_rollout_latent(
                obs_image.expand(deltas.shape[0], -1, -1, -1, -1).contiguous(),
                deltas, rollout_stride, return_sequence=return_sequence,
            )
        return self.autoregressive_rollout_latent(
            obs_latent.expand(deltas.shape[0], -1, -1, -1, -1),
            deltas, rollout_stride, return_sequence=return_sequence,
            input_is_latent=True, sample_ids=sample_ids, noise_epoch=noise_epoch,
        )

    def _candidate_actions(self, controls, traj_sampler, len_traj_pred):
        if traj_sampler == "curve":
            xy_norm = F.interpolate(
                controls[..., :2].transpose(1, 2), size=len_traj_pred,
                mode='linear', align_corners=True,
            ).transpose(1, 2)
            terminal_bias = controls[:, -1, 2]
        else:
            xy_norm = controls[:, None, :2].expand(-1, len_traj_pred, -1)
            terminal_bias = controls[:, 2]

        if self.prior_mix != 0.0:
            prior_xy = self.apply_motion_prior(xy_norm)
            xy_norm = (1.0 - self.prior_mix) * xy_norm + self.prior_mix * prior_xy

        delta_yaw = calculate_delta_yaw(unnormalize_data(xy_norm, ACTION_STATS_TORCH))
        delta_yaw[:, -1, 0] += terminal_bias * math.pi
        if self.args.legacy_action_frame:
            deltas_start = torch.cat((xy_norm, wrap_yaw(delta_yaw)), dim=-1)
            return deltas_start, deltas_start
        body_actions = build_body_frame_actions_from_start_deltas(xy_norm, delta_yaw, ACTION_STATS_TORCH)
        deltas_start = torch.cat((xy_norm, body_actions[..., 2:]), dim=-1)
        return deltas_start, body_actions

    def generate_actions(
        self, dataset_save_output_dir, dataset_name, idxs, obs_image, goal_image,
        gt_actions, len_traj_pred, *, return_yaws=False,
    ):
        sample_ids = [int(idx) for idx in idxs.flatten().tolist()]
        plot_root = dataset_save_output_dir if dataset_save_output_dir is not None else self.args.save_output_dir
        image_plot_dir = None
        if self.args.plot or self.args.save_preds:
            image_plot_dir = os.path.join(plot_root, 'plots')
            os.makedirs(image_plot_dir, exist_ok=True)

        n_evals = obs_image.shape[0]
        goal_img = goal_image.squeeze(1) if goal_image.dim() == 5 else goal_image
        goal_latent_all = self.encode_to_latent(goal_img)
        obs_latents = None
        if type(self).autoregressive_rollout_latent is WM_Planning_Evaluator.autoregressive_rollout_latent:
            obs_latents = torch.cat([
                self.encode_obs_seq(obs_image[traj:traj+1]) for traj in range(n_evals)
            ], dim=0)
        target_h, target_w = obs_image.shape[-2:]

        traj_sampler = str(getattr(self.args, "traj_sampler", "curve") or "curve").strip().lower()
        if traj_sampler not in {"curve", "line"}:
            traj_sampler = "curve"

        num_control_points = 3
        if traj_sampler == "curve":
            mu, sigma = self.init_mu_sigma(obs_image, num_control_points, dataset_name)
        else:
            mu, sigma = self.init_mu_sigma_line(obs_image, dataset_name)
        mu, sigma = mu.to(self.device), sigma.to(self.device)

        batch_repeats = 1 if self.num_repeat_eval * self.num_samples > 120 else self.num_repeat_eval
        for i in range(self.opt_steps):
            for traj, traj_id in enumerate(sample_ids):
                # Negative step indices keep proposal seeds apart from rollout seeds.
                proposal_noise = make_latent_noise(
                    [traj_id], -i - 1, self.num_samples, mu[traj].shape,
                    self.device, self.args.seed, self.args.noise_source,
                )
                sample = proposal_noise * sigma[traj] + mu[traj]
                deltas_start, body_actions = self._candidate_actions(sample, traj_sampler, len_traj_pred)

                obs_latent = obs_latents[traj:traj+1] if obs_latents is not None else None
                cur_losses = []
                for first_repeat in range(0, self.num_repeat_eval, batch_repeats):
                    repeats = range(first_repeat, min(first_repeat + batch_repeats, self.num_repeat_eval))
                    candidate_ids = []
                    for r in repeats:
                        first_id = (traj_id * self.num_repeat_eval + r) * self.num_samples
                        if self.args.common_noise:
                            candidate_ids.extend([first_id] * self.num_samples)
                        else:
                            candidate_ids.extend(range(first_id, first_id + self.num_samples))
                    pred_latents = self._run_rollout_latent(
                        obs_image[traj:traj+1], obs_latent, body_actions.repeat(len(repeats), 1, 1),
                        return_sequence=False, sample_ids=candidate_ids, noise_epoch=i,
                    )

                    if self.base_score_type == "dino":
                        base_loss = self.dino_latent_loss(pred_latents, goal_latent_all[traj:traj+1])
                        if self.args.plot and first_repeat == 0:
                            preds = self.decode_latent_to_img(pred_latents[:self.num_samples], target_h, target_w)
                    else:
                        preds_all = self.decode_latent_to_img(pred_latents, target_h, target_w)
                        goal_imgs = goal_img[traj:traj+1].to(self.device).expand_as(preds_all)
                        base_loss = self.loss_fn(preds_all, goal_imgs)
                        if self.args.plot and first_repeat == 0:
                            preds = preds_all[:self.num_samples].clone()
                        del preds_all
                    cur_losses.append(base_loss.reshape(len(repeats), self.num_samples))
                    del pred_latents
                loss = torch.cat(cur_losses, dim=0).mean(dim=0)

                sorted_idx = torch.argsort(loss)
                topk_idx = sorted_idx[:self.topk]
                
                topk_samples = sample[topk_idx]
                mu[traj] = topk_samples.mean(dim=0)
                sigma[traj] = topk_samples.std(dim=0, unbiased=(topk_samples.shape[0] > 1)).clamp(min=1e-4)

                if self.args.plot:
                    plot_topn = getattr(self.args, "plot_topn", self.args.num_samples)
                    if plot_topn is None or plot_topn <= 0:
                        plot_idx = sorted_idx
                    else:
                        plot_idx = sorted_idx[: min(int(plot_topn), sorted_idx.numel())]
                    self.visualize_trajectories(
                        dataset_name, gt_actions, image_plot_dir, i, traj, traj_id, deltas_start,
                        obs_image[traj:traj+1], goal_img[traj:traj+1], preds, loss, plot_idx, topk_idx,
                    )

        deltas_start, body_actions = self._candidate_actions(mu, traj_sampler, len_traj_pred)
        pred_latents = self._run_rollout_latent(
            obs_image, obs_latents, body_actions, return_sequence=False,
            sample_ids=sample_ids, noise_epoch=self.opt_steps,
        )
        if self.base_score_type == "lpips" or self.args.save_preds or self.args.plot:
            preds = self.decode_latent_to_img(pred_latents, target_h, target_w)

        if self.base_score_type == "dino":
            loss = self.dino_latent_loss(pred_latents, goal_latent_all).flatten(0)
        else:
            loss = self.loss_fn(preds, goal_img.to(self.device)).flatten(0)

        if self.args.save_preds:
            save_planning_pred(dataset_save_output_dir, n_evals, idxs, obs_image, goal_image, preds, deltas_start, loss, gt_actions)
        
        if self.args.plot:
            idx_string = "_".join(map(str, sample_ids))
            img_name = os.path.join(image_plot_dir, f'FINAL_{idx_string}.png')
            plot_batch_final(obs_image[:, -1].to(self.device), preds, goal_img.to(self.device), idxs, loss, save_path=img_name)

        pred_actions = get_action_torch(deltas_start[:, :, :2], ACTION_STATS_TORCH)
        pred_yaws = wrap_yaw(deltas_start[..., 2].cumsum(dim=1))
        return pred_actions, pred_yaws if return_yaws else pred_yaws[:, -1]

    def visualize_trajectories(self, dataset_name, gt_actions, image_plot_dir, i, traj, traj_id, deltas, cur_obs_image, cur_goal_image, preds, loss, plot_idx, topk_idx):
        preds = preds[plot_idx]
        deltas = deltas[plot_idx]
        loss = loss[plot_idx]

        img_for_plotting = torch.cat([cur_goal_image[0:1].to(self.device), preds])
        loss_for_plotting = torch.cat((torch.tensor([0], device=self.device), loss))
        img_name = os.path.join(image_plot_dir, f'idx{traj_id}_iter{i}.png')
        plot_images_with_losses(img_for_plotting, loss_for_plotting, save_path=img_name)
        plot_name = os.path.join(image_plot_dir, f'idx{traj_id}_iter{i}_trajs.png')
        highlight_idx = torch.tensor([0], device=self.device)
        log_viz_single(
                        dataset_name, 
                        cur_obs_image[0], 
                        cur_goal_image[0], 
                        preds, 
                        deltas, 
                        loss, 
                        highlight_idx, 
                        gt_actions[traj], 
                        ACTION_STATS_TORCH, 
                        plan_iter=i, 
                        output_dir=plot_name
                    )
    
    def autoregressive_rollout(self, obs_image, deltas, rollout_stride, return_sequence=True):
        device = self.device
        obs_image = obs_image.to(device)
        B = obs_image.shape[0]
        target_h, target_w = obs_image.shape[-2], obs_image.shape[-1]

        pred_latents = self.autoregressive_rollout_latent(obs_image, deltas, rollout_stride, return_sequence=return_sequence)

        if return_sequence:
            decoded = self.decode_latent_to_img(pred_latents.flatten(0, 1), target_h, target_w)
            return decoded.unflatten(0, (B, pred_latents.shape[1]))

        return self.decode_latent_to_img(pred_latents, target_h, target_w)
    
    def get_eval_name(self):
        traj_sampler = str(getattr(self.args, "traj_sampler", "curve") or "curve").strip().lower()
        if traj_sampler == "line":
            self.eval_name = f'{self.score_type}_line_CEM_N{self.args.num_samples}_K{self.args.topk}_RS{self.args.rollout_stride}_rep{self.args.num_repeat_eval}_OPT{self.args.opt_steps}'
        else:
            self.eval_name = f'{self.score_type}_CEM_N{self.args.num_samples}_K{self.args.topk}_RS{self.args.rollout_stride}_rep{self.args.num_repeat_eval}_OPT{self.args.opt_steps}'
        
    def actions_to_traj(self, actions, yaws=None):
        actions = actions.detach().to(device="cpu", dtype=torch.float64)

        positions_xyz = torch.zeros((actions.shape[0], 3), dtype=torch.float64)
        positions_xyz[:, :2] = actions

        orientations_quat_wxyz = torch.zeros((actions.shape[0], 4), dtype=torch.float64)
        if yaws is None:
            orientations_quat_wxyz[:, 0] = 1
        else:
            half_yaws = yaws.detach().to(device="cpu", dtype=torch.float64).reshape(-1) / 2
            orientations_quat_wxyz[:, 0] = half_yaws.cos()
            orientations_quat_wxyz[:, 3] = half_yaws.sin()

        timestamps = torch.arange(actions.shape[0], dtype=torch.float64)
        traj = PoseTrajectory3D(
            positions_xyz=positions_xyz.numpy(),
            orientations_quat_wxyz=orientations_quat_wxyz.numpy(),
            timestamps=timestamps.numpy(),
        )
        return traj
    
    @torch.no_grad
    def evaluate(self):
        
        for dataset_name in self.dataset_names:
            metric_logger = dist.MetricLogger(delimiter="  ")
            for name in ('ate', 'rpe_trans', 'rpe_rot', 'pos_diff_norm', 'yaw_diff_norm'):
                metric_logger.add_meter(f'{dataset_name}_{name}', dist.SmoothedValue())
            eval_save_output_dir = None
            
            if self.args.save_preds:
                dataset_save_output_dir = os.path.join(self.args.save_output_dir, dataset_name)
                os.makedirs(dataset_save_output_dir, exist_ok=True)
                eval_save_output_dir = os.path.join(dataset_save_output_dir, self.eval_name)
                os.makedirs(eval_save_output_dir, exist_ok=True)
            
            curr_data_loader = self.datasets[dataset_name]
            batches = metric_logger.log_every(curr_data_loader, 1, 'Test:') if len(curr_data_loader) else ()
            for (idxs, obs_image, goal_image, gt_actions, goal_pos) in batches:
                obs_image = obs_image[:, -self.num_cond:]
                with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda', dtype=torch.bfloat16):
                    pred_actions, pred_yaws = self.generate_actions(
                        eval_save_output_dir, dataset_name, idxs, obs_image, goal_image, gt_actions,
                        self.config["trajectory_eval_len_traj_pred"], return_yaws=True,
                    )
                for i in range(len(obs_image)):
                    pred_traj_i = self.actions_to_traj(pred_actions[i, :, :2], yaws=pred_yaws[i])
                    gt_traj_i = self.actions_to_traj(gt_actions[i, :, :2], yaws=gt_actions[i, :, 2])
                    
                    ate, rpe_trans, rpe_rot = self.eval_metrics(gt_traj_i, pred_traj_i)

                    pos_diff = pred_actions[i, -1, :2].cpu() - goal_pos[i, 0, :2]
                    yaw_diff = pred_yaws[i, -1].cpu() - goal_pos[i, 0, -1]
                    metric_logger.update(**{
                        f'{dataset_name}_ate': ate,
                        f'{dataset_name}_rpe_trans': rpe_trans,
                        f'{dataset_name}_rpe_rot': rpe_rot,
                        f'{dataset_name}_pos_diff_norm': pos_diff.norm(),
                        f'{dataset_name}_yaw_diff_norm': wrap_yaw(yaw_diff).abs(),
                    })
            if len(curr_data_loader) == 0:
                metric_logger.add_meter('total_time', dist.SmoothedValue())
            output_fn = os.path.join(self.args.save_output_dir, f'{dataset_name}_{self.run_name}.json')
            save_metric_to_disk(metric_logger, output_fn)
            
    def eval_metrics(self, traj_ref, traj_pred):
        traj_ref, traj_pred = sync.associate_trajectories(traj_ref, traj_pred)
        
        result = main_ape.ape(traj_ref, traj_pred, est_name='traj',
            pose_relation=PoseRelation.translation_part, align=False, correct_scale=False)
        ate = result.stats['rmse']

        result = main_rpe.rpe(traj_ref, traj_pred, est_name='traj',
            pose_relation=PoseRelation.rotation_angle_deg, align=False, correct_scale=False,
            delta=1.0, delta_unit=metrics.Unit.frames, rel_delta_tol=0.1)
        rpe_rot = result.stats['rmse']

        result = main_rpe.rpe(traj_ref, traj_pred, est_name='traj',
            pose_relation=PoseRelation.translation_part, align=False, correct_scale=False,
            delta=1.0, delta_unit=metrics.Unit.frames, rel_delta_tol=0.1)
        rpe_trans = result.stats['rmse']

        return ate, rpe_trans, rpe_rot
    
def get_args_parser():
    parser = argparse.ArgumentParser()

    # Default Args
    parser.add_argument("--exp", type=str, default=None, help="experiment name")
    parser.add_argument("--ckp", type=str, default='0100000', help="experiment name")

    parser.add_argument("--datasets", type=str, default=None, help="dataset name")
    parser.add_argument("--output_dir", type=str, default=None, help="output dir to save model predictions")
    parser.add_argument('--save_preds', action='store_true', default=False, help='whether to save prediction tensors or not')
    parser.add_argument("--num_workers", type=int, default=8, help="num workers")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="full path to checkpoint file, if provided overrides --ckp")
    parser.add_argument("--subset_items", type=int, default=0, help="number of evaluation samples (items) to run (0 means all)")
    parser.add_argument("--subset_seed", type=int, default=0, help="random seed for subset sampling")
    parser.add_argument("--run_tag", type=str, default="", help="optional run tag for unique output folder/name; default uses timestamp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise_source", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--common_noise", action="store_true", help="share latent noise across candidates within each repeat")
    parser.add_argument("--sampling_method", type=str, default="euler")
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--ode_t1", type=float, default=None)
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--legacy_action_frame", action="store_true", help="use start-frame actions and sum rollout chunks for comparison")

    # Planning Specific Args
    parser.add_argument("--num_samples", type=int, default=10, help="num nomad samples to predict")
    parser.add_argument("--rollout_stride", type=int, default=1, help="rollout stride")
    parser.add_argument("--topk", type=int, default=5, help="top k samples to take mean and var for CEM")
    parser.add_argument("--opt_steps", type=int, default=15, help="num iterations for CEM")
    parser.add_argument("--num_repeat_eval", type=int, default=1, help="number of evals for one action")
    parser.add_argument("--prior_mix", type=float, default=0.0)
    parser.add_argument("--backtrack_allow", type=float, default=0.0)
    parser.add_argument("--prior_beta", type=float, default=0.8)
    parser.add_argument(
        "--traj_sampler",
        type=str,
        default="",
        choices=["curve", "line"],
        help="trajectory sampling mode for CEM: curve (control points + interpolation) or line (constant delta); if omitted, uses planning_traj_sampler in the YAML config",
    )
    parser.add_argument('--plot', action='store_true', default=False)
    parser.add_argument("--plot_topn", type=int, default=10, help="only visualize top-n candidate trajectories (by loss) per CEM iteration; <=0 means all")
    parser.add_argument(
        "--score_type",
        type=str,
        default=None,
        choices=["dino", "lpips"],
        help="CEM scoring method; defaults to planning_score_type in YAML, then dino",
    )
    return parser


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    
    evaluator = WM_Planning_Evaluator(args)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    gpu_id = torch.cuda.current_device()  # Or args.gpu if explicitly set
    evaluator.evaluate()
