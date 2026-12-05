# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from time import time
import warnings

from PIL import Image
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAE_SRC = os.path.join(PROJECT_ROOT, "RAE", "src")
if RAE_SRC not in sys.path:
    sys.path.append(RAE_SRC)
from RAE.src.utils.model_utils import instantiate_from_config
from RAE.src.utils.train_utils import parse_configs
from RAE.src.stage1.rae import RAE
from RAE.src.stage2.transport.transport import Transport, ModelType, PathType, WeightType, Sampler
import misc
import distributed as dist
from distributed import init_distributed
from models import CDiT_models
from datasets import EvalDataset


def load_model_checkpoint(model, checkpoint_path):
    """Load a training checkpoint or bare state dict into an uncompiled model."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected a state dict or training checkpoint in {checkpoint_path}")
    if all(torch.is_tensor(value) for value in checkpoint.values()):
        state = checkpoint
    elif 'ema' in checkpoint:
        state = checkpoint['ema']
    elif 'model' in checkpoint:
        warnings.warn(f"No EMA weights in {checkpoint_path}; loading model weights", stacklevel=2)
        state = checkpoint['model']
    else:
        raise ValueError(f"No EMA, model, or bare weights found in {checkpoint_path}")

    if not isinstance(state, dict) or not state:
        raise ValueError(f"Expected a non-empty state dict in {checkpoint_path}")
    prefix = '_orig_mod.'
    weights = OrderedDict((key.removeprefix(prefix), value) for key, value in state.items())
    if len(weights) != len(state):
        raise ValueError(f"Duplicate state dict keys after removing {prefix} in {checkpoint_path}")
    if hasattr(state, '_metadata'):
        weights._metadata = OrderedDict(
            ('' if key == '_orig_mod' else key.removeprefix(prefix), value)
            for key, value in state._metadata.items()
        )
    model.load_state_dict(weights, strict=True)


def make_latent_noise(sample_ids, step_idx, num_goals, shape, device, seed, noise_source):
    """Generate FP32 noise in sample-major, goal-minor order."""
    device = torch.device(device)
    if noise_source == 'cpu':
        noise_device = torch.device('cpu')
    elif noise_source == 'cuda' and device.type == 'cuda':
        noise_device = device
    else:
        raise ValueError(f"Invalid noise_source {noise_source!r} for device {device}")

    if isinstance(sample_ids, torch.Tensor):
        sample_ids = sample_ids.reshape(-1).tolist()
    generator = torch.Generator(device=noise_device)
    noise = torch.empty((len(sample_ids), num_goals, *shape), device=noise_device, dtype=torch.float32)
    for batch_idx, sample_id in enumerate(sample_ids):
        for goal_idx in range(num_goals):
            key = f'{seed}:{int(sample_id)}:{int(step_idx)}:{goal_idx}'.encode('ascii')
            sample_seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little')
            generator.manual_seed(sample_seed)
            torch.randn(shape, generator=generator, out=noise[batch_idx, goal_idx])
    return noise.flatten(0, 1).to(device)


@torch.no_grad()
def _encode_observations(rae, observations, device, precision):
    pixels = observations.to(device).flatten(0, 1) * 0.5 + 0.5
    with torch.amp.autocast(device.type, enabled=precision == 'bf16', dtype=torch.bfloat16):
        return rae.encode(pixels).unflatten(0, observations.shape[:2])


def save_image(output_file, img):
    img = img.detach().cpu().float()
    img = torch.nan_to_num(img).clamp(0, 1)
    img_np = (img.permute(1, 2, 0).numpy() * 255).astype('uint8')
    image = Image.fromarray(img_np, mode='RGB')
    fd, tmp_path = tempfile.mkstemp(
        prefix=".frame-", suffix=".tmp", dir=os.path.dirname(output_file) or ".",
    )
    try:
        with os.fdopen(fd, "wb") as file:
            image.save(file, format="PNG")
        os.replace(tmp_path, output_file)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    
    
def get_dataset_eval(config, dataset_name, eval_type, predefined_index=True):
    data_config = config["eval_datasets"][dataset_name]    
    if predefined_index:
        predefined_index = f"data_splits/{dataset_name}/test/{eval_type}.pkl"
    else:
        predefined_index=None

    
    dataset = EvalDataset(
                data_folder=data_config["data_folder"],
                data_split_folder=data_config["test"],
                dataset_name=dataset_name,
                image_size=config["image_size"],
                min_dist_cat=config["eval_distance"]["eval_min_dist_cat"],
                max_dist_cat=config["eval_distance"]["eval_max_dist_cat"],
                len_traj_pred=config["eval_len_traj_pred"],
                traj_stride=config["traj_stride"], 
                context_size=config["eval_context_size"],
                normalize=config["normalize"],
                transform=misc.transform,
                goals_per_obs=4,
                predefined_index=predefined_index,
                traj_names='traj_names.txt'
            )
    
    return dataset

@torch.no_grad()
def model_forward_wrapper(
    all_models, curr_obs, curr_delta, num_timesteps, latent_size, device, num_cond,
    sampling_method, num_steps, num_goals=1, rel_t=None, input_is_latent=False, *,
    sample_ids=None, step_idx=0, seed=0, noise_source='cpu', precision='bf16', ode_t1=None,
):
    model, _, sampler, rae = all_models
    device = torch.device(device)
    batch_size = curr_obs.shape[0]
    if input_is_latent:
        x = curr_obs.to(device)
    else:
        x = _encode_observations(rae, curr_obs, device, precision)
    x_cond = x[:, :num_cond]
    if num_goals > 1:
        x_cond = x_cond.repeat_interleave(num_goals, dim=0)
    y = curr_delta.to(device).flatten(0, 1)
    if rel_t is None:
        rel_t = torch.full((batch_size,), num_timesteps / 128., device=device)
    else:
        rel_t = rel_t.to(device).reshape(-1)
    if rel_t.numel() == batch_size:
        rel_t = rel_t.repeat_interleave(num_goals)
    elif rel_t.numel() != batch_size * num_goals:
        raise ValueError("rel_t must contain one value per sample or per goal")

    if sample_ids is None:
        sample_ids = range(batch_size)
    z = make_latent_noise(
        sample_ids, step_idx, num_goals, (rae.latent_dim, latent_size, latent_size),
        device, seed, noise_source,
    )

    with torch.amp.autocast(device.type, enabled=precision == 'bf16', dtype=torch.bfloat16):
        sample_fn = sampler.sample_ode(
            sampling_method=sampling_method,
            num_steps=num_steps,
            atol=1e-6,
            rtol=1e-3,
            reverse=False,
            t1_override=ode_t1,
        )
        samples_latent = sample_fn(
            z, model.module if hasattr(model, 'module') else model,
            return_final_only=True, y=y, x_cond=x_cond, rel_t=rel_t,
        )[-1]

        samples = rae.decode(samples_latent).float()
        samples = torch.nan_to_num(samples)

        return torch.clamp(samples, 0.0, 1.0), samples_latent


def _get_rollout_stride(input_fps, rollout_fps, num_deltas=None):
    if rollout_fps <= 0:
        raise ValueError(f"rollout_fps must be positive, got {rollout_fps}")
    if input_fps <= 0 or input_fps % rollout_fps != 0:
        raise ValueError(f"input_fps ({input_fps}) must be a positive multiple of rollout_fps ({rollout_fps})")
    rollout_stride = input_fps // rollout_fps
    if num_deltas is not None and num_deltas % rollout_stride != 0:
        raise ValueError(f"Action sequence length ({num_deltas}) must be divisible by rollout_stride ({rollout_stride})")
    return rollout_stride


def generate_rollout(args, output_dir, rollout_fps, idxs, all_models, obs_image, gt_image, delta, num_cond, device, perf=None, profile_state=None):
    device = torch.device(device)
    rollout_stride = _get_rollout_stride(args.input_fps, rollout_fps, delta.shape[1])
    gt_image = gt_image[:, rollout_stride-1::rollout_stride]

    delta = delta.unflatten(1, (-1, rollout_stride))  # (B, T', stride, D)
    B, T_group, S, D = delta.shape
    if D >= 3:
        x = torch.zeros(B, T_group, device=delta.device, dtype=delta.dtype)
        y = torch.zeros_like(x)
        th = torch.zeros_like(x)
        for s in range(S):
            dx = delta[:, :, s, 0]
            dy = delta[:, :, s, 1]
            dth = delta[:, :, s, 2]
            c = torch.cos(th)
            si = torch.sin(th)
            x = x + c * dx - si * dy
            y = y + si * dx + c * dy
            th = th + dth
        two_pi = 2.0 * math.pi
        th = th - two_pi * torch.floor((th + math.pi) / two_pi)
        delta_se2 = torch.stack([x, y, th], dim=-1)
        if D > 3:
            delta_rest = delta[:, :, :, 3:].sum(dim=2)
            delta = torch.cat([delta_se2, delta_rest], dim=-1)
        else:
            delta = delta_se2
    else:
        delta = delta.sum(2)

    if not args.gt:
        _, _, _, rae = all_models
        curr_latents = _encode_observations(rae, obs_image, device, args.precision)

    for i in range(gt_image.shape[1]):
        curr_delta = delta[:, i:i+1].to(device)
        
        if args.gt:
            x_pred_pixels = (gt_image[:, i].clone().to(device) * 0.5 + 0.5).clamp(0, 1)
        else:
            bs = curr_latents.shape[0]
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time()
            
            input_latents = curr_latents[:, -num_cond:]

            x_pred_pixels, x_pred_latent = model_forward_wrapper(
                all_models,
                input_latents,
                curr_delta,
                rollout_stride,
                args.latent_size,
                num_cond=num_cond,
                sampling_method=args.sampling_method,
                num_steps=args.num_steps,
                num_goals=1,
                device=device,
                input_is_latent=True,
                sample_ids=idxs,
                step_idx=i,
                seed=args.seed,
                noise_source=args.noise_source,
                precision=args.precision,
                ode_t1=args.ode_t1,
            )
            
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t1 = time()
            elapsed = t1 - t0
            
            mem_mb = 0.0
            if device.type == 'cuda':
                mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            print(f"[Infer] rollout_step={i} batch_size={bs} elapsed={elapsed:.3f}s, peak_mem={mem_mb:.1f}MB")
            if perf is not None:
                p = perf['rollout']
                p['time_total'] += elapsed
                p['step_count'] += 1
                p['mem_total'] += mem_mb
                p['sample_total'] += bs
                p['mem_peak_overall_mb'] = max(p['mem_peak_overall_mb'], mem_mb)

            if profile_state is not None:
                profile_state['seen'] = int(profile_state.get('seen', 0)) + 1

            x_pred_latent = x_pred_latent.unsqueeze(1)
            curr_latents = torch.cat((curr_latents, x_pred_latent), dim=1)
            curr_latents = curr_latents[:, -num_cond:]

        visualize_preds(output_dir, idxs, i, x_pred_pixels)

def generate_time(args, output_dir, idxs, all_models, obs_image, gt_output, delta, secs, num_cond, device, perf=None, profile_state=None):
    device = torch.device(device)
    eval_timesteps = [int(sec) * args.input_fps for sec in secs]
    for timestep in eval_timesteps:
        if not 1 <= timestep <= delta.shape[1]:
            raise ValueError(f"Requested timestep {timestep} outside action sequence length {delta.shape[1]}")

    target_h, target_w = obs_image.shape[-2:]
    if not args.gt:
        _, _, _, rae = all_models
        base_obs = _encode_observations(rae, obs_image, device, args.precision)

    for sec, timestep in zip(secs, eval_timesteps):
        delta_seq = delta[:, :timestep].to(device)
        B, T, D = delta_seq.shape
        if D >= 3:
            x = torch.zeros(B, device=device, dtype=delta_seq.dtype)
            y = torch.zeros_like(x)
            th = torch.zeros_like(x)
            for s in range(T):
                dx = delta_seq[:, s, 0]
                dy = delta_seq[:, s, 1]
                dth = delta_seq[:, s, 2]
                c = torch.cos(th)
                si = torch.sin(th)
                x = x + c * dx - si * dy
                y = y + si * dx + c * dy
                th = th + dth
            two_pi = 2.0 * math.pi
            th = th - two_pi * torch.floor((th + math.pi) / two_pi)
            delta_se2 = torch.stack([x, y, th], dim=-1)
            if D > 3:
                delta_rest = delta_seq[:, :, 3:].sum(dim=1)
                delta_comp = torch.cat([delta_se2, delta_rest], dim=-1)
            else:
                delta_comp = delta_se2
        else:
            delta_comp = delta_seq.sum(dim=1)
        curr_delta = delta_comp.unsqueeze(1)
        if args.gt:
            x_pred_pixels = (gt_output[:, timestep-1].clone().to(device) * 0.5 + 0.5).clamp(0, 1)
        else:
            bs = base_obs.shape[0]
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)

            t0 = time()
            x_pred_pixels, _ = model_forward_wrapper(
                all_models,
                base_obs,
                curr_delta,
                timestep,
                args.latent_size,
                num_cond=num_cond,
                sampling_method=args.sampling_method,
                num_steps=args.num_steps,
                num_goals=1,
                device=device,
                input_is_latent=True,
                sample_ids=idxs,
                step_idx=timestep,
                seed=args.seed,
                noise_source=args.noise_source,
                precision=args.precision,
                ode_t1=args.ode_t1,
            )
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t1 = time()
            elapsed = t1 - t0
            mem_mb = 0.0
            if device.type == 'cuda':
                mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            print(f"[Infer] time_sec={sec} batch_size={bs} elapsed={elapsed:.3f}s, peak_mem={mem_mb:.1f}MB")
            if perf is not None:
                p = perf['time']
                p['time_total'] += elapsed
                p['step_count'] += 1
                p['mem_total'] += mem_mb
                p['sample_total'] += bs
                p['mem_peak_overall_mb'] = max(p['mem_peak_overall_mb'], mem_mb)

            if profile_state is not None:
                profile_state['seen'] = int(profile_state.get('seen', 0)) + 1

        if x_pred_pixels.shape[-2:] != (target_h, target_w):
            x_pred_pixels = F.interpolate(
                x_pred_pixels,
                size=(target_h, target_w),
                mode='bicubic',
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)

        visualize_preds(output_dir, idxs, sec, x_pred_pixels)

def visualize_preds(output_dir, idxs, sec, x_pred_pixels):
    flat_idxs = idxs.view(-1)
    for batch_idx, sample_idx in enumerate(flat_idxs):
        sample_idx = int(sample_idx.item())
        sample_folder = os.path.join(output_dir, f'id_{sample_idx}')
        os.makedirs(sample_folder, exist_ok=True)
        image_file = os.path.join(sample_folder, f'{int(sec)}.png')
        save_image(image_file, x_pred_pixels[batch_idx])




def _is_sample_complete(output_dir, sample_idx, expected_secs):
    sample_folder = os.path.join(output_dir, f'id_{int(sample_idx)}')
    if not os.path.isdir(sample_folder):
        return False
    if expected_secs is None or len(expected_secs) == 0:
        return False
    for sec in expected_secs:
        png_path = os.path.join(sample_folder, f'{int(sec)}.png')
        if not os.path.isfile(png_path) or os.path.getsize(png_path) == 0:
            return False
    return True


def _filter_batch_by_existing(output_dir, idxs, obs_image, gt_image, delta, expected_secs):
    idxs_1d = idxs.view(-1)
    keep = []
    for i in range(int(idxs_1d.shape[0])):
        sid = int(idxs_1d[i].item())
        if not _is_sample_complete(output_dir, sid, expected_secs):
            keep.append(i)
    if len(keep) == 0:
        return None

    keep_t_cpu = torch.as_tensor(keep, device='cpu', dtype=torch.long)

    def _sel0(x):
        return x.index_select(0, keep_t_cpu.to(device=x.device))

    return (
        idxs_1d.index_select(0, keep_t_cpu.to(device=idxs_1d.device)),
        _sel0(obs_image),
        _sel0(gt_image),
        _sel0(delta),
    )


def build_run_signature(args, checkpoint_path, config):
    """Identify the settings and checkpoint that produced the output frames."""
    checkpoint = None
    if not args.gt:
        path = os.path.realpath(checkpoint_path)
        stat = os.stat(path)
        checkpoint = {"path": path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    rollout_fps = list(args.rollout_fps_values) if args.eval_type == 'rollout' else None
    return {
        "checkpoint": checkpoint,
        "gt": bool(args.gt),
        "eval_type": args.eval_type,
        "input_fps": args.input_fps,
        "rollout_fps": rollout_fps,
        "rollout_stride": (
            [_get_rollout_stride(args.input_fps, fps) for fps in rollout_fps]
            if rollout_fps is not None else None
        ),
        "num_sec_eval": args.num_sec_eval,
        "sampling_method": args.sampling_method,
        "num_steps": args.num_steps,
        "ode_t1": args.ode_t1,
        "seed": args.seed,
        "noise_source": args.noise_source,
        "precision": args.precision,
        "compile": not args.no_compile,
        "max_ids": args.max_ids,
        "datasets": list(dict.fromkeys(name.strip() for name in args.datasets.split(','))),
        "config_sha256": hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode()).hexdigest(),
    }


def _write_run_signature(path, signature):
    fd, tmp_path = tempfile.mkstemp(prefix=".run_signature.", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(signature, file, indent=2)
            file.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _prepare_run_signature(path, signature, target_subdirs):
    distributed = dist.is_dist_avail_and_initialized()
    can_resume = [False]
    if not distributed or dist.is_main_process():
        try:
            with open(path, encoding="utf-8") as file:
                existing_signature = json.load(file)
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            existing_signature = None

        can_resume[0] = existing_signature == signature
        if not can_resume[0]:
            if os.path.exists(path) or os.listdir(os.path.dirname(path)):
                warnings.warn(
                    f"Inference run signature is missing or differs at {path}; regenerating clips.",
                    stacklevel=2,
                )
            # Invalidating first protects a later retry if regeneration is interrupted.
            _write_run_signature(path, None)
            for output_dir in target_subdirs:
                if not os.path.isdir(output_dir):
                    continue
                with os.scandir(output_dir) as entries:
                    for entry in entries:
                        if entry.name.startswith("id_") and entry.is_dir(follow_symlinks=False):
                            shutil.rmtree(entry.path)

    if distributed:
        torch.distributed.broadcast_object_list(can_resume, src=0)
    return can_resume[0]


@torch.no_grad()
def main(args):
    if args.eval_type == 'rollout':
        for rollout_fps in args.rollout_fps_values:
            _get_rollout_stride(args.input_fps, rollout_fps)

    _, _, device, _ = init_distributed()
    device = torch.device(device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = args.precision != 'fp32'
        torch.backends.cudnn.allow_tf32 = args.precision != 'fp32'
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()
    exp_eval = args.exp

    # model & config setup
    if args.gt:
        args.save_output_dir = os.path.join(args.output_dir, 'gt')
    else:
        save_name = None
        if args.checkpoint_path:
            ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint_path))
            run_dir = os.path.dirname(ckpt_dir)
            save_name = os.path.basename(run_dir)
        if not save_name:
            save_name = os.path.basename(exp_eval).split('.')[0]
        save_name = f"{save_name}_{args.sampling_method}"
        args.save_output_dir = os.path.join(args.output_dir, save_name)

    os.makedirs(args.save_output_dir, exist_ok=True)

    with open("config/eval_config.yaml", "r") as f:
        default_config = yaml.safe_load(f)
    config = default_config

    with open(exp_eval, "r") as f:
        user_config = yaml.safe_load(f)
    config.update(user_config)

    if args.eval_min_dist_cat is not None or args.eval_max_dist_cat is not None:
        config.setdefault('eval_distance', {})
        if args.eval_min_dist_cat is not None:
            config['eval_distance']['eval_min_dist_cat'] = int(args.eval_min_dist_cat)
        if args.eval_max_dist_cat is not None:
            config['eval_distance']['eval_max_dist_cat'] = int(args.eval_max_dist_cat)

    if args.eval_len_traj_pred is not None:
        config['eval_len_traj_pred'] = int(args.eval_len_traj_pred)

    checkpoint_path = None
    if not args.gt:
        checkpoint_path = args.checkpoint_path or config.get('checkpoint_path')
        if not checkpoint_path:
            checkpoint_name = config.get('checkpoint_name') or args.ckp
            checkpoint_path = f'{config["results_dir"]}/{config["run_name"]}/checkpoints/{checkpoint_name}.pth.tar'
    signature = build_run_signature(args, checkpoint_path, config)

    latent_size = config['image_size'] // 14
    args.latent_size = latent_size

    num_cond = config['context_size']
    model_lst = (None, None, None, None)
    if not args.gt:
        config_path = config.get('config_path', 'RAE/configs/stage1/pretrained/DINOv2-B.yaml')
        rae_config, *_ = parse_configs(config_path)
        rae: RAE = instantiate_from_config(rae_config).to(device).eval()
        model_kwargs = {
            'context_size': num_cond,
            'input_size': latent_size,
            'in_channels': rae.latent_dim,
            'learn_sigma': bool(config.get('learn_sigma', False)),
            'head_width': config.get('head_width', rae.latent_dim),
            'head_depth': int(config.get('head_depth', 2)),
            'head_num_heads': int(config.get('head_num_heads', 16)),
        }
        try:
            model = CDiT_models[config['model']](**model_kwargs)
        except TypeError:
            model_kwargs.pop('head_width', None)
            model_kwargs.pop('head_depth', None)
            model_kwargs.pop('head_num_heads', None)
            model = CDiT_models[config['model']](**model_kwargs)
        
        load_model_checkpoint(model, checkpoint_path)
        model = model.to(device).eval()
        if not args.no_compile:
            model = torch.compile(model)

        tp = config.get("transport", {}) if isinstance(config, dict) else {}
        latent_size = int(config["image_size"]) // 14
        shift_dim = int(rae.latent_dim) * int(latent_size) * int(latent_size)
        shift_base = float(tp.get("time_dist_shift_base", 4096))
        time_dist_shift = math.sqrt(float(shift_dim) / float(shift_base))
        if 'time_dist_shift' in tp and tp.get('time_dist_shift') is not None:
            time_dist_shift = float(tp.get('time_dist_shift'))
        if bool(tp.get('time_dist_shift_disable', False)):
            time_dist_shift = 1.0
        print(f"[Infer] Using time_dist_shift={time_dist_shift:.4f} = sqrt({shift_dim}/{shift_base}).")

        transport = Transport(
            model_type=getattr(ModelType, str(tp.get('model_type', 'velocity')).upper()),
            path_type=getattr(PathType, str(tp.get('path_type', 'linear')).upper()),
            loss_type=getattr(WeightType, str(tp.get('loss_type', 'velocity')).upper()),
            time_dist_type=str(tp.get('time_dist_type', 'uniform')),
            time_dist_shift=time_dist_shift,
            train_eps=1e-3,
            sample_eps=1e-3,
        )
        sampler = Sampler(transport)
        model_lst = (model, transport, sampler, rae)

    # Loading Datasets
    datasets = {}
    max_ids = args.max_ids
    selected = 0

    for dataset_name in signature["datasets"]:
        if max_ids > 0 and selected >= max_ids:
            break
        dataset_val = get_dataset_eval(config, dataset_name, args.eval_type, predefined_index=False)
        take = min(len(dataset_val), max_ids - selected) if max_ids > 0 else len(dataset_val)
        # Shard the concatenated dataset prefix without padding repeated IDs.
        first_idx = (global_rank - selected) % num_tasks
        sampler_val = range(first_idx, take, num_tasks)
        selected += take
        if not sampler_val:
            continue

        curr_data_loader = torch.utils.data.DataLoader(
                            dataset_val, sampler=sampler_val,
                            batch_size=args.batch_size,
                            num_workers=args.num_workers,
                            pin_memory=device.type == 'cuda',
                            drop_last=False
                        )
        datasets[dataset_name] = curr_data_loader

    print_freq = 1
    header = 'Evaluation: '
    metric_logger = dist.MetricLogger(delimiter="  ")
    perf = {
        'rollout': {'time_total': 0.0, 'step_count': 0, 'mem_total': 0.0, 'mem_peak_overall_mb': 0.0, 'sample_total': 0},
        'time': {'time_total': 0.0, 'step_count': 0, 'mem_total': 0.0, 'mem_peak_overall_mb': 0.0, 'sample_total': 0},
    }
    profile_state = {'done': False, 'seen': 0, 'target': 10}

    if args.eval_type == 'rollout':
        eval_settings = [(f'rollout_{fps}fps', fps) for fps in args.rollout_fps_values]
    elif args.eval_type == 'time':
        eval_settings = [('time', None)]
        secs = [2**i for i in range(args.num_sec_eval)]
    else:
        raise ValueError(f"Unknown eval_type: {args.eval_type}")

    signature_path = os.path.join(args.save_output_dir, '.run_signature.json')
    target_subdirs = [
        os.path.join(args.save_output_dir, dataset_name, subdir)
        for dataset_name in signature["datasets"]
        for subdir, _ in eval_settings
    ]
    can_resume = _prepare_run_signature(signature_path, signature, target_subdirs)
    for dataset_name, curr_data_loader in datasets.items():
        dataset_save_output_dir = os.path.join(args.save_output_dir, dataset_name)
        for idxs, obs_image, gt_image, delta in metric_logger.log_every(curr_data_loader, print_freq, header):
            obs_image = obs_image[:, -num_cond:].to(device)
            gt_image = gt_image.to(device)

            for subdir, rollout_fps in eval_settings:
                output_dir = os.path.join(dataset_save_output_dir, subdir)
                if rollout_fps is not None:
                    stride = _get_rollout_stride(args.input_fps, rollout_fps, delta.shape[1])
                    expected_frames = range(gt_image.shape[1] // stride)
                    if not expected_frames:
                        continue
                else:
                    expected_frames = secs

                idxs_f, obs_f, gt_f, delta_f = idxs.view(-1), obs_image, gt_image, delta
                if can_resume:
                    filtered = _filter_batch_by_existing(output_dir, idxs, obs_image, gt_image, delta, expected_frames)
                    if filtered is None:
                        continue
                    idxs_f, obs_f, gt_f, delta_f = filtered
                if rollout_fps is not None:
                    generate_rollout(
                        args, output_dir, rollout_fps, idxs_f, model_lst, obs_f, gt_f,
                        delta_f, num_cond, device, perf, profile_state=profile_state,
                    )
                else:
                    generate_time(
                        args, output_dir, idxs_f, model_lst, obs_f, gt_f, delta_f,
                        secs, num_cond, device, perf, profile_state=profile_state,
                    )

                p = perf[args.eval_type]
                if p['step_count'] > 0:
                    avg_bt = p['time_total'] / p['step_count']
                    avg_st = p['time_total'] / max(1, p['sample_total'])
                    avg_mem = p['mem_total'] / p['step_count']
                    print(
                        f"[Infer RunningAvg] dataset={dataset_name} mode={args.eval_type} "
                        f"steps={p['step_count']} avg_batch_time={avg_bt:.3f}s "
                        f"avg_sample_time={avg_st:.3f}s avg_peak_mem={avg_mem:.1f}MB "
                        f"overall_peak_mem={p['mem_peak_overall_mb']:.1f}MB"
                    )

    if not can_resume:
        distributed = dist.is_dist_avail_and_initialized()
        if distributed:
            torch.distributed.barrier()
        if not distributed or global_rank == 0:
            _write_run_signature(signature_path, signature)
        if distributed:
            torch.distributed.barrier()


def get_args_parser():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--output_dir", type=str, default=None, help="output directory")
    parser.add_argument("--exp", type=str, default=None, help="experiment name")
    parser.add_argument("--ckp", type=str, default='0100000')
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Full checkpoint file path; if provided, --ckp is ignored")
    parser.add_argument("--eval_min_dist_cat", type=int, default=None, help="Override eval_distance.eval_min_dist_cat for this run")
    parser.add_argument("--eval_max_dist_cat", type=int, default=None, help="Override eval_distance.eval_max_dist_cat for this run")
    parser.add_argument("--eval_len_traj_pred", type=int, default=None, help="Override eval_len_traj_pred for this run")
    parser.add_argument("--num_sec_eval", type=int, default=5)
    parser.add_argument("--input_fps", type=int, default=4)
    parser.add_argument("--datasets", type=str, default=None, help="dataset name")
    parser.add_argument("--num_workers", type=int, default=8, help="num workers")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--eval_type", type=str, default=None, help="type of evaluation has to be either 'time' or 'rollout'")
    # Rollout Evaluation Args
    parser.add_argument("--rollout_fps_values", type=str, default='1,4', help="")
    parser.add_argument("--gt", type=int, default=0, help="set to 1 to produce ground truth evaluation set")
    parser.add_argument("--sampling_method", type=str, default="euler")
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--max_ids", type=int, default=0, help="Max number of sample IDs to generate/process (0 means no limit)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise_source", choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument("--precision", choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument("--no_compile", action='store_true')
    parser.add_argument("--ode_t1", type=float, default=None)
    return parser


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    
    args.rollout_fps_values = [int(fps) for fps in args.rollout_fps_values.split(',')]

    main(args)
