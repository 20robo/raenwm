# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Open-loop image-goal planning (Table 2).

Run from the project root, for example:
    python planning_eval.py --datasets sacson,recon,scand --traj_sampler line \
        --checkpoint_path models/raenwm_b.pth.tar --one_per_traj --subset_items 8
"""

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
import warnings
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.utils as vutils
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import Subset
from evo.core.trajectory import PoseTrajectory3D
from evo.core import sync, metrics
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.core.metrics import PoseRelation

sys.path.append(str(Path(__file__).resolve().parent / "RAE" / "src"))
from RAE.src.utils.model_utils import instantiate_from_config
from RAE.src.utils.train_utils import parse_configs
from RAE.src.stage2.transport.transport import Transport, ModelType, PathType, WeightType, Sampler
from datasets import TrajectoryEvalDataset
from misc import (
    calculate_delta_yaw, get_action_torch, log_viz_single, normalize_data,
    save_planning_pred, transform, unnormalize_data,
)
from models import CDiT_models

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def read_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


data_config = read_yaml("config/data_config.yaml")
data_hyperparams = read_yaml("config/data_hyperparams_plan.yaml")
ACTION_STATS_TORCH = {k: torch.tensor(v) for k, v in data_config["action_stats"].items()}


# Recommended line settings from paired checks. Only model conditioning
# changes with the frame. All candidate paths are scored in the start frame.
ACTION_FRAMES = {"sacson": "start", "recon": "body", "scand": "start"}


def action_frame_for(args, name):
    return args.action_frame or ACTION_FRAMES[name]


def load_planning_weights(model, path):
    """Load all parameters, including the fixed Fourier features used by the checkpoint."""
    # The release contains training arguments, optimizer state and both sets of weights.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(checkpoint, Mapping) or not checkpoint:
        raise ValueError(f"Invalid checkpoint at {path}")
    if "ema" in checkpoint:
        source = "ema"
        state = checkpoint[source]
    elif "model" in checkpoint:
        source = "model"
        warnings.warn(f"No EMA in {path}. Loading model weights.", stacklevel=2)
        state = checkpoint[source]
    else:
        source = "state_dict"
        state = checkpoint
    if not isinstance(state, Mapping) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"Missing or invalid {source} weights at {path}")

    def unwrapped(key):
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        return key

    weights = {unwrapped(key): v for key, v in state.items()}
    if len(weights) != len(state):
        raise ValueError(f"Duplicate parameter names after stripping wrapper prefixes in {path}")
    model.load_state_dict(weights, strict=True)
    return {
        "source": source, "keys": len(weights), "train_steps": checkpoint.get("train_steps"),
        "training_config_path": getattr(checkpoint.get("args"), "config", None),
    }


def make_generator(device, seed, *parts):
    """Derive separate per-window proposal and rollout streams, independent of rank/order."""
    key = repr((seed, *parts)).encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return torch.Generator(device=device).manual_seed(value)


def wrap_yaw(yaw):
    return (yaw + math.pi).remainder(2 * math.pi) - math.pi


def heading_changes(xy):
    """Hold the last known heading while stationary and take the shortest signed turn."""
    steps = torch.arange(1, xy.size(1) + 1, device=xy.device)
    moving = xy.norm(dim=-1) >= 1e-6
    last_move = torch.where(moving, steps, 0).cummax(dim=1).values
    headings = F.pad(torch.atan2(xy[..., 1], xy[..., 0]), (1, 0))
    return wrap_yaw(headings.gather(1, last_move).diff(dim=1, prepend=headings[:, :1]))


def curve_deltas(xy_norm, terminal_bias, stats, *, legacy=False):
    """Use start-frame XY displacements for both the curve and line samplers."""
    xy = unnormalize_data(xy_norm, stats)
    if legacy:
        turns = calculate_delta_yaw(xy).squeeze(-1)
    else:
        turns = heading_changes(xy)
    turns[:, -1] += math.pi * terminal_bias
    if not legacy:
        turns = wrap_yaw(turns)
    return torch.cat((xy_norm, turns.unsqueeze(-1)), dim=-1)


def rollout_actions(start_deltas, stride, stats, *, legacy=False):
    """Express each chunk in the body frame of the most recent observation.

    Raw CEM increments share a single start frame. Sum them there, then rotate
    once by the negative heading *before* each chunk. The world model was
    trained on such local displacements. Evaluation still uses the original XY.
    """
    if stride <= 0 or not start_deltas.size(1) or start_deltas.size(1) % stride:
        raise ValueError("rollout_stride must positively divide the trajectory length")
    chunks = start_deltas.unflatten(1, (-1, stride))
    if legacy:
        return chunks.sum(2)
    xy = unnormalize_data(chunks[..., :2], stats).sum(2)
    turns = chunks[..., 2].sum(2)
    previous = F.pad(turns.cumsum(1)[:, :-1], (1, 0))
    c, s = previous.cos(), previous.sin()
    x, y = xy.unbind(-1)
    local_xy = torch.stack((c * x + s * y, -s * x + c * y), dim=-1)
    return torch.cat((normalize_data(local_xy, stats), wrap_yaw(turns).unsqueeze(-1)), dim=-1)


def dino_distance(pred, goal):
    """Mean of patchwise cosine distances. The batch axis can broadcast."""
    pred = F.normalize(pred.float(), dim=1)
    goal = F.normalize(goal.float(), dim=1)
    return (1.0 - (pred * goal).sum(dim=1)).mean(dim=(1, 2))


class _NavigationIndex(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("navigation_eval.pkl must contain plain window tuples")


class _PlanningDataset(TrajectoryEvalDataset):
    def _load_index(self, predefined_index):
        # No cache writes from evaluation workers. The training/rollout indices
        # contain extra information that is not used for goal-image planning.
        if predefined_index is not None:
            with open(predefined_index, "rb") as f:
                self.index_to_data = _NavigationIndex(f).load()
        else:
            self.index_to_data, _ = self._build_index()


def select_windows(index, count, seed, offset=0, one_per_traj=False):
    """Return positions in the original index, even when shuffled or sharded."""
    if count < 0 or offset < 0:
        raise ValueError("subset_items and subset_offset must be non-negative")
    ids = list(range(len(index)))
    if count or offset or one_per_traj:
        random.Random(seed).shuffle(ids)
    if one_per_traj:
        selected = {}
        for i in ids:
            selected.setdefault(index[i][0], i)
        ids = list(selected.values())
    if offset >= len(ids) or (count and offset + count > len(ids)):
        raise ValueError(f"Requested {count} items at offset {offset} from {len(ids)} windows")
    return ids[offset:offset + count] if count else ids[offset:]


def _validate(dataset, ids, train_file):
    test = set(dataset.traj_names)
    train = set(train_file.read_text().splitlines()) if train_file else set()
    seen = set()
    lengths = {}
    for i in ids:
        name, t, lo, hi = dataset.index_to_data[i]
        label = f"{dataset.dataset_name} window {i} ({name}, {t})"
        if name not in test or name in train:
            raise ValueError(f"{label} outside the held-out test split")
        if lo != hi or lo != dataset.len_traj_pred or t < dataset.context_size - 1:
            raise ValueError(f"{label} incompatible context or goal offset")
        if (name, t) in seen:
            raise ValueError(f"{label} duplicate window")
        seen.add((name, t))
        if name not in lengths:
            log = dataset._get_trajectory(name)
            lengths[name] = min(len(log["position"]), len(log["yaw"]))
        if t + lo >= lengths[name]:
            raise ValueError(f"{label} goal is past the end of the pose log")
        for k in (*range(t - dataset.context_size + 1, t + 1), t + lo):
            image = Path(dataset.data_folder) / name / f"{k}.jpg"
            if not image.is_file():
                raise FileNotFoundError(f"{label} missing {image}")


def get_dataset_eval(config, dataset_name, *, index_source="split", index_root=None,
                     subset_items=8, subset_seed=42, subset_offset=0, one_per_traj=False):
    paths = config["eval_datasets"][dataset_name]
    split = Path(paths["test"])
    if index_source == "split":
        if index_root:
            raise ValueError("--index_root requires --index_source nwm")
        source = split / "traj_names.txt"
    elif index_source == "nwm":
        nav_dir = Path(index_root) / dataset_name / "test" if index_root else split
        source = nav_dir / "navigation_eval.pkl"
    else:
        raise ValueError(f"Unknown index source: {index_source}")
    if not source.is_file():
        raise FileNotFoundError(f"Missing planning index: {source}")
    dataset = _PlanningDataset(
        data_folder=paths["data_folder"], data_split_folder=str(split), dataset_name=dataset_name,
        image_size=config["image_size"], min_dist_cat=config["trajectory_eval_distance"]["min_dist_cat"],
        max_dist_cat=config["trajectory_eval_distance"]["max_dist_cat"],
        len_traj_pred=config["trajectory_eval_len_traj_pred"], traj_stride=config["traj_stride"],
        context_size=config["trajectory_eval_context_size"], normalize=config["normalize"],
        transform=transform, predefined_index=source if index_source == "nwm" else None,
        traj_names="traj_names.txt",
    )
    index = dataset.index_to_data
    train = config["datasets"][dataset_name].get("train")
    train_file = Path(train) / "traj_names.txt" if train else None
    ids = select_windows(index, subset_items, subset_seed, subset_offset, one_per_traj)
    _validate(dataset, ids, train_file)
    subset = Subset(dataset, ids)
    subset.manifest = {
        "index_source": index_source, "index_path": str(source), "index_size": len(index),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "windows_sha256": hashlib.sha256(json.dumps([index[i] for i in ids]).encode()).hexdigest(),
        "ids": ids,
    }
    return subset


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
        text = "GT Goal" if idx == 0 else f"Rank: {idx}  Loss: {loss:.3f}"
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


def resolve_config(args):
    config = read_yaml("config/eval_config.yaml")
    config.update(read_yaml(args.exp))
    args.score_type = args.score_type or config.get("planning_score_type", "dino")
    transport = config.get("transport", {})
    if args.num_steps is None:
        args.num_steps = int(transport.get("num_steps", 50))
    if args.score_type not in {"dino", "lpips"}:
        raise ValueError("Unsupported score type")
    if args.num_steps < 2 or min(args.batch_size, args.num_repeat_eval, args.opt_steps) < 1:
        raise ValueError("Use at least 2 ODE grid points and positive batch, repeat and CEM counts")
    if not 1 <= args.topk <= args.num_samples:
        raise ValueError("Require 1 <= topk <= num_samples")
    if args.candidate_batch_size < 0 or args.num_workers < 0:
        raise ValueError("candidate_batch_size and num_workers must be non-negative")
    if args.rollout_stride <= 0 or config["trajectory_eval_len_traj_pred"] % args.rollout_stride:
        raise ValueError("rollout_stride must positively divide the planning horizon")
    if not config["normalize"]:
        raise ValueError("Table 2 requires waypoint-normalized actions")
    if not config["trajectory_eval_context_size"] == config["eval_context_size"] == config["context_size"]:
        raise ValueError("Planning, evaluation and model context sizes must match")
    config["planning_score_type"] = args.score_type
    config["planning_traj_sampler"] = args.traj_sampler
    config.setdefault("transport", {})["num_steps"] = args.num_steps
    return config


def checkpoint_path(args, config):
    path = args.checkpoint_path or config.get("checkpoint_path")
    if path:
        return path
    name = config.get("checkpoint_name") or args.ckp
    return str(Path(config["results_dir"]) / config["run_name"] / "checkpoints" / f"{name}.pth.tar")


def make_sampler(config, shift_dim, num_steps):
    tp = config.get("transport", {})
    shift = math.sqrt(shift_dim / float(tp.get("time_dist_shift_base", 4096)))
    if tp.get("time_dist_shift") is not None:
        shift = float(tp["time_dist_shift"])
    if tp.get("time_dist_shift_disable", False):
        shift = 1.0
    transport = Transport(
        model_type=ModelType[str(tp.get("model_type", "velocity")).upper()],
        path_type=PathType[str(tp.get("path_type", "linear")).upper()],
        loss_type=WeightType[str(tp.get("loss_type", "velocity")).upper()],
        time_dist_type=str(tp.get("time_dist_type", "uniform")),
        time_dist_shift=shift, train_eps=1e-3, sample_eps=1e-3,
    )
    return Sampler(transport).sample_ode(
        sampling_method=tp.get("sampling_method", "euler"), num_steps=num_steps,
        atol=1e-6, rtol=1e-3, reverse=False,
    )


def load_datasets(config, args):
    names = [name.strip() for name in args.datasets.split(",")]
    if len(names) != len(set(names)) or not set(names).issubset(config["eval_datasets"]):
        raise ValueError(f"Expected unique dataset names from {list(config['eval_datasets'])}")
    return {
        name: get_dataset_eval(
            config, name, index_source=args.index_source, index_root=args.index_root,
            subset_items=args.subset_items, subset_seed=args.subset_seed,
            subset_offset=args.subset_offset, one_per_traj=args.one_per_traj,
        )
        for name in names
    }


class WM_Planning_Evaluator:
    def __init__(self, args):
        self.args = args
        config = self.config = resolve_config(args)
        self.horizon = config["trajectory_eval_len_traj_pred"]
        self.prior_mix = args.prior_mix
        self.prior_beta = args.prior_beta
        self.backtrack_allow = args.backtrack_allow
        self.datasets = load_datasets(config, args)

        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stats = {k: v.to(self.device) for k, v in ACTION_STATS_TORCH.items()}
        self.needs_pixels = args.plot or args.save_preds
        self.loss_fn = None
        if args.score_type == "lpips":
            import lpips
            self.loss_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        rae_config, *_ = parse_configs(config["config_path"])
        encoder_only = args.score_type == "dino" and not self.needs_pixels
        if encoder_only:
            rae_config.params.pretrained_decoder_path = None
        self.rae = instantiate_from_config(rae_config)
        if encoder_only:
            self.rae.decoder = None
        self.rae = self.rae.to(self.device).eval()
        latent_size = config["image_size"] // self.rae.encoder_patch_size
        self.latent_shape = (self.rae.latent_dim, latent_size, latent_size)
        self.sample_fn = make_sampler(config, math.prod(self.latent_shape), args.num_steps)
        model = CDiT_models[config["model"]](
            context_size=config["eval_context_size"], input_size=latent_size,
            in_channels=self.rae.latent_dim,
            head_width=config.get("head_width", self.rae.latent_dim),
            head_depth=int(config.get("head_depth", 2)),
            head_num_heads=int(config.get("head_num_heads", 16)),
            learn_sigma=bool(config.get("learn_sigma", False)),
        )
        path = checkpoint_path(args, config)
        self.checkpoint = {"path": path, **load_planning_weights(model, path)}
        model.eval().to(self.device)
        self.model = torch.compile(model) if args.compile else model
        self._prepare_output()

    def _prepare_output(self):
        args = self.args
        # The released shell script passes the same tag on every invocation.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        tag = [f"{args.run_tag}_{timestamp}" if args.run_tag else timestamp]
        if self.world > 1:
            dist.broadcast_object_list(tag, src=0)
        self.eval_name = (
            f"{args.score_type}_CEM_N{args.num_samples}_K{args.topk}_RS{args.rollout_stride}"
            f"_rep{args.num_repeat_eval}_OPT{args.opt_steps}"
        )
        self.run_name = f"{args.traj_sampler}_{self.eval_name}_{tag[0]}"
        self.output_dir = Path(args.output_dir) / Path(args.exp).stem / self.run_name
        # Other ranks must see setup failures before they write plots or start inference.
        error = [None]
        if self.rank == 0:
            try:
                self._write_run_metadata()
            except Exception as exc:
                if self.world == 1:
                    raise
                error[0] = f"{type(exc).__name__}: {exc}"
        if self.world > 1:
            dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(f"Unable to initialize planning output: {error[0]}")

    def _write_run_metadata(self):
        args = self.args
        frames = {name: action_frame_for(args, name) for name in self.datasets}
        for name, dataset in self.datasets.items():
            count = len(dataset)
            source = dataset.manifest["index_source"]
            total = dataset.manifest["index_size"]
            print(f"{name} uses {args.traj_sampler} with {frames[name]} actions on "
                  f"{count} of {total} windows from {source}", flush=True)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.checkpoint["sha256"] = file_sha256(self.checkpoint["path"])
        print(f"Loaded {self.checkpoint}. Saving to {self.output_dir}")
        (self.output_dir / "traj_sampler.txt").write_text(args.traj_sampler)
        write_json(self.output_dir / "run_meta.json", {
            "args": vars(args), "cmd": sys.argv, "checkpoint": self.checkpoint,
            "world_size": self.world, "torch": torch.__version__,
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(self.device),
            "action_frames": frames, "proposals": data_hyperparams,
            "datasets": {name: ds.manifest for name, ds in self.datasets.items()},
        })
        with open(self.output_dir / "config_used.yaml", "w") as f:
            yaml.safe_dump(self.config, f, sort_keys=False)

    def init_mu_sigma(self, dataset_name):
        params = data_hyperparams[dataset_name]
        shape = (3, 3) if self.args.traj_sampler == "curve" else (3,)
        return (torch.tensor(params["mu"], device=self.device).expand(shape),
                torch.tensor(params["var_scale"], device=self.device).expand(shape))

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

    def decode_latent_to_img(self, latents, target_h, target_w):
        if not latents.isfinite().all():
            raise FloatingPointError("Non-finite latent before decoding")
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.bfloat16):
            samples = self.rae.decode(latents).float()
        if samples.shape[-2:] != (target_h, target_w):
            samples = F.interpolate(
                samples,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            )
        if not samples.isfinite().all():
            raise FloatingPointError("Non-finite decoded image")
        samples = torch.clamp(samples, 0.0, 1.0)
        return samples * 2.0 - 1.0

    def candidate_deltas(self, controls, *, legacy):
        """Construct predicted displacements in the start frame for evaluation."""
        if self.args.traj_sampler == "curve":
            xy = F.interpolate(
                controls[..., :2].transpose(1, 2), size=self.horizon, mode="linear", align_corners=True,
            ).transpose(1, 2)
            bias = controls[:, -1, 2]
        else:
            xy = controls[:, None, :2].expand(-1, self.horizon, -1)
            bias = controls[:, 2]
        if self.prior_mix:
            xy = (1 - self.prior_mix) * xy + self.prior_mix * self.apply_motion_prior(xy)
        return curve_deltas(xy, bias, self.stats, legacy=legacy)

    def rollout(self, context, actions, key, first=0, total=None):
        """Roll out one window. Reuse the encoded history across candidates."""
        args = self.args
        batch = actions.shape[0]
        current = context.expand(batch, -1, -1, -1, -1)
        rel_t = torch.full((batch,), args.rollout_stride / 128.0, device=self.device)
        for step, action in enumerate(actions.unbind(dim=1)):
            generator = make_generator(self.device, args.seed, *key, step)
            # Draw the same bank for each chunk. Changing the chunk size never
            # changes which random draw is associated with a candidate.
            noise = torch.randn(total or batch, *self.latent_shape, device=self.device, generator=generator)
            z = noise[first:first + batch]
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.bfloat16):
                prediction = self.sample_fn(
                    z, self.model, y=action, x_cond=current, rel_t=rel_t,
                )[-1].clone()
            if step + 1 < actions.size(1):
                current = torch.cat((current[:, 1:], prediction.unsqueeze(1)), dim=1)
        return prediction

    def score(self, prediction, goal_latent, goal_image):
        if self.args.score_type == "dino":
            return dino_distance(prediction, goal_latent)
        decoded = self.decode_latent_to_img(prediction, *goal_image.shape[-2:])
        return self.loss_fn(decoded, goal_image.expand_as(decoded)).flatten()

    def evaluate_candidates(self, context, actions, goal_latent, goal_image, key):
        args = self.args
        n = actions.size(0)
        chunk = args.candidate_batch_size or n
        scores = []
        preview = []
        for repeat in range(args.num_repeat_eval):
            losses = []
            for first in range(0, n, chunk):
                pred = self.rollout(context, actions[first:first + chunk], (*key, repeat), first, n)
                losses.append(self.score(pred, goal_latent, goal_image))
                if args.plot and repeat == 0:
                    preview.append(pred.cpu())
            scores.append(torch.cat(losses))
        loss = torch.stack(scores).mean(0)
        if not loss.isfinite().all():
            raise FloatingPointError(f"Non-finite candidate score for {key}")
        return loss, torch.cat(preview) if preview else None

    @torch.no_grad()
    def plan(self, dataset_name, window, obs, goal, *, trace=None):
        """Plan from the history and goal images only. No future poses enter CEM."""
        args = self.args
        key = (dataset_name, *window)
        # Keep the goal encoder batch fixed at one, even on a partial loader batch.
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.bfloat16):
            context = self.rae.encode(obs * 0.5 + 0.5).unsqueeze(0)
            goal_latent = self.rae.encode(goal * 0.5 + 0.5)
        mu, sigma = self.init_mu_sigma(dataset_name)
        legacy = action_frame_for(args, dataset_name) == "start"
        # The released line planner draws proposals on CPU, curve draws on GPU.
        proposal_device = "cpu" if args.traj_sampler == "line" else self.device
        plots = []
        for iteration in range(args.opt_steps):
            g = make_generator(proposal_device, args.seed, *key, "proposals", iteration)
            draws = torch.randn(args.num_samples, *mu.shape, generator=g, device=proposal_device).to(self.device)
            samples = mu + sigma * draws
            deltas = self.candidate_deltas(samples, legacy=legacy)
            actions = rollout_actions(deltas, args.rollout_stride, self.stats, legacy=legacy)
            loss, preview = self.evaluate_candidates(
                context, actions, goal_latent, goal, (*key, "rollout", iteration),
            )
            order = loss.argsort(stable=True)
            elite = samples[order[:args.topk]]
            mu = elite.mean(dim=0)
            if trace is not None:
                trace.append({
                    "controls": samples.tolist(), "scores": loss.tolist(),
                    "elite_indices": order[:args.topk].tolist(), "elite_mean": mu.tolist(),
                })
            if iteration + 1 < args.opt_steps:
                sigma = elite.std(dim=0, unbiased=args.topk > 1).clamp_min(1e-4)
            if preview is not None:
                ids = order[:args.plot_topn] if args.plot_topn > 0 else order
                chunk = args.candidate_batch_size or len(ids)
                images = torch.cat([
                    self.decode_latent_to_img(preview[group].to(self.device), *goal.shape[-2:]).cpu()
                    for group in ids.cpu().split(chunk)
                ])
                plots.append((images, deltas[ids].cpu(), loss[ids].cpu()))

        # Match the release's elite mean. With topk=1 this is the best candidate.
        selected = self.candidate_deltas(mu.unsqueeze(0), legacy=legacy)
        final = None
        if self.needs_pixels:
            actions = rollout_actions(selected, args.rollout_stride, self.stats, legacy=legacy)
            latent = self.rollout(context, actions, (*key, "visualization"))
            image = self.decode_latent_to_img(latent, *goal.shape[-2:])
            final = (image, self.score(latent, goal_latent, goal))
        return selected, loss[order[0]].item(), plots, final

    def save_visuals(self, dataset_name, directory, idx, obs, goal, gt, deltas, plots, final):
        if not self.needs_pixels:
            return
        directory.mkdir(parents=True, exist_ok=True)
        preds, final_loss = final
        idxs = torch.tensor([idx])
        if self.args.save_preds:
            save_planning_pred(directory, 1, idxs, obs[None].cpu(), goal[None].cpu(),
                               preds.cpu(), deltas.cpu(), final_loss.cpu(), gt[None].clone())
        if self.args.plot:
            folder = directory / "plots"
            folder.mkdir(exist_ok=True)
            plot_batch_final(obs[-1:], preds, goal, idxs, final_loss, folder / f"FINAL_{idx}.png")
            for i, (images, candidates, losses) in enumerate(plots):
                plot_images_with_losses(
                    torch.cat((goal.cpu(), images)), F.pad(losses, (1, 0)), folder / f"idx{idx}_iter{i}.png",
                )
                log_viz_single(
                    dataset_name, obs, goal[0], images, candidates, losses, torch.tensor([0]),
                    gt, ACTION_STATS_TORCH, plan_iter=i, output_dir=folder / f"idx{idx}_iter{i}_trajs.png",
                )
                plt.close()

    @staticmethod
    def actions_to_traj(actions):
        # NWM's Table 2 metric uses a constant orientation for both paths.
        # Passing the predicted yaws to evo instead changes translational RPE.
        xy = actions.detach().to(device="cpu", dtype=torch.float64).numpy()
        return PoseTrajectory3D(
            positions_xyz=np.pad(xy, ((0, 0), (0, 1))),
            orientations_quat_wxyz=np.tile([1., 0., 0., 0.], (len(xy), 1)),
            timestamps=np.arange(len(xy), dtype=np.float64),
        )

    @staticmethod
    def eval_metrics(traj_ref, traj_pred):
        traj_ref, traj_pred = sync.associate_trajectories(traj_ref, traj_pred)
        options = dict(est_name="traj", pose_relation=PoseRelation.translation_part,
                       align=False, correct_scale=False)
        ate = main_ape.ape(traj_ref, traj_pred, **options).stats["rmse"]
        rpe = main_rpe.rpe(
            traj_ref, traj_pred, delta=1.0, delta_unit=metrics.Unit.frames, rel_delta_tol=0.1, **options,
        ).stats["rmse"]
        return ate, rpe

    def _evaluate_dataset(self, name):
        dataset = self.datasets[name]
        # No padding. A rank may have no local items, but still joins the gather.
        loader = torch.utils.data.DataLoader(
            dataset, sampler=range(self.rank, len(dataset), self.world),
            batch_size=self.args.batch_size, num_workers=self.args.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        records = []
        directory = self.output_dir / name / self.eval_name
        for idxs, obs_images, goals, actions, goal_poses in loader:
            for idx, obs, goal, gt, goal_pose in zip(idxs.flatten().tolist(), obs_images, goals, actions, goal_poses):
                idx = int(idx)
                window = dataset.dataset.index_to_data[idx]
                input_hash = hashlib.sha256(obs.contiguous().numpy())
                input_hash.update(goal.contiguous().numpy())
                obs, goal = obs.to(self.device), goal.to(self.device)
                t0 = time.perf_counter()
                trace = [] if self.args.save_candidates else None
                deltas, best_loss, plots, final = self.plan(name, window, obs, goal, trace=trace)
                pred = get_action_torch(deltas[..., :2], self.stats)[0].cpu()
                yaw = deltas[0, :, 2].sum().cpu()
                elapsed = time.perf_counter() - t0
                ate, rpe = self.eval_metrics(self.actions_to_traj(gt[:, :2]), self.actions_to_traj(pred))
                records.append({
                    "id": idx, "window": list(window), "input_sha256": input_hash.hexdigest(),
                    "best_candidate_loss": best_loss,
                    "ate": float(ate), "rpe_trans": float(rpe),
                    "pos_diff_norm": (pred[-1] - goal_pose[0, :2]).norm().item(),
                    "yaw_diff_norm": wrap_yaw(yaw - goal_pose[0, 2]).abs().item(),
                    "pred_xy": pred.tolist(), "gt_xy": gt[:, :2].tolist(), "seconds": elapsed,
                })
                if trace is not None:
                    records[-1]["cem"] = trace
                self.save_visuals(name, directory, idx, obs, goal, gt, deltas, plots, final)
                print(f"[rank {self.rank}] {name} id={idx} ATE={ate:.4f} RPE={rpe:.4f} {elapsed:.2f}s", flush=True)
        return records

    @torch.no_grad()
    def evaluate(self):
        for name, dataset in self.datasets.items():
            t0 = time.perf_counter()
            records = self._evaluate_dataset(name)
            if self.world > 1:
                gathered = [None] * self.world if self.rank == 0 else None
                dist.gather_object(records, gathered, dst=0)
                if self.rank != 0:
                    continue
                records = [r for part in gathered for r in part]
            by_id = {r["id"]: r for r in records}
            if len(records) != len(dataset) or set(by_id) != set(dataset.indices):
                raise RuntimeError(f"{name}: duplicate or missing evaluation records")
            records = [by_id[i] for i in dataset.indices]
            stats = {
                f"{name}_{metric}": float(np.mean([r[metric] for r in records]))
                for metric in ("ate", "rpe_trans", "pos_diff_norm", "yaw_diff_norm")
            }
            stats.update(count=len(records), total_time=time.perf_counter() - t0)
            write_json(self.output_dir / f"{name}_windows.json", records)
            write_json(self.output_dir / f"{name}_{self.run_name}.json", stats)
            print(stats, flush=True)


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default="config/raenwm.yaml")
    parser.add_argument("--ckp", default="0100000")
    parser.add_argument("--checkpoint_path", help="Full checkpoint path, overriding --ckp")
    parser.add_argument("--datasets", required=True, help="Comma-separated dataset names")
    parser.add_argument("--output_dir", default="results_plan")
    parser.add_argument("--run_tag", default="", help="Optional label before the timestamp")
    parser.add_argument("--check_only", action="store_true", help="Check windows without loading weights or CUDA")
    parser.add_argument("--save_preds", action="store_true", help="Save decoded predictions and actions")
    parser.add_argument("--save_candidates", action="store_true",
                        help="Save each iteration's controls, scores and elite indices for offline analysis")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot_topn", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=1, help="DataLoader windows per batch")
    parser.add_argument("--candidate_batch_size", type=int, default=0,
                        help="Parallel candidates per rollout. 0 processes all candidates at once.")
    parser.add_argument("--index_source", choices=["split", "nwm"], default="split",
                        help="Use navigation_eval.pkl or the repository's test list")
    parser.add_argument("--index_root", help="External data_splits root containing DATASET/test/navigation_eval.pkl")
    parser.add_argument("--subset_items", type=int, default=8, help="Windows per dataset (default 8, 0 for all)")
    parser.add_argument("--subset_seed", type=int, default=42, help="Window selection seed")
    parser.add_argument("--subset_offset", type=int, default=0, help="Skip this many shuffled windows")
    parser.add_argument("--one_per_traj", action="store_true", help="Keep the first shuffled window per clip")
    parser.add_argument("--seed", type=int, default=0, help="CEM proposal and world-model noise seed")
    frame = parser.add_mutually_exclusive_group()
    frame.add_argument("--legacy_action_frame", dest="action_frame", action="store_const", const="start",
                       help="Override all datasets with start-frame actions")
    frame.add_argument("--body_action_frame", dest="action_frame", action="store_const", const="body",
                       help="Override all datasets with robot-relative actions")
    parser.add_argument("--compile", action="store_true", help="Opt into torch.compile for longer jobs")
    parser.add_argument("--num_steps", type=int, help="Number of ODE grid points, defaults to the YAML value")
    parser.add_argument("--num_samples", type=int, default=120)
    parser.add_argument("--rollout_stride", type=int, default=1)
    parser.add_argument("--topk", type=int, default=3, help="Average this many elite controls (1 selects the best)")
    parser.add_argument("--opt_steps", type=int, default=1, help="CEM iterations")
    parser.add_argument("--num_repeat_eval", type=int, default=1, help="Number of stochastic repeats per proposal")
    parser.add_argument("--prior_mix", type=float, default=0.0)
    parser.add_argument("--backtrack_allow", type=float, default=0.0)
    parser.add_argument("--prior_beta", type=float, default=0.8)
    parser.add_argument("--traj_sampler", choices=["curve", "line"], default="line",
                        help="CEM sampler (default line, use curve for the original SACSoN example)")
    parser.add_argument("--score_type", choices=["dino", "lpips"])
    return parser


def main():
    args = get_args_parser().parse_args()
    if args.subset_items:
        print(f"Planning subset: {args.subset_items} windows per dataset (pass --subset_items 0 for all).")
    if args.check_only:
        datasets = load_datasets(resolve_config(args), args)
        for name, dataset in datasets.items():
            manifest = dataset.manifest.copy()
            manifest["sampler"] = args.traj_sampler
            manifest["action_frame"] = action_frame_for(args, name)
            if len(dataset) > 30:
                manifest.pop("ids")
            print(name, "checked", len(dataset), "windows", json.dumps(manifest))
        return
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        local_device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(local_device)
        dist.init_process_group(backend="nccl", device_id=local_device)
    try:
        WM_Planning_Evaluator(args).evaluate()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
