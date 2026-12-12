"""Train UAV-TGS on the aligned Building scene from the public dataset."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(dataset, out):
    if out == dataset or dataset in out.parents:
        raise ValueError("Choose an output directory outside the dataset")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    from tools.thermal_radiometry.rename_colmap_image_extension import clone_with_extension

    scene = dataset / "scenes/Building"
    sparse = scene / "reconstruction/sparse/0"
    for name in ("cameras.bin", "images.bin", "points3D.bin", "points3D.ply"):
        if not (sparse / name).is_file():
            raise FileNotFoundError(sparse / name)
    splits = {}
    for split, count in (("train", 537), ("test", 77)):
        path = dataset / f"protocol/hold8/lists/Building.{split}.txt"
        ids = path.read_text(encoding="utf-8-sig").splitlines()
        if (len(ids) != count or len(set(ids)) != count
                or any(len(key) != 4 or not key.isascii() or not key.isdigit() for key in ids)):
            raise ValueError(f"Unexpected Building {split} list: {path}")
        splits[split] = ids
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError("Building train and test views overlap")
    ids = set(splits["train"] + splits["test"])
    for key in sorted(ids):
        for folder, ext in (("rgb_cfr", ".jpg"), ("thermal_hotiron", ".png")):
            image = scene / "processed" / folder / (key + ext)
            if not image.is_file():
                raise FileNotFoundError(image)
    out.mkdir(parents=True, exist_ok=False)

    # The released COLMAP model names the thermal PNGs. Make an RGB camera
    # lookup with JPG names using the existing geometry-preserving converter.
    rgb_sparse = out / "rgb_scene/sparse/0"
    binding = clone_with_extension(sparse, rgb_sparse, target_extension=".jpg")
    if {row["source_name"] for row in binding["renames"]} != {key + ".png" for key in ids}:
        raise ValueError("The supplied camera names do not match the Building split")
    shutil.copyfile(sparse / "points3D.ply", rgb_sparse / "points3D.ply")
    for split, members in splits.items():
        for ext in ("jpg", "png"):
            (out / f"{split}_{ext}.txt").write_text(
                "".join(f"{key}.{ext}\n" for key in members), encoding="utf-8"
            )


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=REPO, check=True)


def train(dataset, out):
    scene = dataset / "scenes/Building"
    rgb, projected, refit = out / "rgb", out / "projected", out / "refit"
    rgb_source, thermal_source = out / "rgb_scene", scene / "reconstruction"
    commit = "unversioned-source"
    if (REPO / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    def fit(model, source, images, ext, end, *flags):
        run("train.py", "-s", source, "--images", scene / "processed" / images, "-m", model,
            "--train_list", out / f"train_{ext}.txt", "--test_list", out / f"test_{ext}.txt",
            "-r", 1, "--eval", "--data_device", "cpu", "--disable_viewer",
            "--iterations", end, "--save_iterations", end, "--checkpoint_iterations", end,
            "--test_iterations", -1, *flags)

    fit(rgb, rgb_source, "rgb_cfr", "jpg", 30000,
        "--densify_from_iter", 1500, "--densify_until_iter", 10000, "--densification_interval", 300,
        "--densify_grad_threshold", 0.001, "--lambda_dssim", 0.3,
        "--ss_enable", "--ss_source", "colmap_sparse", "--ss_use_aabb", "false",
        "--ss_voxel_size", 1.5, "--ss_nn_dist_thr", 3.5, "--ss_adaptive_nn",
        "--ss_adaptive_alpha", 1.2, "--ss_adaptive_beta", 0.2, "--ss_adaptive_max_scale", 2.0,
        "--ss_drop_small_islands", 10, "--ss_island_radius", 10, "--ss_prune_after_rgb")
    run("tools/build_adaptive_scale_anchor.py", "--scene-name", "Building", "--method", "scsp",
        "--input-model-dir", rgb, "--output-model-dir", projected, "--anchor-iteration", 30000,
        "--sparse-root", rgb_source / "sparse/0", "--code-commit", commit)
    modified = json.loads((projected / "adaptive_scale_manifest.json").read_text())["counts"]["modified_gaussians"]
    anchor, start = rgb / "chkpnt30000.pth", 30000
    if modified:
        sequence = out / "refit_views.json"
        train_list = out / "train_jpg.txt"
        projected_ckpt = projected / "chkpnt30000.pth"
        run("tools/build_fixed_camera_sequence.py", "--camera-names", train_list, "--output", sequence,
            "--seed", 0, "--steps", 5000, "--scene", "Building", "--split-sha256", sha256(train_list),
            "--anchor-sha256", sha256(projected_ckpt))
        fit(refit, rgb_source, "rgb_cfr", "jpg", 35000,
            "--start_checkpoint", projected_ckpt, "--position_lr_max_steps", 30000,
            "--rgb_continuation_anchor_iteration", 30000, "--rgb_continuation_scheduler_horizon", 30000,
            "--rgb_continuation_updates", 5000, "--rgb_continuation_recipe", "appearance_only",
            "--rgb_optimizer_state", "fresh", "--fixed_camera_sequence", sequence,
            "--artifact_save_semantics", "aligned", "--optimizer_step_at_final_iteration")
        anchor, start = refit / "chkpnt35000.pth", 35000

    fit(out / "thermal", thermal_source, "thermal_hotiron", "png", start + 30000,
        "--start_checkpoint", anchor, "--thermal_recipe", "aaai_strict", "--thermal_max_sh_degree", 3,
        "--thermal_optimizer_state", "fresh", "--thermal_freeze_mode", "strict",
        "--thermal_scale_clamp", "off", "--thermal_reset_features", "--temperature_loss_mode", "none",
        "--position_lr_init", 0, "--position_lr_final", 0, "--scaling_lr", 0, "--rotation_lr", 0,
        "--opacity_lr", 0, "--feature_lr", 0.001, "--densify_from_iter", 999999, "--densify_until_iter", 0,
        "--densification_interval", 999999, "--opacity_reset_interval", 999999, "--lambda_dssim", 0.05,
        "--t_struct_grad_w", 0.006, "--t_struct_grad_norm", "true", "--artifact_save_semantics", "aligned")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Release root containing scenes/ and protocol/")
    parser.add_argument("output", type=Path, help="New output directory outside the dataset")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        parser.error("Training requires an NVIDIA GPU and CUDA-enabled PyTorch (see docs/installation.md).")
    dataset, output = args.dataset.resolve(), args.output.resolve()
    print("Preparing the supplied Building cameras and image lists...", flush=True)
    prepare(dataset, output)
    train(dataset, output)
    print(f"Thermal model saved to {output / 'thermal'}")
