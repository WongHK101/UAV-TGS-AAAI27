"""Release quick-start wiring, without a full Building training run."""

import json
from types import SimpleNamespace

import pytest

from examples import train_building as example


@pytest.mark.parametrize("changed", [0, 2])
def test_training_selects_the_correct_thermal_anchor(tmp_path, monkeypatch, changed):
    root, out = tmp_path / "release", tmp_path / "run"
    out.mkdir()
    (out / "train_jpg.txt").write_text("0002.jpg\n0003.jpg\n")
    fits = {}
    real_run = example.run

    def run(tool, *argv):
        def option(name):
            return argv[argv.index(name) + 1]

        if tool == "tools/build_adaptive_scale_anchor.py":
            assert option("--method") == "scsp"
            assert option("--sparse-root") == out / "rgb_scene/sparse/0"
            projected = option("--output-model-dir")
            projected.mkdir()
            (projected / "adaptive_scale_manifest.json").write_text(json.dumps(
                {"counts": {"modified_gaussians": changed}}))
            (projected / "chkpnt30000.pth").write_bytes(b"projected")
        elif tool == "tools/build_fixed_camera_sequence.py":
            real_run(tool, *argv)  # Real CPU sequence builder and split/anchor hashes
        else:
            assert tool == "train.py"
            fits[option("-m").name] = argv
            if option("-m").name == "rgb":
                assert "--ss_enable" in argv and "--ss_prune_after_rgb" in argv
                assert option("--images") == root / "scenes/Building/processed/rgb_cfr"
            elif option("-m").name == "refit":
                assert option("--rgb_continuation_recipe") == "appearance_only"
                assert option("--fixed_camera_sequence").is_file()
            else:
                anchor = "refit/chkpnt35000.pth" if changed else "rgb/chkpnt30000.pth"
                assert option("--start_checkpoint") == out / anchor
                assert option("--iterations") == (65000 if changed else 60000)
                assert option("--thermal_freeze_mode") == "strict"
                assert option("--thermal_max_sh_degree") == 3
                assert option("--images") == root / "scenes/Building/processed/thermal_hotiron"
                assert option("--train_list") == out / "train_png.txt"

    monkeypatch.setattr(example, "run", run)
    example.train(root, out)
    assert list(fits) == (["rgb", "refit", "thermal"] if changed else ["rgb", "thermal"])


def test_input_and_existing_outputs_are_protected(tmp_path):
    with pytest.raises(ValueError, match="outside the dataset"):
        example.prepare(tmp_path, tmp_path / "scenes/Building")
    with pytest.raises(FileExistsError, match="new output directory"):
        example.prepare(tmp_path / "release", tmp_path)


def test_render_only_writes_eight_new_views(tmp_path, monkeypatch):
    import torch
    import novel_view_metrics as novel

    camera = SimpleNamespace(world_view_transform=torch.eye(4), image_width=12,
                             image_height=8, FoVy=1.0, FoVx=1.0, znear=0.1, zfar=100.0)
    scene = SimpleNamespace(getTestCameras=lambda: [camera], cameras_extent=1.0)
    centers = []

    def rasterize(cam, *args, **kwargs):
        centers.append(tuple(cam.camera_center.tolist()))
        return {"render": torch.zeros(3, cam.image_height, cam.image_width)}

    monkeypatch.setattr(novel, "render", rasterize)
    args = (scene, None, None, torch.device("cpu"), 0, 8, tmp_path)
    novel._render_mode_orbit(*args, images_only=True)
    assert len(centers) == len(set(centers)) == 8  # One render per new pose
    assert (0., 0., 0.) not in centers
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{i:04d}.png" for i in range(8)]
    with pytest.raises(FileExistsError):
        novel._render_mode_orbit(*args, images_only=True)
