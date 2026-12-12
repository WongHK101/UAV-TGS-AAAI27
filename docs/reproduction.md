# Reproduce the AAAI-27 results

The full method reported in the paper is `scsp_refit_f3` at native resolution. The [training wrapper](../tools/aaai27_hold8/run_native_internal_scene.sh) and the [evaluation wrapper](../tools/aaai27_hold8/evaluate_native_internal_method.sh) set the resolution for their respective stages. The generic raw-pair and fusion pipeline does not select this recipe.

## Prepared inputs

For a first training run, use the [Building example](../README.md#quick-start) directly with the downloaded data. The paper launchers below expect a prepared workspace with split-bound references and evaluation inputs, not just a raw image directory. Set `UAV_TGS_ROOT` to the workspace root; set `UAV_TGS_CODE_ROOT` to your checkout and `UAV_TGS_PYTHON` to the interpreter from the [installation guide](installation.md).

The [Hold-8 protocol](../protocols/aaai27_hold8_v2.md) records the scene names, pair ordering, train/test counts and metric definitions. Images and prepared assets are not included in a source checkout. The table shows the paths the launchers read for **Building**. For another scene, use its exact name and decode path from the [training script](../tools/aaai27_hold8/run_phase1_internal_scene.sh).

| Input | Path relative to `$UAV_TGS_ROOT` |
| --- | --- |
| Standardized RGB observations | `datasets/cfr_fit_v1/Building/rgb/` or `benchmarks/aaai27_cfr_fit_v1_20260719/Building/rgb/` (the latter takes precedence) |
| Decoded apparent temperatures | `derived/thermal_radiometry/aaai_second_review_v1/Building/temperature_c/Building/` |
| Scene split and camera lists | `derived/thermal_radiometry/aaai27_hold8_v2/Building/binding/` (manifests and the explicit RGB and thermal lists) |
| Collection manifest for evaluation | `derived/thermal_radiometry/aaai27_hold8_v2/splits/hold8/collection_manifest.json` |
| Shared sparse reconstruction | `derived/canonical_building_stage2_formal_v1/workspace/` with its conversion receipt, or the pinned COLMAP build to create it |
| Shared depth reference for evaluation | `derived/aaai27_hold8_v2/Building/reference_openmvs_hold8_v2/bound_expected_depth/manifest.json` and the depth data it binds |

Building has 614 paired observations: 537 for training and 77 for testing. The preparation stage checks the lists and observation counts and derives the temperature range from training views. The [radiometry tools](../tools/thermal_radiometry/README.md) document decoding and split preparation. For the shared reference, see the [OpenMVS builder](../tools/aaai27_hold8/build_openmvs_reference.sh) and [depth protocol](../tools/geometric_repeatability/DEPTH_REFERENCE_PROTOCOL.md). The reference is built from training RGB views and rendered at test cameras; it is a proxy, not surveyed ground truth.

## Train one scene

From the repository root, with the prepared inputs above:

```bash
export UAV_TGS_ROOT=/path/to/prepared-workspace
export UAV_TGS_CODE_ROOT="$PWD"
export UAV_TGS_PYTHON="$(command -v python)"
bash tools/aaai27_hold8/run_native_internal_scene.sh Building prepare
bash tools/aaai27_hold8/run_native_internal_scene.sh Building rgb
bash tools/aaai27_hold8/run_native_internal_scene.sh Building method scsp_refit_f3
```

Stage I trains the RGB anchor for 30,000 steps with sparse-support pruning. It then bounds Gaussian scales using local sparse support. If any scales change, it refits RGB appearance for 5,000 steps while keeping geometry fixed. Stage II fits thermal spherical harmonics for 30,000 steps with a fresh optimizer and holds positions, scales, rotations, opacity and topology fixed.

## Evaluate and find results

```bash
bash tools/aaai27_hold8/evaluate_native_internal_method.sh Building scsp_refit_f3
```

For the Building run above, look under `$UAV_TGS_ROOT/experiments/aaai27_hold8_v2_native/Building/`:

- `methods/scsp_refit_f3/` contains the method endpoint and its audit.
- `evaluation/scsp_refit_f3/completion.json` records the evaluated endpoint; `geometry/metrics/geometry_metrics.json` under the same evaluation directory contains the proxy-depth metrics. Appearance, temperature, hotspot and timing outputs have separate subdirectories.
- `evaluation/scsp_refit_f3/STATUS` reads `passed` when evaluation is complete.

**Scenes with no scale change.** The trainer then reuses the strict `raw_f3` endpoint and records `alias_to_raw_f3.json` in `methods/scsp_refit_f3/`. For such a scene, evaluate `raw_f3` first with the same native evaluation wrapper, then evaluate `scsp_refit_f3`. The latter writes `alias.json` pointing to the evaluated endpoint; it does not count a second run.

For the six-scene comparison, the paper weights each scene equally. The single-scene commands above do not by themselves produce the six-scene means in Table 2.

For external baselines, the [input adapter](../tools/aaai27_external/building_adapter.py) prepares the shared views, and the [render binder](../tools/aaai27_external/normalize_sequence_renders.py) matches rendered images to test IDs. The [Gaussian](../tools/aaai27_external/export_gaussian_expected_depth.py) and [ThermoNeRF](../tools/aaai27_external/export_thermonerf_expected_depth.py) exporters produce depth for the same reference. The original third-party implementations and weights are not bundled.

## Training settings for the six-scene comparison

[Supplement Tables 2 and 11–13](UAV-TGS-Technical-Supplement.pdf) give the settings, development choices and statistical comparisons. The recipes below describe the models in the paper, not additional runs. All methods use the same Hold-8 camera lists and native thermal resolution. We evaluate the final checkpoint, without selecting by test PSNR.

### UAV-TGS and its variants

- **RGB anchor.** Use the [Hold-8 runner](../tools/aaai27_hold8/run_phase1_internal_scene.sh), which overrides the generic trainer defaults. The 30,000-step RGB run uses DSSIM weight 0.3. Densification runs every 300 steps for `1500 < step < 10000` with threshold 0.001. The opacity reset interval is 3,000. Table 2 gives the learning rates and support settings.
- **RGB refit and transfer.** If SCSP changes a scale, refit only RGB SH for 5,000 steps (DSSIM weight 0.2). For thermal fitting, reset SH and Adam, then train for 30,000 steps with DSSIM weight 0.05 and normalized gradient weight 0.006. The learning rates for DC and higher-order SH are 0.001 and 0.00005. Geometry, opacity and topology stay fixed.
- **Without stabilization.** Omit SSP, SCSP and RGB refitting. The SSP-only variant in Supplement Table 10 keeps pruning but omits projection and refitting. Both use the same strict thermal transfer.
- **Without geometry-frozen transfer.** Start from the stabilized model. The [unfrozen ablation](../tools/aaai27_hold8/run_incremental_ablation_scene.sh) uses fresh Adam for 30,000 steps, the RGB learning rates, DSSIM weight 0.2, densification every 100 steps between 500 and 15,000 with threshold 0.0002 and opacity resets every 3,000 steps.
- **Ours-Adapt.** Use the SSP anchor, restore the RGB optimizer state, reset SH, set the opacity learning rate to 0.0002 and cap activated scales at 10. The thermal learning rate, loss weights and iteration budget follow Stage II.

### External baselines

The links pin the upstream code used for each experiment. The settings below are **input arguments**, before any scene-dependent rescaling by the original implementation. Unlisted options keep the defaults at the linked revision. The [adapter patches](../tools/aaai27_external/patches/) are method-specific.

All four Gaussian baselines use 30,000 iterations, one camera per step, seed 0, black background, SH degree 3 and Adam (epsilon 1e-15). Position learning rates decay from 0.00016 to 0.0000016 over 30,000 steps with delay multiplier 0.01. SH DC and higher-order rates are 0.0025 and 0.000125. Opacity and rotation rates are 0.05 and 0.001. DSSIM weight is 0.2. Density control starts after step 500 at intervals of 100 steps, with `percent_dense=0.01`.

| Method and revision | Scale LR | Densify until | Gradient threshold | Opacity reset interval |
| --- | ---: | ---: | ---: | ---: |
| [Thermal3D-GS](https://github.com/mzzcdf/Thermal3DGS/tree/03366b2a350ac5db6690dfd7fca51a56ba9e89a7) | 0.001 | 15,000 | 0.0002 | 3,000 |
| [ThermalGaussian](https://github.com/chen-hangyu/Thermal-Gaussian-main/tree/5d3243ac444ba48215d6ea2391a68163b94267f9) | 0.005 | 15,000 | 0.0002 | 3,000 |
| [MMOne](https://github.com/Neal2020GitHub/MMOne/tree/f49fc4e7a1fb6d6444ba5a75b176e9b6cbcca901) | 0.005 | 15,000 | 0.0002 | 3,000 |
| [PhysIR-Splat](https://github.com/JingyuanGao0919/physir-splat/tree/f4d440073cb89ec7bc757909080c7b713089f7cc) | 0.001 | 20,000 | 0.0007 | 100,000,000 |

- **Thermal3D-GS.** Thermal-only training. The L1, DSSIM and corner weights are 0.6, 0.2 and `0.2 * max(1 - step / 5000, 0)`. On Orchard only, exponential underflow in the ATF module required [identity initialization](../tools/aaai27_external/patches/thermal3dgs_atf_initialization.patch) and `--warm_up 3000`. The warm-up is part of the 30,000 iterations. Other scenes use the upstream initialization and no warm-up.
- **ThermalGaussian.** Use `train-OMMG.py` on the OMMG branch. The RGB and thermal losses have equal weights, with smoothness weight 0.6 inside the thermal loss.
- **MMOne.** Use `--rgb_thermal --thermal_density` with no language branch. RGB and thermal losses have equal weights. Thermal smoothness weight is 0.6 and `mm_decompose_threshold` is 0.0002.
- **PhysIR-Splat.** Use `--data_branch rgbt --opacity_reset_interval 100000000` with the default thermal SH branch. The RGB loss weight is 0.5, warm-up is 3,000 steps and the physical renderer is disabled.

[ThermoNeRF](https://github.com/Schindler-EPFL-Lab/thermo-nerf/tree/3f163c1454338bdf81af3a629c25c61443f01121) uses `train_eval_script.py` with `--model-type THERMONERF --max-num-iterations 30000 --seed 0 --camera-optimizer-mode off --eval-mode filename`. Supply the training-derived limits in the order `--temperature-bounds Tmax Tmin` (Supplement Eq. 1). The thermal loss weight is 1.0. Training uses mixed precision and 4,096 rays per batch. Both the field and proposal networks use Adam (epsilon 1e-15) with exponential decay from 0.01 toward 0.0001. The scheduler horizon is 200,000 steps, distinct from the 30,000-step training budget.

### How to read the comparisons

The [paired analysis](../tools/aaai27_final/paired_scene_statistics.py) uses one value per method and scene, not independent observations per pixel or camera. Supplement Table 13 reports two endpoints: held-out depth MedAE and thermal PSNR. The Friedman test compares all six methods. The exact two-sided Wilcoxon tests compare UAV-TGS with the best external mean for each endpoint, with Holm adjustment across the two contrasts. Neither adjusted comparison reaches the 0.05 threshold. The separate LiDAR comparison in Section 5.2 of the supplement is descriptive and uses only the two overlapping scenes.
