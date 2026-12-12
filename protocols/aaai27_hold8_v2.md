# UAV-TGS AAAI27 Hold-8 v2 Formal Experiment Protocol

Protocol ID: `uav-tgs-aaai27-hold8-v2`

This protocol defines the splits and metrics used in the AAAI-27 paper.

## 1. Evidence boundary

Only assets, endpoints, and metrics explicitly bound to Hold-8 enter the
reported tables or scene-equal aggregates.

Hold-8 is described as a **community-standard hold-8 view-interpolation
split**. It is not a spatially isolated split and does not establish
out-of-region generalization.

## 2. Collection and split

The frozen collection contains 11 scenes: Building, Garden, InternalRoad,
Orchard, PVpanel, Plaza, Road, TransmissionTower, Urban20K, Urban50K, and
Urban100K. For each scene, canonical RGB-thermal pair IDs are sorted with a
numeric-aware natural sort. The zero-based sorted position defines membership:

- `index % 8 == 0`: test;
- every other index: train.

There is no guard or validation subset. Missing numeric IDs do not create
phantom positions and do not change this position-based rule. All internal and
external methods must consume the same explicit train/test lists and hashes;
repository-specific implicit directory ordering is prohibited.

Each scene manifest records the pair-ordering hash, train-list hash,
test-list hash, source collection hash, split hash, and split-generator source
identity. The generated six-scene and 11-scene counts are fail-closed against
the frozen expected counts.

| Scene | Total | Train | Test |
|---|---:|---:|---:|
| Building | 614 | 537 | 77 |
| Garden | 656 | 574 | 82 |
| InternalRoad | 559 | 489 | 70 |
| Orchard | 588 | 514 | 74 |
| PVpanel | 289 | 252 | 37 |
| Plaza | 668 | 584 | 84 |
| Road | 467 | 408 | 59 |
| TransmissionTower | 673 | 588 | 85 |
| Urban100K | 1671 | 1462 | 209 |
| Urban20K | 748 | 654 | 94 |
| Urban50K | 1299 | 1136 | 163 |
| **All 11** | **8232** | **7198** | **1034** |

The six representative scenes contain 3471 pairs: 3034 train and 437 test.

## 3. Common preprocessing and radiometry

The following assets are split-independent and may be reused only after their
identity is verified: CFR observations, full-frame TSDK float32 Celsius maps,
the fixed Hot-Iron LUT, per-frame valid masks, and full-collection SfM
cameras/sparse models. Pose reconstruction is common preprocessing;
photometric model training reads only Hold-8 train images.

Every scene receives new Hold-8-bound assets:

1. decoded-temperature binding and explicit train/test lists;
2. `Tmin/Tmax` estimated from train temperature only, with test used only for
   post-estimation clipping QA;
3. lossless canonical Hot-Iron PNGs rendered with that frozen scene range;
4. a hotspot threshold estimated from train temperature and split-independent
   valid masks only;
5. an OpenMVS reconstruction built from Hold-8 train images and used to render
   reference depth at test cameras;
6. a new RGB 30k anchor, SCSP projection/refit, and all three internal Stage-2
   endpoints.

Assets not bound to this collection and split are not formal Hold-8 inputs.

## 4. Internal and external matrix

The six representative scenes are Building, InternalRoad, PVpanel,
TransmissionTower, Urban20K, and Orchard. Phase 1 runs:

- Raw-F3;
- SCSP-Refit + strict F3;
- Adaptive Opacity + Scale-Clamp (`legacy_l` remains an internal code ID).

SCSP no-op status is recomputed from each new Hold-8 anchor. A genuine no-op
may alias Raw-F3 without duplicate training, but the reported method cost equals
Raw-F3 rather than zero. Phase 2 expands only SCSP-Refit + strict F3 to all 11
scenes.

External methods are Thermal3D-GS, ThermalGaussian, MMOne, ThermoNeRF, and the
released thermal spherical-harmonic configuration of PhysIR-Splat.
Each adapter is fixed after implementation qualification on Building and then
applied unchanged to the other five representative scenes.

## 5. Formal metrics

### Appearance, temperature, and hotspots

Main metrics are RGB PSNR/SSIM/LPIPS when supported, thermal PSNR/SSIM/LPIPS,
TSDK-referenced apparent-temperature MAE/RMSE, and hotspot AUPRC. Temperature
bias/P95/off-LUT and hotspot IoU/precision/recall are supplementary.

### Geometry

The only mandatory common depth is camera-z alpha/volume-weighted expected
depth:

`D = sum(w_i * z_i) / sum(w_i)`.

The implementation uses the fixed constant `epsilon=1e-8`; it is never tuned by
method, scene, or result. A model pixel is missing when the weight sum is at or
below epsilon, there is no finite positive sample, or the final depth is not
finite. Missing pixels are excluded from the front, agreement, and median
absolute-error denominators. Missing rate uses the reference-valid denominator.
Reference and model manifests must bind the same collection, scene split, and
explicit test-list hashes before any metric is computed.

The compact main table reports Front and Agreement at 1 m together with median
absolute depth error. The registered 1/2/5 m values and unsmoothed sweep at
`[0.25, 0.5, 1, 2, 5, 10, 15, 20]` m are retained in the full results; missing
rate is reported in the supplement. There is no formal cross-method
requirement for alternative depth definitions; existing transmittance-median
and maximum-contribution depth outputs remain mechanism diagnostics only.

An external method that cannot expose equivalent renderer weights records
geometry as `N/A` with a technical reason. Its core renderer is not rewritten,
and a semantically different native depth is not relabelled as common depth.

### Efficiency

Report method time, peak VRAM, deployable model size or Gaussian count, and
render FPS. Cross-method method time includes the RGB Stage-I training and the
complete thermal variant for UAV-TGS; external methods use their formal
training wall time. The internal ablation separately reports post-anchor
incremental time because its configurations share the same RGB anchor. Common
FoV/resolution preprocessing, radiometric decoding, SfM, reference-mesh
construction, and metric evaluation are excluded. Method-exclusive
preprocessing is included.

## 6. Minimal receipts, aliases, failures, and aggregation

Each endpoint has a flat receipt containing method/repository/commit/runtime
patch, recipe/config/seed, split/data/camera/range/LUT hashes, host/GPU,
command, endpoint hash, completion state, training time, VRAM, and model size.
Training and evaluation each have one non-recursive scoped signature. Whole
repository changes unrelated to the scoped inputs do not invalidate an
endpoint.

An alias records its source endpoint, exact no-op evidence,
`independent_endpoint_run=false`, zero additional batch cost, and the effective
reported Raw-F3 method cost. It never creates an independent performance claim.

With complete coverage, report a six-scene macro. With failures or unsupported
outputs, report `completed x/6` and one per-metric common-scene macro with its
exact scene list. `N/A` RGB does not shrink thermal or temperature macros.
Failed/unsupported cells are never imputed.

## 7. Execution and safeguards

All scenes and methods use the same frozen split, camera, radiometric, and
evaluation contracts. Endpoint reuse is permitted only when the scoped
training and evaluation signatures match. Host allocation is operational
metadata and does not change protocol identity. Test data are never used to
select a method, recipe, checkpoint, threshold, seed, or fallback.
