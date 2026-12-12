# UAV-TGS

**English** · [简体中文](README.zh-CN.md)

This is the official repository for **When Rendering Quality Misleads: The Hidden Failure of UAV Thermal Novel View Synthesis**.

🎉 UAV-TGS has been accepted to **AAAI-27**! 🥳

## Abstract

UAV thermography supports inspection and monitoring across power infrastructure, agriculture, transportation, buildings, and environmental systems, yet most surveys remain two-dimensional. Thermal novel-view synthesis offers navigable 3D inspection, yet models with reasonable held-out rendering quality can still suffer severe geometric collapse. Weak thermal texture and residual RGB–thermal displacement underconstrain geometry, allowing flexible Gaussian centers, covariances, opacity, and topology to absorb image residuals without preserving a coherent scene.

We present UAV-TGS, a shared-geometry formulation in which RGB observations determine scene geometry and thermal observations learn modality-specific appearance. Localized stabilization removes rare high-impact anomalies from the RGB anchor, while strict thermal transfer preserves surface ordering and transmittance by construction.

We also introduce an 8,232-pair, 11-scene UAV RGB–thermal benchmark acquired with nadir and four-direction oblique strip surveys. Across six representative scenes, UAV-TGS reduces median absolute depth error by 42.5% relative to the best external geometry result and renders 2.58× faster than the fastest external method.

[Technical supplement (PDF)](docs/UAV-TGS-Technical-Supplement.pdf): preprocessing, per-scene results, comparisons, LiDAR evaluation and statistical tests. See [training settings](docs/reproduction.md#training-settings-for-the-six-scene-comparison) for the model and baseline configurations.

<a name="benchmark"></a>

## Dataset

[Download from Baidu Netdisk](https://pan.baidu.com/s/18z7gjRkVMu6s8XgJ0iMVPQ)

For the access code, please email [hhq@st.gxu.edu.cn](mailto:hhq@st.gxu.edu.cn) or [1047927843@qq.com](mailto:1047927843@qq.com).

**8,232 RGB–thermal pairs across 11 scenes** (134 GB total). To try Building, download just `protocol/` and `scenes/Building/` into the same folder. See [dataset layout](docs/data.md) for the aligned images, temperatures and cameras.

## Quick start

Follow the [installation guide](docs/installation.md), then run these commands from the repository root. Use a new output directory outside the dataset.

```bash
python examples/train_building.py /path/to/dataset ../runs/Building
python novel_view_metrics.py -m ../runs/Building/thermal --mode orbit --N 8 --render-only
```

The first command trains the Building model with the supplied camera poses. The second saves eight new thermal views to `../runs/Building/thermal/novel_views/`.

## Supplementary videos

Six methods on six scenes. Each original is 1080p, 30 fps and 30 seconds long.

**Free-view orbit** · [Download original MP4](https://raw.githubusercontent.com/WongHK101/UAV-TGS-AAAI27/main/media/aaai27/UAV-TGS_FreeView.mp4)

https://github.com/user-attachments/assets/d6672b32-0a86-400e-82f3-c3322a5ae133

**Horizontal flight from a held-out view** · [Download original MP4](https://raw.githubusercontent.com/WongHK101/UAV-TGS-AAAI27/main/media/aaai27/UAV-TGS_HeldoutView.mp4)

https://github.com/user-attachments/assets/fb15ff20-3642-4fe5-864e-5dd285c999a7

<a name="citation"></a>

## Citation, license and acknowledgments

*When Rendering Quality Misleads: The Hidden Failure of UAV Thermal Novel View Synthesis.* AAAI-27, 2027.

The dataset is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For commercial dataset licensing, contact [hhq@st.gxu.edu.cn](mailto:hhq@st.gxu.edu.cn) or [1047927843@qq.com](mailto:1047927843@qq.com). The code retains the original [Gaussian-Splatting License](LICENSE.md).

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) for the reference implementation. If you use UAV-TGS, please also cite Kerbl, Kopanas, Leimkühler and Drettakis, [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), ACM TOG 42(4), 2023.
