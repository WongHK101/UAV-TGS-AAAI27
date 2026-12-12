# Installation

Use Linux or WSL2 with an NVIDIA GPU. The environment specifies Python 3.10, PyTorch 2.7.1 and CUDA 12.8. Install a compatible NVIDIA driver, the CUDA 12.8 toolkit (including `nvcc`), a C++ compiler and Conda before building the extensions.

```bash
git clone https://github.com/WongHK101/UAV-TGS-AAAI27.git
cd UAV-TGS-AAAI27
conda env create -f environment.yml
conda activate uav-tgs
python -m pip install --no-build-isolation ./submodules/simple-knn
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./submodules/fused-ssim
```

Check that PyTorch sees the GPU and loads the extensions:

```bash
python -c "import torch, simple_knn._C, diff_gaussian_rasterization, fused_ssim; print(torch.__version__, torch.cuda.is_available())"
```

You can now run the [Building example](../README.md#quick-start) using the [released data](data.md). It uses aligned images and existing poses; it does not need COLMAP, OpenMVS, ExifTool or the DJI Thermal SDK.

## Troubleshooting

- **CUDA extension fails to build:** compare `nvcc --version` with `python -c "import torch; print(torch.version.cuda)"`. The PyTorch wheel includes a runtime, not the CUDA compiler.
- **A Building image or camera is missing:** pass the dataset root containing both `protocol/` and `scenes/Building/`, not the scene directory itself.
- **Output directory already exists:** choose a new directory outside the dataset; the example never overwrites an earlier run.
- **Working from raw data or running paper evaluations:** the [temperature tools](../tools/thermal_radiometry/README.md) and [paper protocol](reproduction.md) list the additional inputs.
