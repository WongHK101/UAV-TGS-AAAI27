# Dataset layout

Download the shared `protocol/` directory and any scenes you want from the [dataset link](../README.md#dataset). For the [Building example](../examples/train_building.py), keep this layout:

```text
dataset/
├── protocol/hold8/lists/              # Train/test image IDs for each scene
└── scenes/Building/
    ├── raw/                          # Original RGB and thermal observations
    ├── processed/
    │   ├── rgb_cfr/                  # Aligned RGB images (.jpg)
    │   ├── thermal_hotiron/          # Thermal training images (.png)
    │   └── temperature_c/            # Apparent temperatures in °C (.npy)
    ├── reconstruction/sparse/0/      # Shared COLMAP cameras and sparse model
    ├── reference_depth/              # RGB-MVS depth proxy (where provided)
    └── metadata/
```

Pass `dataset/`, not `scenes/Building/`, as the first argument. Building has 614 pairs: 537 for training and 77 held out. Its images and poses are ready to use; no alignment or COLMAP run is needed. Save models and renders outside the dataset.

For your own raw pairs, [cfr.py](../cfr.py) aligns RGB to the thermal field of view. For radiometric JPEGs, see the [temperature tools](../tools/thermal_radiometry/README.md).
