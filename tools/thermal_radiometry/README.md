# Thermal radiometry

The public dataset already contains aligned thermal PNGs for training and apparent-temperature arrays in degrees Celsius. No decoding is needed for the [Building example](../../README.md#quick-start).

For new DJI radiometric JPEGs, [decode_temperature.py](decode_temperature.py) reads the vendor's radiometric data with the DJI Thermal SDK. Obtain the SDK separately; run `python tools/thermal_radiometry/decode_temperature.py --help` for its input and SDK options. Palette-colored PNGs alone do not contain the original radiometric measurements.

For paper evaluations, [estimate_scene_range.py](estimate_scene_range.py) determines the scene range from training views; [render_canonical_palette.py](render_canonical_palette.py) applies it, and [evaluate_temperature.py](evaluate_temperature.py) compares rendered apparent temperatures with the references. See the [Hold-8 protocol](../../protocols/aaai27_hold8_v2.md) for the split and metrics.
