# Evaluating depth against the shared RGB-MVS proxy

The AAAI-27 comparison uses the same reference for every method in a scene. The mesh is reconstructed from the Hold-8 **training RGB images** and rendered at the held-out cameras. The reference is a photogrammetric proxy, not surveyed ground truth.

On the model side, the evaluator expects alpha-weighted **expected camera-z depth**, normalized by the summed weights. Euclidean ray distance and the depth of the most opaque Gaussian are different quantities. [The evaluator](../hold8_expected_depth_evaluator.py) accepts either normalized depth and support or a weighted depth sum and support.

Front outliers, agreement and median absolute depth error are evaluated where both reference and prediction are valid. Missing predictions are tracked separately. The paper reports scene-equal comparisons; the [Hold-8 protocol](../../protocols/aaai27_hold8_v2.md) specifies the split, thresholds and metrics.

- [Build a train-RGB reference](../aaai27_hold8/build_openmvs_reference.sh) from a prepared workspace, or use the reference supplied in the [dataset](../../docs/data.md).
- [Export the model depth](export_gaussian_probe_bundle.py), [bind an exported bundle to the scene and split](../aaai27_hold8/bind_expected_depth_bundle.py), and [evaluate](../hold8_expected_depth_evaluator.py) it against that reference.
