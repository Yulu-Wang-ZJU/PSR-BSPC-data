# Third-party code

The DenseKAN implementation in `core/tfkan/` derives from [ZPZhou-lab/tfkan](https://github.com/ZPZhou-lab/tfkan), copyright 2024 Zhipeng Zhou, under the MIT license. The license text is retained in `third_party/tfkan_LICENSE.txt`.

We retain the local DenseKAN version used by this project, including its input-shape and serialization changes. The upstream revision used in the original experiment was not recorded. The current upstream license was retrieved on 2026-11-27; this does not identify the historical source commit. Unused convolutional KAN layers are omitted from this release.

NumPy, SciPy, TensorFlow and Keras are installed as dependencies; their source distributions are not included. Third-party datasets remain available from their original providers and retain their respective access and reuse terms. The tfkan license applies to that dependency, not automatically to all project files.
