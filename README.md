# Identifying Topological Invariants of Non-Hermitian Systems via Domain-Adaptive Multimodal Model for Mathematics

## Introduction

This repository presents a domain-adaptive multimodal model for mathematics to identify topological invariants of non-Hermitian systems. Built on the multimodal Align-Anything framework with Qwen2.5-Math as the backbone model, our method integrates physical information from multiple modalities to improve mathematical reasoning and topological analysis. The repository contains our task-specific implementation, including example dataset, training code. Upstream framework code, pretrained model weights, and external datasets are not redistributed here.

## Structure

- `configs/`: configuration files for training
- `dataprocessing/`: data preprocessing code
- `GBZ_dataset_example/`: example dataset
- `scripts/`: main scripts for training, inference

## Environment

This project follows the same environment setup as the official Align-Anything framework. Please install Align-anything first.

Recommended environment:

- Linux
- Python 3.11
- NVIDIA GPU
- CUDA 12.2
- PyTorch
- Conda
- pip

A typical setup is:

```bash
conda create -n align-anything python==3.11
conda activate align-anything
conda install nvidia/label/cuda-12.2.0::cuda
export CUDA_HOME=$CONDA_PREFIX
pip install -r requirements.txt
```

Please make sure that the official Align-Anything environment is correctly installed, and that the required Qwen2.5-Math checkpoint is available before running this project.

## Dataset

This repository provides an example dataset with 100 pairs in `GBZ_dataset_example/`. Details on data access can be found there.

## Training

Details on training scripts and configuration files can be found in `scripts/` and `configs/`. The data can be changed according to your requirements.

## Acknowledgements

This project is built on the multimodal Align-Anything framework and uses Qwen2.5-Math as the backbone model. We thank the authors of these open-source projects for making their resources publicly available. Thanks to the funding sources, contributors, and any research institutions involved.

## Citing

If you use this project or the associated paper in your research, please cite it as follows:

```bibtex
@misc{
  title={Identifying Topological Invariants of Non-Hermitian Systems via Domain-Adaptive Multimodal Model for Mathematics},
  author={Jiuchun Meng, Lichao Sun, Xiumei Wang, Xingping Zhou and Dandan Zhu},
  year={2026},
  journal={xx},
  volume={xx},
  pages={xx-xx}
}
```

## License

This project is released under the MIT License. See the `LICENSE` file for more details.
