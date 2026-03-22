# Contact Map Transfer with Conditional Diffusion (CMT-Diffusion)

**Contact Map Transfer with Conditional Diffusion Model for Generalizable Dexterous Grasp Generation** · [Project page](https://cmtdiffusion.github.io/) · NeurIPS 2025

We propose a transfer-based framework for dexterous grasp generation, leveraging a conditional diffusion model to transfer high-quality grasps from shape templates to novel objects within the same category. Specifically, we reformulate the grasp transfer problem as the generation of an object contact map, incorporating object shape similarity and task specifications into the diffusion process. To handle complex shape variations, we introduce a dual mapping mechanism, capturing intricate geometric relationships between shape templates and novel objects.

## Installation

**Tested environment:** Ubuntu 22.04 LTS with an NVIDIA GeForce RTX 3090. Other Linux distributions and GPUs may work with matching drivers and CUDA/PyTorch builds, but were not verified in our setup.

Python 3.7 and a CUDA toolchain matching PyTorch cu111 are assumed (adjust versions if you use a different CUDA).

```bash
conda create -n cmtdiff python=3.7
conda activate cmtdiff

# CUDA toolkit / cuDNN: pick versions compatible with your driver (example below is illustrative).
conda install -c nvidia cuda-toolkit  # or: conda install cudatoolkit=11.1 -c conda-forge
pip install nvidia-cudnn-cu11  # if needed for your setup

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html

pip install numpy open3d termcolor tqdm einops transforms3d==0.3.1 pickle5 transformers

# compile C++ extension packages
sh compile.sh
```

**Optional (visualization / tooling):** `matplotlib` is used in `utils/util.py` for some visualization paths. Dev-oriented packages (`black`, `flake8`, `jupyter`, etc.) are not required to run training or evaluation.

## Dataset

1. Download **[CapGrasp](https://huggingface.co/datasets/LiKailin/CapGrasp)** (text annotations) and **[OakInk](https://github.com/oakink/OakInk/blob/main/docs/datasets.md)** (object shapes and hand poses).

2. Compute contact maps from hand–object interactions. For each grasp, save the object points, vertex normals, contact map, and related metadata in the layout expected by `dataset.py` (see that file and the paper for field definitions). *This repository does not ship a full `example_data` tree; add a small sample under `example_data/` if you want to document the format concretely.*

3. Encode text descriptions with `utils/language_encoder.py` (requires `transformers` and a BERT checkpoint, downloaded automatically from Hugging Face for `google-bert/bert-base-uncased`).

4. Adapt `dataset.py` if your on-disk layout differs.

5. Set `dataset_config.data_dir` in `configs/CMTDIFF.json` to your local dataset root.

## Usage

Run commands from the repository root with `PYTHONPATH` set as above.

**Training**

```bash
python train.py --dataset CMTDIFF
```

**Evaluation**

```bash
python eval.py --dataset CMTDIFF
```

Override checkpoint or output directory if needed:

```bash
python eval.py --dataset CMTDIFF -m /path/to/pointnet_ckpt_best.pkl -s /path/to/output_dir
```

## Acknowledgements

This repository builds upon the codebases of [PUDM](https://github.com/QWTforGithub/PUDM) and [OakInk](https://github.com/oakink/OakInk). We thank the respective authors for making their work and code publicly available.

## Citation

If you find this work useful, please cite the paper.

```
@inproceedings{macontact,
  title={Contact Map Transfer with Conditional Diffusion Model for Generalizable Dexterous Grasp Generation},
  author={Ma, Yiyao and Chen, Kai and ZHENG, Kexin and Dou, Qi},
  booktitle={Neural Information Processing Systems (NeurIPS)},
  month={December},
  year={2025}
}
```