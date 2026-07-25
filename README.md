# DSAN-Based Cross-Domain Remote-Sensing Scene Classification

This repository contains the core PyTorch implementations used for cross-domain remote-sensing scene classification. The code is based on Deep Subdomain Adaptation Network (DSAN) and includes ResNet- and Res2Net-based experimental variants for domain adaptation between remote-sensing datasets.

本仓库提供遥感场景跨域分类的核心代码。实现以 Deep Subdomain Adaptation Network（DSAN）为基础，包含 ResNet 与 Res2Net 骨干网络的实验版本，用于不同遥感数据域之间的无监督域适应。

## Code Structure

| Directory | Backbone / purpose | Default transfer task | Main entry point |
| --- | --- | --- | --- |
| `2080code/DSAN/` | DSAN with a ResNet backbone; configurable baseline | AIDNWPU → Merced | `main.py` |
| `2080code/DSANws_aid_res2net/` | DSAN/LMMD with Res2Net-50 | Shanghai_new_5 → Wuhan_new_5 | `DSAN.py` |
| `2080code/DSANws_Res2Net_aid/` | DSAN/LMMD with Res2Net-50 | AID → RSSCN7 | `DSAN.py` |
| `2080code/SNRDSANws_whu/` | DSAN/LMMD with a ResNet backbone | NWPU-B → RSSCN7 | `DSAN.py` |

`2080code/DSAN/main.py` is the recommended starting point because its data root, source domain, target domain, number of classes, epochs, and GPU are supplied through command-line arguments.

## Environment

The original implementation targets the PyTorch API used by the authors. Prepare a Python environment with the following packages:

```text
Python 3
PyTorch
Torchvision
NumPy
Pillow
Matplotlib (needed by some legacy scripts)
```

CUDA is optional in principle, but the training scripts are written for GPU execution. The legacy scripts also use `iterator.next()`, so a PyTorch version compatible with that interface may be required.

## Dataset Preparation

The data loader uses `torchvision.datasets.ImageFolder`. Place each domain in its own directory, and use the same class-directory names and class order in both domains.

```text
<data_root>/
├── AIDNWPU/                 # source domain
│   ├── airport/
│   ├── bridge/
│   └── .../
└── Merced/                  # target domain
    ├── airport/
    ├── bridge/
    └── .../
```

For the default settings of the other variants, replace `AIDNWPU` and `Merced` with the domain names in the table above. The current repository does not provide a dataset download link; please obtain each dataset from its original publisher and ensure that the class folders are aligned before training.

During training, images are resized to 256 × 256, randomly cropped to 224 × 224, and randomly flipped horizontally. Evaluation images are resized to 224 × 224.

## Usage

### Train and evaluate the configurable DSAN baseline

Run the command from `2080code/DSAN/` so that the code-local imports resolve correctly:

```bash
cd 2080code/DSAN
python main.py --root_path /path/to/data_root/ --src AIDNWPU --tar Merced --nclass 12 --gpu 0
```

The script trains DSAN and evaluates the target-domain loader after every epoch. The best model is saved as `model.pkl` in the current directory.

Common options:

```text
--root_path    Dataset root containing the source and target domain folders
--src          Source-domain directory name
--tar          Target-domain directory name
--nclass       Number of shared classes
--batch_size   Batch size (default: 16)
--nepoch       Number of training epochs (default: 200)
--weight       Adaptation-loss weight (default: 0.5)
--gpu          CUDA device ID (default: 0)
```

### Run the experiment-specific variants

Each variant reads its experiment settings from its local `Config.py`. First edit `root_path`, `source_name`, `target_name`, `class_num`, and the GPU setting as needed; then execute:

```bash
cd 2080code/DSANws_aid_res2net
python DSAN.py
```

Use the same pattern for `DSANws_Res2Net_aid/` or `SNRDSANws_whu/`. Several directories include `Pre_label*.py` scripts and saved checkpoints for experiment-specific inference or pseudo-label selection. These scripts contain hard-coded paths and class names, so update them before reuse.

## Checkpoints and Results

The implementation directories contain `checkpoints/` folders and some saved result files from prior experiments. They are retained as experiment artifacts; checkpoint compatibility depends on the matching backbone, number of classes, and dataset class ordering.

## Citation

If this code is useful to your research, please cite the DSAN paper that the implementation is based on:

```bibtex
@article{zhu2020deep,
  title={Deep Subdomain Adaptation Network for Image Classification},
  author={Zhu, Yongchun and Zhuang, Fuzhen and Wang, Jindong and Ke, Guolin and Chen, Jingwu and Bian, Jiang and Xiong, Hui and He, Qing},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  year={2020},
  publisher={IEEE}
}
```

## Contact

For questions about this repository, please open a GitHub issue or contact the repository maintainer.
