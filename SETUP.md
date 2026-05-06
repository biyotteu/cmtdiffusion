# CMTDiffusion × DexGraspNet — 새 머신 Setup 가이드

새 GPU 서버/PC에서 paper-grade 재현 결과 (object 1개당 추론 시간 + contact
coverage @ 2/5/10 mm) 까지 처음부터 끝까지 가는 단계별 가이드.

> 환경: Linux + NVIDIA GPU (RTX 4090 / 3090 등 sm_80~sm_89). Total ~5~6시간
> (다운로드 + 환경 + 변환 + 학습 + 평가 합산).

---

## 0. 사전 요구사항

```bash
# GPU + driver
nvidia-smi                 # CUDA 11.8+ driver 확인

# CPU 코어 (num_workers 결정용)
nproc

# RAM (16GB 최소, 32GB+ 권장)
free -h

# conda (없으면 miniconda 설치)
conda --version || {
    curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh
}
```

## 1. 작업 폴더 + 두 레포 clone

```bash
WORK=~/cmt_repro                      # 본인 원하는 위치
mkdir -p $WORK && cd $WORK

# (a) cmtdiffusion (DexGraspNet 분기 포함된 fork)
git clone -b feature/dexgrasp-adaptation \
    git@github.com:<your-username>/cmtdiffusion.git
# HTTPS면: git clone -b feature/dexgrasp-adaptation https://github.com/<your-username>/cmtdiffusion.git

# (b) DexGraspNet 원본
git clone https://github.com/PKU-EPIC/DexGraspNet.git

# (c) 심볼릭 링크
cd cmtdiffusion
mkdir -p data
ln -sf $WORK/DexGraspNet data/DexGraspNet
ls data/DexGraspNet/grasp_generation/utils/hand_model_lite.py    # 보이면 OK
```

## 2. DexGraspNet 데이터 다운로드

DexGraspNet README의 Google Drive 링크에서 받음 (mesh data + grasp data):

```bash
mkdir -p $WORK/DexGraspNet/data
cd $WORK/DexGraspNet/data

pip install gdown
gdown <MESHDATA_FILE_ID>      -O meshdata.tar.gz
gdown <DEXGRASPNET_FILE_ID>   -O dexgraspnet.tar.gz

tar -xzf meshdata.tar.gz       # → data/meshdata/<source>/<obj>/coacd/decomposed.obj
tar -xzf dexgraspnet.tar.gz    # → data/dexgraspnet/*.npy

ls meshdata | head
ls dexgraspnet | head

cd $WORK/cmtdiffusion
```

  * 합쳐서 ~5GB, 다운로드 30분~1시간.
  * 일부 객체 누락 시 (예: `core/jar-41fcf346...`) paper에 한 줄 명시하고 진행.

## 3. Conda env (Python 3.10 + Torch 2.1)

```bash
conda create -n cmtdiff python=3.10 -y
conda activate cmtdiff

# 환경변수 영구 등록 (conda activate 시 자동 적용)
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
cat > $CONDA_PREFIX/etc/conda/activate.d/cmt_env.sh << 'EOF'
export SETUPTOOLS_USE_DISTUTILS=stdlib
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
EOF

source $CONDA_PREFIX/etc/conda/activate.d/cmt_env.sh
echo "ARCH=$TORCH_CUDA_ARCH_LIST"          # 비어있지 않아야 함
```

## 4. 핵심 패키지 설치

```bash
conda activate cmtdiff

# (a) PyTorch 2.1 + CUDA 11.8 — 4090 (sm_89) native 지원
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu118

# (b) numpy 1.x — torch 2.1과 ABI 호환 (numpy 2.x 안 됨)
pip install "numpy<2" --force-reinstall

# (c) 일반 의존성
pip install scipy trimesh open3d pyyaml tqdm pandas \
            transforms3d termcolor einops urdf-parser-py plotly

# (d) 검증
python -c "
import torch, numpy
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('numpy:', numpy.__version__)
assert numpy.__version__.startswith('1.'), 'numpy 1.x needed'
print('GPU:', torch.cuda.get_device_name(0))
"
```

## 5. DexGraspNet bundled `pytorch_kinematics` 설치

PyPI 최신 버전은 `build_chain_from_mjcf` 없으니 **DexGraspNet 동봉 버전**으로:

```bash
pip install -e $WORK/DexGraspNet/thirdparty/pytorch_kinematics

python -c "
import pytorch_kinematics as pk
print('path:', pk.__file__)
assert hasattr(pk, 'build_chain_from_mjcf'), 'wrong pytorch_kinematics version'
print('build_chain_from_mjcf available')
"
```

## 6. `pointnet2_ops` install (CUDA 컴파일)

가장 까다로운 단계 — env 변수가 subprocess (pip → ninja → nvcc)로 전달되도록
sitecustomize.py 활용:

```bash
# sitecustomize: 모든 python 시작 시 env 변수 자동 적용
cat > $CONDA_PREFIX/lib/python3.10/site-packages/sitecustomize.py << 'EOF'
import os
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0;8.6')
os.environ.setdefault('NVCC_PREPEND_FLAGS', '-allow-unsupported-compiler')
EOF

python -c "
import os
print('ARCH:', os.environ.get('TORCH_CUDA_ARCH_LIST'))
print('PREPEND:', os.environ.get('NVCC_PREPEND_FLAGS'))
"

# erikwijmans/Pointnet2_PyTorch 빌드
cd /tmp
git clone https://github.com/erikwijmans/Pointnet2_PyTorch.git
cd Pointnet2_PyTorch/pointnet2_ops_lib
pip install . --no-cache-dir --no-build-isolation 2>&1 | tee /tmp/pn2_build.log

# 검증
python -c "
from pointnet2_ops.pointnet2_modules import PointnetFPModule, PointnetSAModule
import torch
xyz = torch.randn(2, 1024, 3, device='cuda')
feat = torch.randn(2, 8, 1024, device='cuda')
sa = PointnetSAModule(npoint=256, radius=0.1, nsample=32, mlp=[8, 16, 32]).cuda()
new_xyz, new_feat = sa(xyz, feat)
print('pointnet2_ops OK:', new_xyz.shape, new_feat.shape)
"

cd $WORK/cmtdiffusion
```

빌드 실패 trouble-shooting:

  * `compute_37 unsupported` → env 변수가 subprocess에 안 전달됨. 위 sitecustomize 다시 확인.
  * `gcc 14 unsupported` → `NVCC_PREPEND_FLAGS` 적용 안 됨. 또는
    `conda install -c conda-forge "gcc_linux-64=11" "gxx_linux-64=11"` 로 다운그레이드.
  * 다른 에러 → `tail -60 /tmp/pn2_build.log`.

## 7. CMTDiffusion 본체 설치

우리 fork된 branch엔 모든 패치가 이미 들어있음:

```bash
cd $WORK/cmtdiffusion

# 로컬 pointnet2 패키지 등록
pip install -e .

# import 패치 + shim 파일 확인
echo "=== imports ==="
grep -E "from .pointnet2_|from models._pointnet2_ops_shim" \
    models/pnet.py \
    models/pointnet2_ssg_sem.py \
    models/pointnet2_with_pcld_condition.py \
    models/__init__.py

ls models/_pointnet2_ops_shim.py

# 통합 테스트
python -c "
import sys; sys.path.insert(0, '.')
from models.pointnet2_with_pcld_condition import PointNet2CloudCondition
print('model import OK')
"
```

## 8. 데이터 변환 (가장 빠른 설정)

DexGraspNet의 mesh-centered + scaled frame 컨벤션 적용된 변환:

```bash
cd $WORK/cmtdiffusion

ls assets/new_train_random100.yaml      # held-out 100 객체 yaml

python scripts/build_dexgrasp_cmtdiff_dataset.py \
    --dexgrasp_root data/DexGraspNet \
    --test_yaml     assets/new_train_random100.yaml \
    --out_root      data/dexgrasp_cmtdiff \
    --npoints 2048 \
    --threshold_mm 2.0 \
    --max_grasps_per_obj 20 \
    --n_surface_points 2048 \
    --use_hand_model_lite \
    --num_workers 16              # nproc에 맞춰 조정
```

ETA: ~5~15분 (코어 수에 따라).

검증:

```bash
python -c "
import pickle, numpy as np, glob
p = glob.glob('data/dexgrasp_cmtdiff/train/*/*/*/three_info.pkl')[0]
with open(p, 'rb') as f:
    info = pickle.load(f)
oc = info['obj_verts'].mean(0)
cr = float(info['contact_map'].mean())
dist = np.linalg.norm(info['hand_points'].mean(0) - info['obj_verts'].mean(0))
print(f'obj centroid     : {oc}  (≈0)')
print(f'contact ratio    : {cr:.3f}  (should be 0.05~0.5)')
print(f'hand-obj distance: {dist*1000:.1f}mm  (should be <80mm)')
assert np.linalg.norm(oc) < 0.02, 'obj not centered!'
assert cr > 0.01, 'contact map mostly zero!'
print('변환 정상')
"
```

`변환 정상` 출력되면 다음 단계.

## 9. Config 조정

```bash
python -c "
import json, os
WORK = os.environ.get('WORK', os.path.expanduser('~/cmt_repro'))
with open('configs/CMTDIFF_DEXGRASP.json') as f:
    cfg = json.load(f)
cfg['dataset_config']['data_dir']        = f'{WORK}/cmtdiffusion/data/dexgrasp_cmtdiff'
cfg['dataset_config']['batch_size']      = 24
cfg['dataset_config']['eval_batch_size'] = 24
cfg['dataset_config']['num_workers']     = 8
cfg['dataset_config']['max_per_object']  = 10
cfg['train_config']['n_epochs']          = 100
cfg['train_config']['epochs_per_ckpt']   = 10
cfg['train_config']['learning_rate']     = 1e-4
with open('configs/CMTDIFF_DEXGRASP.json', 'w') as f:
    json.dump(cfg, f, indent=4)
print('config 적용 완료')
"

grep -E "data_dir|max_per_object|n_epochs|batch_size|learning_rate" \
    configs/CMTDIFF_DEXGRASP.json
```

## 10. 학습 (tmux로 백그라운드, ~3.5h)

```bash
mkdir -p logs

tmux new -s cmt_train

# (tmux 안에서)
python -u train.py --dataset CMTDIFF_DEXGRASP 2>&1 \
    | tee logs/train_$(date +%Y%m%d_%H%M).log

# Ctrl+b d 로 detach
# 다시 보려면: tmux attach -t cmt_train
```

다른 터미널에서 모니터링:

```bash
tail -f $WORK/cmtdiffusion/logs/train_*.log
nvidia-smi               # GPU 사용량 (~15~20GB 정상)
```

기대 첫 출력:

```
[DexGraspCMT] subsampled to ≤10 grasps/object (XXX → ~50K, seed=...)
[DexGraspCMT] split=train mode=train: ~50K grasps from 4876 objects
No valid checkpoint model found, start training from initialization.
[time] epoch(100): 1   iteration(N): 0   MSE loss: 1.xxx ...
```

## 11. GT sanity check (학습 후 1분)

좌표계가 맞는지 결정적 검증 — recovery optimization 없이 GT qpos만 FK:

```bash
python scripts/eval_dexgrasp.py \
    --config         configs/CMTDIFF_DEXGRASP.json \
    --model_path     exps/cmtdiff_dexgrasp/checkpoints/pointnet_ckpt_best.pkl \
    --dexgrasp_root  data/DexGraspNet \
    --eval_yaml      assets/new_train_random100.yaml \
    --out_csv        logs/sanity_gt.csv \
    --out_summary_csv logs/sanity_gt_summary.csv \
    --use_hand_model_lite \
    --recover_mode   gt_qpos \
    --max_samples    20

cat logs/sanity_gt_summary.csv
```

기대:

  * `coverage@10mm` ≥ 80% (centered frame이 맞으면)
  * `mean_dist_mm` < 8 mm

이 값이 안 나오면 좌표계 / FK 문제. 다시 점검.

## 12. 본 평가 (paper-grade, ~30분)

```bash
python scripts/eval_dexgrasp.py \
    --config         configs/CMTDIFF_DEXGRASP.json \
    --model_path     exps/cmtdiff_dexgrasp/checkpoints/pointnet_ckpt_best.pkl \
    --dexgrasp_root  data/DexGraspNet \
    --eval_yaml      assets/new_train_random100.yaml \
    --out_csv        logs/eval_per_sample.csv \
    --out_summary_csv logs/eval_summary.csv \
    --save_npz_dir   logs/eval_npz/ \
    --use_hand_model_lite \
    --recover_mode   predicted \
    --n_recover_steps 100 \
    --max_samples    1000 \
    --warmup 2

cat logs/eval_summary.csv
```

paper Table 추출:

```bash
python -c "
import pandas as pd
df = pd.read_csv('logs/eval_summary.csv').set_index('metric')
print(f\"Time/Object : {df.loc['total_time_per_object_sec','mean']:.2f} ± {df.loc['total_time_per_object_sec','std']:.2f} s\")
print(f\"Cov@2mm     : {df.loc['coverage@2mm','mean']:.1f} ± {df.loc['coverage@2mm','std']:.1f} %\")
print(f\"Cov@5mm     : {df.loc['coverage@5mm','mean']:.1f} ± {df.loc['coverage@5mm','std']:.1f} %\")
print(f\"Cov@10mm    : {df.loc['coverage@10mm','mean']:.1f} ± {df.loc['coverage@10mm','std']:.1f} %\")
"
```

## 13. 시간 예산 요약

| 단계 | 시간 |
| --- | ---: |
| 환경 setup (1~7) | ~30~60분 |
| DexGraspNet 데이터 다운로드 | 30~60분 |
| 데이터 변환 (8) | ~10분 |
| 학습 (10) | ~3.5h |
| GT sanity (11) | 1분 |
| 본 평가 (12) | ~30분 |
| **총** | **~5~6시간** |

## 14. 핵심 함정 정리

이 가이드를 따르면 자동으로 회피되지만, 직접 환경 만들 때 알아두면 좋음:

  * **Python 3.7 쓰지 말 것** → 3.10 사용 (pickle5 / distutils / safetensors 충돌 회피).
  * **PyPI `pytorch_kinematics` 쓰지 말 것** → DexGraspNet 동봉 버전 사용 (`build_chain_from_mjcf`).
  * **`numpy 2.x` 쓰지 말 것** → `numpy<2` 강제 (torch 2.1 ABI).
  * **`pickle5` 쓰지 말 것** → stdlib `pickle`만 (multiprocessing pickle 충돌).
  * **`TORCH_CUDA_ARCH_LIST` 는 sitecustomize.py에 박기** → subprocess (pip)에 전달 안 되는 문제 회피.
  * **mesh를 centering 후 scale** → DexGraspNet 좌표계와 일치 (build script에 이미 적용).
  * **multi-worker 변환은 spawn 컨텍스트** → fork 시 CUDA init 충돌 (이미 적용).
  * **`--force_cuda_workers` 쓰지 말 것** → single GPU에서 worker contention/OOM (자동 CPU downgrade가 정답).

## 15. paper 본문 명시 권장 사항

```
Setup: PyTorch 2.1.2 / CUDA 11.8 / Python 3.10 / RTX 4090 24GB.

Data: 4876 train objects × 10 grasps/object subsample (~50K) and 97 held-out
test objects (3 missing from DexGraspNet snapshot). Mesh centered before
scaling, following DexGraspNet's grasp generation convention.

Architecture: CMTDiffusion network with custom modules (PointnetKnnFPModule,
FeatureMapModule, Mlp_plus_t_emb) re-implemented in pure PyTorch since the
original CUDA source was not released.

Training: 100 epochs, batch 24, Adam lr=1e-4 (~3.5h on single 4090).

Evaluation: 1000 grasps from 97 test objects; 100-step Adam recovery,
200K dense object surface samples for hand-side coverage @ 2/5/10 mm.
```

---

## 부록 A — 한 번에 실행하는 setup script

```bash
#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK:-~/cmt_repro}
USERNAME=${1:-<your-username>}    # GitHub user name as first arg

mkdir -p $WORK && cd $WORK

# 1. clone
[ -d cmtdiffusion ] || git clone -b feature/dexgrasp-adaptation \
    git@github.com:$USERNAME/cmtdiffusion.git
[ -d DexGraspNet ] || git clone https://github.com/PKU-EPIC/DexGraspNet.git

cd cmtdiffusion
mkdir -p data
[ -L data/DexGraspNet ] || ln -sf $WORK/DexGraspNet data/DexGraspNet

# 2. DexGraspNet 데이터: 수동으로 받기 (README의 gdown ID)
echo "[!] Manually download DexGraspNet's meshdata.tar.gz and dexgraspnet.tar.gz"
echo "    into $WORK/DexGraspNet/data/ , then untar them."
read -p "Press Enter once done..."

# 3. env
conda create -n cmtdiff python=3.10 -y || true
source $(conda info --base)/etc/profile.d/conda.sh
conda activate cmtdiff

mkdir -p $CONDA_PREFIX/etc/conda/activate.d
cat > $CONDA_PREFIX/etc/conda/activate.d/cmt_env.sh << 'EOF'
export SETUPTOOLS_USE_DISTUTILS=stdlib
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
EOF
source $CONDA_PREFIX/etc/conda/activate.d/cmt_env.sh

cat > $CONDA_PREFIX/lib/python3.10/site-packages/sitecustomize.py << 'EOF'
import os
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0;8.6')
os.environ.setdefault('NVCC_PREPEND_FLAGS', '-allow-unsupported-compiler')
EOF

# 4. packages
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu118
pip install "numpy<2" --force-reinstall
pip install scipy trimesh open3d pyyaml tqdm pandas transforms3d \
            termcolor einops urdf-parser-py plotly
pip install -e $WORK/DexGraspNet/thirdparty/pytorch_kinematics

# 5. pointnet2_ops
[ -d /tmp/Pointnet2_PyTorch ] || git clone \
    https://github.com/erikwijmans/Pointnet2_PyTorch.git /tmp/Pointnet2_PyTorch
cd /tmp/Pointnet2_PyTorch/pointnet2_ops_lib
pip install . --no-cache-dir --no-build-isolation

# 6. cmtdiffusion 본체
cd $WORK/cmtdiffusion
pip install -e .

echo "[OK] Setup complete. Next:"
echo "  cd $WORK/cmtdiffusion"
echo "  python scripts/build_dexgrasp_cmtdiff_dataset.py --help"
echo "  (then follow SETUP.md sections 8 ~ 12)"
```

저장 후 실행:

```bash
chmod +x setup.sh
./setup.sh <your-github-username>
```

## 부록 B — Trouble-shooting

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| `nvcc fatal: Unsupported gpu architecture 'compute_37'` | env 변수가 subprocess에 전달 안 됨 | sitecustomize.py 등록 (단계 6) |
| `Unsupported GNU version! gcc versions later than 13` | gcc 14+ 시스템 | `NVCC_PREPEND_FLAGS=-allow-unsupported-compiler` 또는 conda gcc 11 |
| `module 'pytorch_kinematics' has no attribute 'build_chain_from_mjcf'` | PyPI 최신 버전 | DexGraspNet 동봉 버전 install (단계 5) |
| `ValueError: Unknown CUDA arch (8.9)` | torch 1.x로 4090 빌드 시도 | torch 2.x 사용 (단계 4) |
| `_pickle.PicklingError: Can't pickle UnpicklingError` | pickle5 namespace 충돌 | stdlib pickle만 사용 (이미 dataset.py에서 처리) |
| `CUDA error: device-side assert (indexSelectLargeIndex)` | class index out of bounds | `intent=0`, `num_class=1` (이미 처리) |
| `RuntimeError: expected input[B, 192, ...] to have 128 channels` | shim의 KnnFP concat 패턴 | `mlp1`은 interp만, `mlp2`에서 skip concat (이미 처리) |
| `CUDA out of memory` 학습 중 | batch 너무 큼 | `batch_size: 8` 로 낮춤 |
| 평가 GT sanity에서 cov@10mm < 30% | mesh 좌표계 mismatch | `sample_object_surface` centering 적용 (이미 처리) |
| 변환이 progress 안 보이고 멈춘 듯 | spawn worker 부팅 중 (~30~90s) | 그냥 기다림, ps 로 worker 확인 |

문제 발생 시 위 표 먼저 확인. 그래도 모르면 학습 로그 마지막 30줄 + GPU
상태 (`nvidia-smi`) + env 변수 (`echo $TORCH_CUDA_ARCH_LIST`) 같이 첨부해서
이슈 만들면 진단 가능.
