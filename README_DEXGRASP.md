# CMTDiffusion × DexGraspNet 재현 가이드

이 문서는 CMTDiffusion(`https://cmtdiffusion.github.io`) 모델 구조를 그대로
유지하면서, **DexGraspNet** 데이터로 학습 → 추론 → 평가까지 수행하는 방법을
정리한 것이다. 100개 held-out object에 대한 두 metric을 paper-quality로
뽑는 것이 목표이다.

  1. **object 1개당 inference time** (contact-map diffusion + 200-step
     ShadowHand pose recovery, CUDA-synced).
  2. **contact coverage @ 2 mm / 5 mm / 10 mm** — recovered hand surface
     points 기준으로 object surface까지 nearest distance가 임계값 이내인
     hand point의 비율 (%).

CMTDiffusion 논문은 task-aware 모델이지만, DexGraspNet에는 자연어 task가
없으므로 본 재현은 task-agnostic 변형으로 진행한다 (config에서
`include_language_feature=false`, `num_class=1`). 이 변형은 논문 Table 1의
task-agnostic 비교와 같은 설정이다.

---

## 0. 디렉터리 결정

이미 만들어둔 워크스페이스 기준으로 다음 구조를 권장한다.

```
/Users/gimminseob/dev/CVLab/hand/
├── cmtdiffusion/           # ← 본 레포
│   ├── data/
│   │   └── DexGraspNet     # ← 심볼릭 링크 (다음 단계에서 만든다)
│   ├── exps/
│   │   └── cmtdiff_dexgrasp/
│   │       ├── checkpoints/
│   │       └── eval/
│   └── scripts/
└── DexGraspNet/            # PKU-EPIC/DexGraspNet 레포
    └── grasp_generation/
        ├── data/
        │   ├── dexgraspnet/   *.npy (혹은 dataset/, graspdata/)
        │   └── meshdata/
        └── mjcf/
            ├── shadow_hand_wrist_free.xml
            ├── meshes/
            ├── contact_points.json
            └── penetration_points.json
```

심볼릭 링크 만드는 예시 (한 번만):

```bash
cd /Users/gimminseob/dev/CVLab/hand/cmtdiffusion
mkdir -p data
ln -s /Users/gimminseob/dev/CVLab/hand/DexGraspNet data/DexGraspNet
```

이 후 `--dexgrasp_root data/DexGraspNet` 또는
`/Users/gimminseob/dev/CVLab/hand/DexGraspNet` 둘 다 사용 가능.

---

## 1. 환경 세팅

CMTDiffusion 공식 안내(Ubuntu 22.04 / Python 3.7 / PyTorch 1.9.1+cu111)와
DexGraspNet HandModel을 같이 쓰기 위해 권장 환경:

```bash
conda create -n cmtdiff python=3.7 -y
conda activate cmtdiff
pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
    -f https://download.pytorch.org/whl/torch_stable.html
pip install numpy open3d termcolor tqdm einops transforms3d==0.3.1 \
    pickle5 transformers pyyaml trimesh scipy pandas
# DexGraspNet HandModel deps
pip install plotly urdf-parser-py pytorch_kinematics

# CMTDiffusion CUDA ops
cd /Users/gimminseob/dev/CVLab/hand/cmtdiffusion
sh compile.sh
```

> 일부 시스템에서는 `pickle5`가 빌드 실패할 수 있다.
> 우리는 `dataset.py`에서 `pickle`로 fallback하도록 이미 패치해두었다.

---

## 2. 데이터셋 변환 (DexGraspNet → CMTDiffusion 포맷)

`scripts/build_dexgrasp_cmtdiff_dataset.py`가 다음을 수행한다.

  * 100개 yaml object → `test/` (object instance held-out)
  * 그 외 모든 DexGraspNet object → `train/`
  * grasp 단위로 ShadowHand FK → object-side contact map (binary @ 2 mm)
  * `three_info.pkl` 저장 (CMTDiffusion `dataset.py`가 기대하는 필드 +
    DexGraspNet GT qpos 보존).

```bash
python scripts/build_dexgrasp_cmtdiff_dataset.py \
    --dexgrasp_root data/DexGraspNet \
    --test_yaml     /Users/gimminseob/Library/Application\ Support/Claude/local-agent-mode-sessions/.../uploads/new_train_random100.yaml \
    --out_root      data/dexgrasp_cmtdiff \
    --npoints       2048 \
    --threshold_mm  2.0 \
    --n_surface_points 4096
```

옵션:

  * `--soft_sigma_mm 4.0` : binary 대신 soft contact `exp(-d/σ)` 사용.
  * `--max_grasps_per_obj 50` : object당 grasp 수를 제한 (debug/sanity).
  * `--max_train_objects 500` : train object 수 제한 (debug; paper에선 사용 X).
  * `--test_only` / `--train_only` : 한쪽만 변환.
  * `--device cpu` : GPU 없는 환경에서 (느림).
  * `--use_hand_model_lite` : pytorch3d 없이 DexGraspNet의 lite HandModel을 사용.
  * `--num_workers N` : object 단위 멀티프로세스. lite + CPU 조합에서 코어 수만큼 거의 선형 가속.

### 속도 최적화 적용 사항

  * **mesh 캐싱** : 같은 object_code의 grasps가 mesh를 1회만 load. CoACD `decomposed.obj` load (50~200ms)가 grasp당 0.2초 → **수 시간 절약**.
  * **batched FK** : 한 object의 모든 grasp를 stack해서 `set_parameters`에 한 번에 → CUDA launch 횟수 ↓, GPU 활용률 ↑.
  * **GPU contact map** : `--device cuda`이면 `torch.cdist`로 nearest distance 계산. 작은 N에서도 scipy KD-tree보다 5x 빠름.
  * **Lite mode 가속 path** : `HandModelMJCFLite.get_trimesh_data(i)`를 batch index 별로 직접 호출 (helper의 universal mesh fallback 우회).
  * **Multiprocessing (`--num_workers N`)** : object-level 병렬. 예: 16 코어 + lite + CPU 조합에서 ~10x 가속 가능.

권장 설정:

```bash
# CPU + lite (안정적, 멀티코어 최대 활용)
python scripts/build_dexgrasp_cmtdiff_dataset.py \
    --dexgrasp_root data/DexGraspNet \
    --test_yaml     assets/new_train_random100.yaml \
    --out_root      data/dexgrasp_cmtdiff \
    --use_hand_model_lite \
    --device cpu \
    --num_workers 16

# CUDA + lite (GPU FK + GPU contact map; num_workers는 1로)
python scripts/build_dexgrasp_cmtdiff_dataset.py \
    --dexgrasp_root data/DexGraspNet \
    --test_yaml     assets/new_train_random100.yaml \
    --out_root      data/dexgrasp_cmtdiff \
    --use_hand_model_lite \
    --device cuda \
    --num_workers 1
```

완료되면 `data/dexgrasp_cmtdiff/index.json`에 train/test object 수,
grasp 수, threshold가 기록된다. 이 값을 먼저 확인.

---

## 3. Config 수정

`configs/CMTDIFF_DEXGRASP.json`를 열고 다음만 본인 환경으로 바꾼다.

```json
"dataset_config": {
    "data_dir": "/Users/gimminseob/dev/CVLab/hand/cmtdiffusion/data/dexgrasp_cmtdiff",
    "batch_size": 24,
    "eval_batch_size": 8,
    "num_workers": 4,
    ...
}
```

  * 24×3090 기준 `batch_size=56` (논문 implementation detail). RTX 4090
    24GB 단일 GPU면 24~32 권장.
  * `obj_lst`은 비워두면 모든 object를 사용한다.
  * `include_language_feature=false`, `num_class=1`은 그대로 둔다 (DexGraspNet
    setup의 핵심).

---

## 4. 학습

```bash
python train.py --dataset CMTDIFF_DEXGRASP
```

내부적으로 `dataset.build_dataset(...)`이 `DexGraspCMTDataset`을 생성하고,
template은 같은 object_code 안의 다른 grasp가 자동 선택된다. 학습 checkpoint는
config의 `train_config.output_directory` 아래 저장된다 (기본
`exps/cmtdiff_dexgrasp/checkpoints/pointnet_ckpt_best.pkl`).

논문 implementation detail: `T=1000`, Adam, lr=2e-4, batch 56,
2× RTX 3090, ~500 epoch.

---

## 5. 평가 (test split의 100 object)

`scripts/eval_dexgrasp.py` 한 방으로 다음을 수행한다.

  1. CMTDiffusion 으로 contact map 샘플링 (CUDA-sync timing).
  2. `HandPoseRecoverer` (200-step Adam) 으로 ShadowHand qpos 복구.
  3. 객체 mesh 200k 샘플링 → hand-side coverage @ 2/5/10 mm.
  4. per-sample CSV + summary CSV 저장. 옵션으로 npz 저장.

```bash
python scripts/eval_dexgrasp.py \
    --config         configs/CMTDIFF_DEXGRASP.json \
    --model_path     exps/cmtdiff_dexgrasp/checkpoints/pointnet_ckpt_best.pkl \
    --dexgrasp_root  data/DexGraspNet \
    --eval_yaml      /path/to/new_train_random100.yaml \
    --out_csv        exps/cmtdiff_dexgrasp/eval/per_sample.csv \
    --out_summary_csv exps/cmtdiff_dexgrasp/eval/summary.csv \
    --save_npz_dir   exps/cmtdiff_dexgrasp/eval/npz/ \
    --recover_mode   predicted \
    --n_recover_steps 200 \
    --warmup 2
```

중요한 옵션:

  * `--recover_mode predicted` (기본): paper main 결과.
    predicted contact map → 200-step Adam → recovered hand pose.
  * `--recover_mode gt_qpos`: 디버깅 sanity check 전용.
    DexGraspNet GT qpos를 그대로 FK해서 얻은 hand surface points로 coverage만
    계산. **paper table에는 절대 사용하지 말 것.**
  * `--step 50` : DDIM 가속 (sampling step < T이면 자동 hybrid sampling).
  * `--warmup 2` : 첫 N batch는 timing에서 제외 (CUDA timing best practice).
  * `--max_samples 50` : 빠른 sanity check용.

출력 CSV columns (per-sample):

| column | 의미 |
| --- | --- |
| `map_generation_time_per_object_sec` | diffusion sampling 시간 / batch |
| `grasp_recovery_time_per_object_sec` | 200-step Adam optimization 시간 |
| `total_time_per_object_sec` | 위 둘 합 |
| `coverage@2mm` / `5mm` / `10mm` | hand-side coverage (%) |
| `mean_dist_mm` / `median_dist_mm` | hand→object 평균/중앙값 거리 |

`summary.csv`는 metric별 mean/std/p50/p90 집계를 제공한다.

---

## 6. Standalone coverage (이미 저장된 hand_points용)

```bash
# 단일 hand_points npy
python scripts/eval_contact_coverage.py single \
    --hand_points outputs/sample_000001.npy \
    --object_mesh data/DexGraspNet/data/meshdata/core/bottle-XXX/coacd/decomposed.obj \
    --object_scale 0.08 --unit m --out coverage.csv

# eval_dexgrasp.py가 저장한 npz 디렉터리 일괄 평가
python scripts/eval_contact_coverage.py batch \
    --npz_dir       exps/cmtdiff_dexgrasp/eval/npz/ \
    --dexgrasp_root data/DexGraspNet \
    --eval_yaml     /path/to/new_train_random100.yaml \
    --out           exps/cmtdiff_dexgrasp/eval/coverage_batch.csv
```

---

## 7. 보고용 metric 정의 (그대로 paper 본문에 사용 가능)

> **Time/Object.** Wall-clock time required to generate one ShadowHand grasp
> for one object, broken down into (i) contact-map diffusion sampling and
> (ii) 200-step Adam pose recovery. CUDA synchronization is performed before
> and after each timed region; the first 2 batches are reserved as warm-up
> and excluded from the reported numbers.
>
> **Contact Coverage @ τ.** Following CMTDiffusion, we sample 200 000 points
> uniformly on the object surface and, for each ShadowHand surface point
> produced by FK on the recovered qpos, compute its nearest neighbor distance
> to that surface. Coverage @ τ is the percentage of hand points whose
> nearest distance is at most τ mm. We report τ ∈ {2, 5, 10}.

---

## 8. 자주 만나는 함정 (정확성 체크리스트)

  1. **단위.** DexGraspNet object는 m 단위, scale 적용 후에도 m. coverage는
     반드시 m → mm로 변환한 뒤 임계값과 비교 (`compute_object_contact_map`,
     `contact_coverage`에서 `unit="m"`로 처리됨).
  2. **euler axes.** DexGraspNet `qpos`의 `WRJRx/Ry/Rz`는 extrinsic XYZ
     (transforms3d `'sxyz'`). 본 레포 `dexgrasp_utils._euler_xyz_to_matrix`는
     이 convention으로 구현되어 있다. 다른 fork에서 `intrinsic XYZ`를 쓰면
     hand가 회전되어 나타난다.
  3. **rot6d 순서.** DexGraspNet HandModel은 `rot[:, :2].T.ravel()` 순서이다.
     `recover_handpose.rot6d_to_matrix` / `hand_pose_to_qpos`도 같은 convention.
  4. **template 누수.** `DexGraspCMTDataset`은 같은 object_code 안의 다른
     grasp를 template으로 쓴다. 학습/평가 모두 self-template (`template_mode=
     'self'`)로 두면 condition_loss가 0에 가까워 모델이 성능 신호를 받지
     못한다.
  5. **CUDA timing.** 반드시 `torch.cuda.synchronize()`를 timing 전후로
     호출해야 한다 (이미 `eval_dexgrasp.py`에서 처리).
  6. **GT qpos는 paper 결과 아님.** `--recover_mode gt_qpos`는 디버깅
     전용이다. paper table에는 `--recover_mode predicted` 결과만 사용한다.
  7. **dense object sampling 수.** `--n_obj_dense_points 200000`이 paper와
     동일한 standard. 너무 작으면 coverage가 과대평가된다.

---

## 9. 빠른 sanity check (전체 학습 전에)

```bash
# 1) 데이터 변환을 50 grasp/object로 빠르게
python scripts/build_dexgrasp_cmtdiff_dataset.py \
    --dexgrasp_root data/DexGraspNet \
    --test_yaml     /path/to/new_train_random100.yaml \
    --out_root      data/dexgrasp_cmtdiff_smoke \
    --max_grasps_per_obj 5 \
    --max_train_objects 50 \
    --threshold_mm 2.0

# 2) 적당히 학습 (config의 n_epochs를 작게 임시 변경)

# 3) 50 sample만 평가
python scripts/eval_dexgrasp.py \
    --config         configs/CMTDIFF_DEXGRASP.json \
    --model_path     exps/cmtdiff_dexgrasp_smoke/checkpoints/pointnet_ckpt_best.pkl \
    --dexgrasp_root  data/DexGraspNet \
    --eval_yaml      /path/to/new_train_random100.yaml \
    --out_csv        exps/cmtdiff_dexgrasp_smoke/eval/per_sample.csv \
    --out_summary_csv exps/cmtdiff_dexgrasp_smoke/eval/summary.csv \
    --max_samples 50 --warmup 1
```

이 결과 CSV에서 `coverage@10mm`가 GT-qpos sanity (`--recover_mode gt_qpos`)
대비 너무 낮으면 (예: GT가 80%인데 predicted가 5% 등) 보통 학습 부족이거나
template 선택이 잘못된 경우이다.
