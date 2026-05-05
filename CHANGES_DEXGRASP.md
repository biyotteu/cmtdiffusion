# CMTDiffusion → DexGraspNet 수정 내역 (Change Log)

이 문서는 원본 CMTDiffusion 레포(OakInk/CapGrasp 기반)에서 DexGraspNet
지원을 위해 **어떤 파일을, 어디를, 왜** 수정했는지 정리한다.
모든 변경은 **기존 OakInk 흐름을 깨지 않는 방향**으로 추가됐다 — 기본
`--dataset CMTDIFF`로 실행하면 원래 동작 그대로이고, `--dataset
CMTDIFF_DEXGRASP` 분기일 때만 새 코드가 동작한다.

`git diff --stat HEAD` 기준 수정 요약:

```
dataset.py | 217 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++-
eval.py    |  11 +++-
train.py   |  11 +++-
3 files changed, 233 insertions(+), 6 deletions(-)
```

신규 파일:

```
configs/CMTDIFF_DEXGRASP.json
scripts/__init__.py
scripts/dexgrasp_utils.py
scripts/build_dexgrasp_cmtdiff_dataset.py
scripts/recover_handpose.py
scripts/eval_dexgrasp.py
scripts/eval_contact_coverage.py
README_DEXGRASP.md
CHANGES_DEXGRASP.md            ← 이 문서
```

---

## 1. 수정된 기존 파일

### 1.1 `dataset.py` (수정)

원본은 `OakInkShape` 폴더 구조(`oakink-shape/oakink_three_v2/...`)에 강하게
묶여 있어서 DexGraspNet에 그대로 쓸 수 없다. 그래서 두 가지를 했다.

#### (a) Pickle import fallback

```diff
- import pickle5 as pkl
+ try:
+     import pickle5 as pkl  # legacy CMTDiffusion env
+ except ImportError:
+     import pickle as pkl
```

  * **이유**: 일부 시스템에서 `pickle5` 빌드가 실패한다. CMTDiffusion이
    기본적으로 protocol 5를 쓰지 않기 때문에 표준 `pickle`로 fallback해도
    동작에 영향 없음.
  * **위치**: `dataset.py` 상단 import 블록.

#### (b) `DexGraspCMTDataset` 클래스 추가

```python
class DexGraspCMTDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, categories=None, mode='train', use_cache=False,
                 use_language=False, template_mode='same_object', seed=42): ...
```

  * **위치**: `dataset.py` 하단 (`ContactDataset` 정의 직후).
  * **온디스크 layout**: `<data_dir>/{train,test}/<object_code>/<scale_label>/<grasp_idx>/three_info.pkl`
  * **mode 매핑**: `'train' → train/`, `'test'/'testval'/'val' → test/`.
    OakInk와 달리 별도 `iccvtest_three_v2` subdir을 두지 않고, eval 세트는
    빌드 단계에서 분리된다.
  * **template 선택**: 기본 `same_object` 모드. 같은 `object_code`의 다른
    grasp 중 하나를 deterministic random으로 골라 `raw_obj_*` 채움 (논문의
    "template object"에 해당). 디버그용 `template_mode='self'` 옵션 존재.
  * **언어 feature**: DexGraspNet에 자연어 task가 없으므로 `caption_features`는
    `(1, 10)` 더미 zeros로 채움. `include_language_feature=false`일 때
    네트워크가 무시하도록 config 측에서 보장됨.
  * **intent**: 항상 `1` (dummy). `num_class=1` config에서 무해.
  * **추가 키**: `object_code`, `scale`, `grasp_idx`, `pkl_path`를 dict에
    함께 실어서 `eval_dexgrasp.py`가 per-sample 식별/원본 pkl 재로드를
    가능하게 했다. 학습 경로(`split_data`)는 이 키들을 보지 않으므로 영향
    없음.

#### (c) `build_dataset` factory 추가

```python
def build_dataset(name, data_dir, categories=None, mode='train',
                  use_cache=False, use_language=False, **kwargs):
    if name in ('CMTDIFF', 'OAKINK', 'OAKINKSHAPE', ''):
        return ContactDataset(...)
    if name in ('CMTDIFF_DEXGRASP', 'DEXGRASP', 'DEXGRASPNET'):
        return DexGraspCMTDataset(...)
    raise ValueError(...)
```

  * **이유**: `train.py` / `eval.py`가 dataset 분기를 더럽히지 않도록
    factory 한 곳에 모음. 이름은 config의 `dataset_name` 키를 본다.

---

### 1.2 `train.py` (수정)

import에 `build_dataset`을 추가하고, 데이터로더 생성 부분을 한 줄
factory 호출로 바꿨다.

```diff
- from dataset import ContactDataset
+ from dataset import ContactDataset, build_dataset
...
-     dataset = ContactDataset(data_dir=dataset_config['data_dir'],
-                              categories=dataset_config['obj_lst'],
-                              mode='train', use_language=use_language)
+     dataset_name = config.get("dataset_name", "CMTDIFF")
+     dataset = build_dataset(
+         name=dataset_name,
+         data_dir=dataset_config['data_dir'],
+         categories=dataset_config.get('obj_lst'),
+         mode='train',
+         use_language=use_language,
+     )
```

  * **호환성**: `config`에 `dataset_name`이 없으면 기본값 `'CMTDIFF'`이므로
    원래 OakInk 학습 흐름이 그대로 유지된다.
  * **추가된 줄 수**: 11.

---

### 1.3 `eval.py` (수정)

`train.py`와 동일한 패턴으로 한 줄 factory 호출로 교체.

```diff
- from dataset import ContactDataset
+ from dataset import ContactDataset, build_dataset
...
-     dataset = ContactDataset(data_dir=dataset_config['data_dir'],
-                              categories=dataset_config['obj_lst'],
-                              mode='testval', use_language=use_language)
+     dataset_name = config.get("dataset_name", "CMTDIFF")
+     dataset = build_dataset(
+         name=dataset_name,
+         data_dir=dataset_config['data_dir'],
+         categories=dataset_config.get('obj_lst'),
+         mode='testval',
+         use_language=use_language,
+     )
```

  * `eval.py`는 OakInk-스타일 시각화 (`save_split`, `save_combine`,
    `save_middle`)를 위해 그대로 두었다. DexGraspNet 평가는 별도 스크립트
    (`scripts/eval_dexgrasp.py`)에서 진행한다.
  * **추가된 줄 수**: 11.

---

## 2. 신규 파일

### 2.1 `configs/CMTDIFF_DEXGRASP.json`

OakInk용 `CMTDIFF.json`을 base로, DexGraspNet에 맞춰 다음을 변경:

| 키 | OakInk(원본) | DexGraspNet(이 파일) | 이유 |
| --- | --- | --- | --- |
| 최상단 `dataset_name` | (없음) | `"CMTDIFF_DEXGRASP"` | factory 분기 키 |
| `pointnet_config.include_language_feature` | `true` | `false` | DexGraspNet 자연어 task 없음 |
| `pointnet_config.num_class` | `16` | `1` | intent label 단일 (dummy) |
| `train_config.dataset` | `"CMTDIFF"` | `"CMTDIFF_DEXGRASP"` | argparse 일관성 |
| `train_config.output_directory` | `./exps/cmtdiff_mug/...` | `./exps/cmtdiff_dexgrasp/...` | 폴더 분리 |
| `test_config.model_path` / `save_dir` | mug 폴더 | `cmtdiff_dexgrasp/...` | 폴더 분리 |
| `dataset_config.data_dir` | `/PATH/TO/.../CapGrasp/` | `/PATH/TO/dexgrasp_cmtdiff` | 변환 결과 폴더 |
| `dataset_config.obj_lst` | `["mug"]` | `[]` | 모든 object 사용 |
| `dataset_config.test_trainset_during_eval` | `true` | `false` | held-out 평가 |

`pointnet_config`의 architecture 블록 (npoint/radius/nsample/feature_dim
계열)은 **하나도 건드리지 않았다**. CMTDiffusion network capacity는 paper
그대로 유지.

---

### 2.2 `scripts/dexgrasp_utils.py`

**한 줄 요약**: DexGraspNet 측 데이터 → numpy 변환에 필요한 순수
유틸리티의 모음 (torch 의존 최소).

함수 이름과 의도:

  * `parse_eval_yaml(path) → {yaml_key: [scale, ...]}`: 첨부된
    `new_train_random100.yaml` 같은 파일을 dict로 읽음.
    검증 결과 100 keys / 102 (object, scale) pairs 정상 파싱
    (`bottle-a87fc2164d...`, `Car-da496ba5...` 객체가 multi-scale).
  * `yaml_key_variants(key) → [...]`: `'core/cellphone-xxxx'` →
    `['core/cellphone-xxxx', 'core-cellphone-xxxx', 'cellphone-xxxx']`
    경로 검색 robustness.
  * `find_grasp_npy / find_mesh`: DexGraspNet 다양한 disk layout
    (`data/dexgraspnet`, `data/dataset`, `data/graspdata`,
    `grasp_generation/data/...`)을 한 번에 시도.
  * `list_all_grasp_object_codes(root)`: train split을 만들 때 사용 — root
    아래의 모든 grasp .npy 의 stem 목록.
  * `object_code_to_yaml_key(code)`: 'core-' / 'sem-' 등 prefix 인식해서
    yaml 형태(`core/cellphone-xxxx`)로 역변환.
  * `add_dexgrasp_to_syspath(root)` / `load_hand_model(root, ...)`:
    DexGraspNet `grasp_generation`을 `sys.path`에 임시 추가하고
    `utils.hand_model.HandModel`을 import → ShadowHand FK 인스턴스 반환.
    asset 누락 시 명시적 에러.
  * `_euler_xyz_to_matrix(rx,ry,rz)`: transforms3d `'sxyz'` (extrinsic XYZ)
    convention을 numpy로 직접 구현 — `Rz @ Ry @ Rx`. paper-grade 검증
    완료 (50 random 케이스 round-trip max err `1.06e-7`).
  * `matrix_to_rot6d(mat)`: DexGraspNet HandModel 입력과 동일한
    `mat[:,:2].T.ravel()` 순서.
  * `qpos_to_hand_pose(qpos, joint_names)`: DexGraspNet grasp dict →
    `(3+6+n_dofs,)` HandModel 입력 텐서.
  * `sample_object_surface(mesh_path, scale, npoints, seed)`: trimesh로
    surface point + face-normal 샘플링. CoACD `decomposed.obj`처럼 Scene으로
    로드되는 케이스도 `mesh.dump(concatenate=True)`로 처리.
  * `compute_object_contact_map(obj_pts, hand_pts, threshold_mm, unit, soft_sigma_mm)`:
    object-side per-point contact (binary 또는 `exp(-d/σ)` soft).
  * `contact_coverage(hand_pts, obj_dense, thresholds_mm, unit)`:
    paper 정의의 hand-side coverage @ τ. m→mm 단위변환을 명시적으로 수행.

---

### 2.3 `scripts/build_dexgrasp_cmtdiff_dataset.py`

DexGraspNet → CMTDiffusion 학습 포맷 변환기. 핵심 동작:

  1. `--test_yaml` 의 100 object_code → **test split**.
  2. DexGraspNet root에서 발견되는 그 외 모든 object → **train split**.
     (`list_all_grasp_object_codes` 결과에서 yaml에 등장하는 키를
     슬래시/하이픈 양쪽 형태로 모두 제외.)
  3. 각 grasp `(scale, qpos)`마다:
     a. mesh load + scale 적용 + `npoints=2048` surface sampling
     b. ShadowHand HandModel FK → hand surface points
     c. KD-tree로 object-side contact map (binary @ 2mm 기본)
     d. `three_info.pkl` 저장 (CMT 필요 필드 + DexGraspNet GT
        `qpos`/`scale`/`hand_pose`/`hand_points` 보존, 평가 단계에서 사용)
  4. 끝나면 `index.json`에 `train_objects / test_objects / threshold_mm /
     n_train_grasps / n_test_grasps` 메타 기록.

CLI 옵션 중 paper-실행에 중요한 것:

  * `--threshold_mm 2.0` (기본). 학습 supervision의 contact 정의.
  * `--soft_sigma_mm` (옵션). soft contact map 시 사용.
  * `--max_grasps_per_obj` / `--max_train_objects`: smoke test 전용.
    paper run에서는 사용하지 않는다.
  * `--test_only` / `--train_only`: 분리 변환.

세부적인 정확성 포인트:

  * `scale_label(0.06) = "s0060"` 같이 정수화한 string으로 디렉터리
    이름을 정해서, 같은 object의 multi-scale grasp가 충돌하지 않게 분리.
  * yaml의 한 object에 여러 scale이 있으면 `grasp_matches_scale`로 그
    scale에 해당하는 grasp만 골라 저장.
  * mesh sampling RNG seed = `args.seed + i*10007`으로 reproducibility 확보.

---

### 2.4 `scripts/recover_handpose.py`

논문 §3.4 (Grasp Generation) 의 200-step 최적화에 해당하는 모듈.

**클래스**:

  * `RecoveryConfig` (dataclass): `n_steps=200`, `lr=1e-2`,
    `contact_threshold=0.5`, `w_contact=1.0`, `w_obj_pen=100.0`,
    `w_self_pen=10.0`, `w_reg=1e-3`, `init_mode='contact_centroid'` …
  * `HandPoseRecoverer(hand_model, cfg)`:
      * `_initial_hand_pose(...)` — translation = contact-weighted
        centroid + 5 cm `+z` offset, rotation = identity (rot6d), joint
        = mid-of-limits + Gaussian jitter. `init_mode='gt'`이면 ground
        truth로 warm-start.
      * `recover(obj_points, contact_map, obj_normals, gt_hand_pose=None)` —
        Adam 최적화 200 step. **CUDA sync로 wallclock 별도 측정**.
        반환: hand_pose, hand_points, qpos, losses, wallclock_sec.
      * `from_gt_qpos(gt_qpos)` — paper 결과 아님(디버그 sanity 전용).
        FK만 수행.
      * `hand_pose_to_qpos(hand_pose)` — Gram–Schmidt rot6d→matrix→
        extrinsic-XYZ Euler 역변환 (round-trip 검증 완료).

**손실 항목**:

  | 기호 | 정의 | weight |
  | --- | --- | --- |
  | `L_contact` | `min_j ‖p_i − h_j‖²` over `M_pred(p_i) > τ` (positive contact만) | 1.0 |
  | `L_obj_pen` | object normal 기준 inside half-space 침투량 (signed) | 100.0 |
  | `L_self_pen` | `HandModel.self_penetration()` (없으면 0으로 fallback) | 10.0 |
  | `L_reg`     | `‖joints − joint_mean‖²` (neutral pose prior) | 1e-3 |
  | `L_lim`     | joint limit barrier (ReLU² 양쪽) | 1e-3 |

**API discovery 방어**: HandModel 변형(`joints_lower/upper`,
`joint_lower/upper`, `joints_min/max`)이 어떤 이름이어도 자동 감지하고,
모두 없으면 `[-1.5, 1.5]` 기본 범위로 fallback.

---

### 2.5 `scripts/eval_dexgrasp.py`

이 스크립트가 **paper의 두 메트릭을 한 번에 뽑는 진입점**이다.

per-sample loop:

  1. CMTDiffusion `sampling()` / `sampling_hybrid()` 로 contact map 예측.
     `step < T`이면 자동 hybrid (DDPM warm-up → DDIM tail).
     **CUDA sync로 `map_generation_time_per_object_sec` 측정**.
  2. `HandPoseRecoverer.recover(...)` 200 step. **CUDA sync로
     `grasp_recovery_time_per_object_sec` 측정**.
  3. yaml에서 mesh 경로를 찾아 200,000 점 dense surface sampling.
  4. `contact_coverage(...)` → `coverage@2mm`, `coverage@5mm`,
     `coverage@10mm`, `mean_dist_mm`, `median_dist_mm`, `min/max_dist_mm`.
  5. CSV 한 줄 + (옵션) per-sample npz 저장.

CSV columns (per-sample CSV):

```
sample_idx, object_code, scale, grasp_idx, re_match_id,
map_generation_time_per_object_sec,
grasp_recovery_time_per_object_sec,
total_time_per_object_sec,
n_recover_steps, recover_mode,
n_hand_points,
mean_dist_mm, median_dist_mm, min_dist_mm, max_dist_mm,
coverage@2mm, coverage@5mm, coverage@10mm
```

`summary.csv`는 metric별 mean/std/p50/p90 집계.

CLI 옵션 중 paper-실행에 중요한 것:

  * `--recover_mode predicted` (기본; **paper main**) vs
    `gt_qpos` (sanity check 전용).
  * `--n_recover_steps 200` (paper 명세).
  * `--n_obj_dense_points 200000` (coverage 정확도 표준).
  * `--coverage_thresholds_mm 2,5,10`.
  * `--warmup 2` — 처음 2 batch는 timing에서 제외.

---

### 2.6 `scripts/eval_contact_coverage.py`

이미 저장된 hand_points (`.npy` 또는 `eval_dexgrasp.py`가 만든 `.npz`)
만으로 coverage를 다시/단독으로 계산하는 standalone CLI.

서브커맨드:

  * `single` — `--hand_points`, `--object_mesh`, `--object_scale`로 한 쌍.
  * `batch`  — `--npz_dir`, `--dexgrasp_root`, `--eval_yaml`로 디렉터리
    일괄 평가 + 집계.

---

### 2.7 `scripts/__init__.py`

빈 파일. `python -m scripts.xxx` / 패키지 import 용.

---

### 2.8 `README_DEXGRASP.md`

데이터 위치(심볼릭 링크) → 환경 → 변환 → 학습 → 평가 → metric 정의 →
함정 체크리스트까지 단계별 실행 가이드.

---

## 3. 검증 결과 (paper-quality 정확성 체크)

| 항목 | 결과 |
| --- | --- |
| 8개 Python 파일 `py_compile` | 통과 |
| `new_train_random100.yaml` 파싱 | 100 keys / 102 (object,scale) pairs ✓ |
| `core/` `sem/` source prefix 인식 | ✓ |
| Euler→matrix→rot6d→matrix→Euler round-trip | 50 random 케이스 max err **1.06e-7** |
| `qpos_to_hand_pose` 출력 shape | `(3+6+n_dofs,)` = `(3+6+3,)=(12,)` (3 joint 더미 케이스) ✓ |
| `configs/CMTDIFF_DEXGRASP.json` `include_language_feature` | `false` ✓ |
| `configs/CMTDIFF_DEXGRASP.json` `num_class` | `1` ✓ |
| `dataset.py` 클래스 목록 | `['ContactDataset', 'DexGraspCMTDataset']` ✓ |
| `dataset.py` factory 함수 | `build_dataset` ✓ |
| 기존 OakInk 흐름 영향 | 없음 (default `dataset_name='CMTDIFF'`) ✓ |

---

## 4. 변경 요약 한 줄

> **OakInk 흐름은 그대로 두고, `dataset_name` 한 키로 분기되는
> DexGraspNet 어댑터 (변환기 + 데이터셋 + 200-step recovery + paper metric
> 평가)를 추가했다.**

  * 기존 코드 수정: 3 파일, +233 / −6 줄.
  * 신규 코드: scripts/ 5 파일 + config 1 + readme 2 = **8 파일**.
  * 호환성: `python train.py --dataset CMTDIFF` 와
    `python eval.py --dataset CMTDIFF`는 정확히 종전과 동일하게 동작.
