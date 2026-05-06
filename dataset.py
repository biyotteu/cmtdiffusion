import torch
import torch.nn as nn
import torch.nn.functional as F
import os
# Use stdlib pickle. Python 3.8+ has protocol 5 built-in, and importing
# pickle5 on Python 3.10 causes a UnpicklingError class-identity mismatch in
# multiprocessing IPC ("Can't pickle <class '_pickle.UnpicklingError'>").
import pickle as pkl
import re
from tqdm import tqdm
import json
import hashlib
import random
import numpy as np


class ContactDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, categories=['bottle'], mode='train', use_cache=False, use_language=False):
        self.data_dir = data_dir
        self.contact_dir = os.path.join(data_dir, "oakink-shape", "oakink_three_v2")
        if mode == 'test' or mode == 'testval':
            # Here is the test contact data path
            self.contact_dir = os.path.join(data_dir, "oakink-shape", "iccvtest/iccvtest_three_v2")

        self.caption_dir = os.path.join(data_dir, "CapGrasp", "captions", 'embeddings')
        self.categories = categories
        self.mode = mode # choice: ['train', 'val', 'test']
        self.name = 'OakInkShape'
        self.file_name = 'three_info' # previous: contact_info
        self.use_language = use_language
        assert mode in ['train', 'val', 'test', 'testval'], "mode should be in ['train', 'val', 'test']"
        if use_cache:
            cache_identifier_dict = {
                "version": 'v2',
                #"data_split": self.data_split,
                "mode": self.mode,
                "categories": self.categories,
                "file_name": self.file_name
                #"intent_mode": self.intent_mode
            }
            cache_identifier_raw = json.dumps(cache_identifier_dict, sort_keys=True)
            cache_identifier = hashlib.md5(cache_identifier_raw.encode("ascii")).hexdigest()
            cache_path = os.path.join(os.path.expanduser('~'), ".cache", self.name, 'v2',
                                      f"{cache_identifier}.pkl")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if os.path.exists(cache_path):
                print(f"{self.name} loading cache from {cache_path}")
                with open(cache_path, "rb") as p_f:
                    cache = pkl.load(p_f)
                self.grasp_list = cache["grasp_list"]
            else:
                self.grasp_list = self._prepare_data()
                cache = {"grasp_list": self.grasp_list}
                with open(cache_path, "wb") as f:
                    pkl.dump(cache, f)
                print(f"{self.name} cache saved to {cache_path}")
        else:
            self.grasp_list = self._prepare_data()

        self.len = len(self.grasp_list)
        print(f'Loading {self.len} grasp data from categories: {categories}...')
    
    def __getitem__(self, idx):
        grasp_item = self.grasp_list[idx]
        return grasp_item


    def _prepare_data(self):
        # region ===== filter with regex >>>>>
        grasp_list = []
        category_begin_idx = []
        category_data_num = {}
        seq_cat_matcher = re.compile(r"(.+)/(.{6})_(.{4})_([_0-9]+)/([\-0-9]+)")            
        for cat in tqdm(self.categories, desc="Process categories"):
            real_matcher = re.compile(rf"({cat}/(.{{6}})/.{{10}})/{self.file_name}\.pkl$")
            virtual_matcher = re.compile(rf"({cat}/(.{{6}})/.{{10}})/(.{{6}})/{self.file_name}\.pkl$")
            path = os.path.join(self.contact_dir, cat)
            category_begin_idx.append(len(grasp_list))
            for cur, dirs, files in os.walk(path, followlinks=False):
                dirs.sort()
                for f in files:
                    re_match = virtual_matcher.findall(os.path.join(cur, f))
                    is_virtual = len(re_match) > 0
                    re_match = re_match + real_matcher.findall(os.path.join(cur, f))
                    if len(re_match) > 0:
                        # ? regex should return : [(path, raw_oid, tag, [oid])]
                        assert len(re_match) == 1, "regex should return only one match"
                        obj_id = re_match[0][2] if is_virtual else re_match[0][1]
                        raw_obj_id = re_match[0][1]
                        
                        contact_path = os.path.join(self.contact_dir, re_match[0][0], obj_id, f'{self.file_name}.pkl')
                        raw_contact_path = os.path.join(self.contact_dir, re_match[0][0], raw_obj_id, f'{self.file_name}.pkl')

                        with open(contact_path, 'rb') as f:
                            contact_info = pkl.load(f)
                            obj_vn = contact_info['obj_vn']
                            data_split = contact_info['data_split']
                            intent_mode = contact_info['intent']
                            #if self.file_name == 'contact_info':
                            if 'three_oak' in self.contact_dir:
                                obj_contact_map = contact_info['object_contact_map']
                            elif self.file_name == 'three_info':
                                obj_verts = contact_info['obj_verts']
                                obj_contact = contact_info['contact_map'].reshape(-1, 1) # (n, 1)
                                obj_contact_map = np.concatenate((obj_verts, obj_contact), axis=-1) # (n, 4)
                            else:
                                raise ValueError("file_name should be in ['contact_info', 'three_info']")

                        # if data_split != self.mode:
                        #     continue

                        # load the language info
                        if self.use_language:
                            caption_path = os.path.join(self.caption_dir, re_match[0][0], obj_id, 'caption_feature.pkl')
                            with open(caption_path, 'rb') as f:
                                caption_info = pkl.load(f) 
                                caption_feature = caption_info['caption_feature'] # (n, 768) where n is the number of captions
                        else:
                            caption_feature = np.zeros((1, 10)) # just a placeholder
                        
                        with open(raw_contact_path, 'rb') as f:
                            raw_contact_info = pkl.load(f)
                            raw_obj_vn = raw_contact_info['obj_vn']
                            #if self.file_name == 'contact_info':
                            if 'three_oak' in self.contact_dir:
                                raw_obj_contact_map = raw_contact_info['object_contact_map']
                            elif self.file_name == 'three_info':
                                raw_obj_verts = raw_contact_info['obj_verts']
                                raw_obj_contact = raw_contact_info['contact_map'].reshape(-1, 1) # (n, 1)
                                raw_obj_contact_map = np.concatenate((raw_obj_verts, raw_obj_contact), axis=-1) # (n, 4)

                        grasp_item = {
                            "cate_id": cat,
                            "re_match_id": re_match[0][0],
                            "obj_id": obj_id,
                            "raw_obj_id": raw_obj_id,
                            "obj_contact": obj_contact_map,
                            "obj_vn": obj_vn,
                            "raw_obj_contact": raw_obj_contact_map,
                            "raw_obj_vn": raw_obj_vn,
                            "intent": int(intent_mode), # [1,2,3,4]
                            "caption_features": caption_feature
                        }
                        grasp_list.append(grasp_item)
                    
            category_data_num[cat] = len(grasp_list) - category_begin_idx[-1]
        # I want the data in each cat balance, just random remove some data from the highest cat
        for k in category_data_num.keys():
            print(f"Category {k} has {category_data_num[k]} data")
        # print total data num
        print(f"Total data num: {len(grasp_list)}")

        return grasp_list

    
    def __len__(self):
        return self.len


# ---------------------------------------------------------------------------
# DexGraspNet adaptation
# ---------------------------------------------------------------------------
class DexGraspCMTDataset(torch.utils.data.Dataset):
    """CMTDiffusion-compatible dataset built from DexGraspNet.

    Expected on-disk layout (produced by
    ``scripts/build_dexgrasp_cmtdiff_dataset.py``)::

        <data_dir>/
            index.json
            train/
                <object_code>/<scale_label>/<grasp_idx>/three_info.pkl
            test/
                <object_code>/<scale_label>/<grasp_idx>/three_info.pkl

    Each ``three_info.pkl`` provides at minimum
    ``obj_verts``, ``obj_vn``, ``contact_map``, ``data_split``, ``intent``.

    DexGraspNet has no language/task annotations, so we always emit a dummy
    caption tensor and intent label = 1. The model config must therefore set
    ``include_language_feature=False`` and ``num_class=1`` (see
    ``configs/CMTDIFF_DEXGRASP.json``).

    Template (raw_obj_*) selection follows the CMTDiffusion paper:
    we sample a *different* grasp instance of the *same object_code* as the
    template. ``template_mode='self'`` falls back to the same sample (useful
    for sanity checks/ablations).
    """

    def __init__(
        self,
        data_dir: str,
        categories=None,                 # accepted/ignored for API parity
        mode: str = "train",
        use_cache: bool = False,         # accepted/ignored
        use_language: bool = False,
        template_mode: str = "same_object",   # {'same_object', 'self'}
        seed: int = 42,
        max_per_object: int = 0,         # 0 = no cap; only applied to TRAIN split
    ):
        if mode in ("test", "testval", "val"):
            split = "test"
        elif mode == "train":
            split = "train"
        else:
            raise ValueError(f"unsupported mode: {mode}")

        self.data_dir = data_dir
        self.split = split
        self.mode = mode
        self.use_language = use_language
        self.template_mode = template_mode
        self.name = "DexGraspCMT"
        self._rng = random.Random(seed)

        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Expected DexGraspNet-CMT split directory: {split_dir}\n"
                "Did you run scripts/build_dexgrasp_cmtdiff_dataset.py first?"
            )

        # index every three_info.pkl under split_dir
        self._items = []                        # list[(pkl_path, object_code)]
        self._by_obj = {}                       # object_code -> list[pkl_path]
        for obj_code in sorted(os.listdir(split_dir)):
            obj_dir = os.path.join(split_dir, obj_code)
            if not os.path.isdir(obj_dir):
                continue
            for cur, _, files in os.walk(obj_dir):
                for f in files:
                    if f == "three_info.pkl":
                        p = os.path.join(cur, f)
                        self._items.append((p, obj_code))
                        self._by_obj.setdefault(obj_code, []).append(p)
        self._items.sort()
        for k in self._by_obj:
            self._by_obj[k].sort()

        if not self._items:
            raise RuntimeError(
                f"No three_info.pkl found under {split_dir}. "
                "Build the dataset first."
            )

        # If categories filter is provided, restrict by object_code prefix match.
        if categories is not None and len(categories) > 0:
            keep = []
            keep_by_obj = {}
            cats = [str(c).lower() for c in categories]
            for p, code in self._items:
                lc = code.lower()
                if any(c in lc for c in cats):
                    keep.append((p, code))
                    keep_by_obj.setdefault(code, []).append(p)
            if keep:
                self._items = keep
                self._by_obj = keep_by_obj

        # Per-object subsample (training only — keep eval untouched for fair metrics).
        n_full = len(self._items)
        if split == "train" and max_per_object and max_per_object > 0:
            sub_rng = random.Random(seed + 0xC0FFEE)
            sampled_items = []
            sampled_by_obj = {}
            for code in sorted(self._by_obj.keys()):
                paths = list(self._by_obj[code])
                if len(paths) > max_per_object:
                    paths = sub_rng.sample(paths, max_per_object)
                paths.sort()
                sampled_by_obj[code] = paths
                for p in paths:
                    sampled_items.append((p, code))
            self._items = sampled_items
            self._by_obj = sampled_by_obj
            print(f"[DexGraspCMT] subsampled to ≤{max_per_object} grasps/object "
                  f"({n_full} → {len(self._items)}, seed={seed + 0xC0FFEE})")

        self.len = len(self._items)
        print(f"[DexGraspCMT] split={split} mode={mode}: "
              f"{self.len} grasps from {len(self._by_obj)} objects "
              f"(template_mode={template_mode}).")

    def __len__(self):
        return self.len

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    @staticmethod
    def _load_pkl(path):
        with open(path, "rb") as f:
            return pkl.load(f)

    @staticmethod
    def _to_obj_contact(info):
        verts = np.asarray(info["obj_verts"], dtype=np.float32).reshape(-1, 3)
        contact = np.asarray(info["contact_map"], dtype=np.float32).reshape(-1, 1)
        if verts.shape[0] != contact.shape[0]:
            raise ValueError(
                f"obj_verts/contact_map length mismatch: {verts.shape} vs {contact.shape}"
            )
        return np.concatenate([verts, contact], axis=-1).astype(np.float32)

    def _select_template_path(self, idx, obj_code, target_path):
        if self.template_mode == "self":
            return target_path
        # default: 'same_object' — pick a different grasp of the same object
        cands = self._by_obj.get(obj_code, [])
        if len(cands) <= 1:
            return target_path
        # deterministic but item-dependent
        rng = random.Random(hash((idx, obj_code, target_path)) & 0xFFFFFFFF)
        choice = target_path
        for _ in range(8):
            choice = rng.choice(cands)
            if choice != target_path:
                break
        return choice

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        # Robust loader — if a pkl is corrupt, fall through to the next sample
        # rather than raising a pickle.UnpicklingError that the multiprocessing
        # IPC may struggle to serialize back to the main process.
        last_err = None
        n = len(self._items)
        for offset in range(n):
            j = (idx + offset) % n
            target_path, obj_code = self._items[j]
            try:
                info = self._load_pkl(target_path)
                obj_contact = self._to_obj_contact(info)                # (N, 4)
                obj_vn = np.asarray(info["obj_vn"], dtype=np.float32)   # (N, 3)
                template_path = self._select_template_path(j, obj_code, target_path)
                if template_path == target_path:
                    template_info = info
                else:
                    template_info = self._load_pkl(template_path)
                raw_obj_contact = self._to_obj_contact(template_info)
                raw_obj_vn = np.asarray(template_info["obj_vn"], dtype=np.float32)
                break
            except (EOFError, OSError, ValueError, KeyError,
                    pkl.UnpicklingError, AttributeError, RuntimeError) as e:
                last_err = (target_path, repr(e))
                # Try next index. Don't re-raise loader errors that would
                # otherwise crash the DataLoader worker (or fail to serialize
                # back to the main process via multiprocessing IPC).
                continue
        else:
            raise RuntimeError(
                f"All {n} samples failed to load. Last error: {last_err}"
            )

        # DexGraspNet has no intent labels. The model config sets ``num_class=1``
        # (single dummy class), so the embedding's only valid index is 0.
        # Earlier versions of this dataset emitted intent=1, which caused a
        # CUDA "indexSelectLargeIndex ... srcIndex < srcSelectDimSize" assert
        # in the class-condition embedding lookup. Force 0 here.
        intent = 0
        re_match_id = info.get("re_match_id", target_path)
        target_obj_id = info.get("obj_id", obj_code)
        raw_obj_id = template_info.get("obj_id", obj_code)

        # Dummy language feature; ignored when include_language_feature=False.
        caption_features = np.zeros((1, 10), dtype=np.float32)

        return {
            "cate_id": "dexgrasp",
            "re_match_id": str(re_match_id),
            "obj_id": str(target_obj_id),
            "raw_obj_id": str(raw_obj_id),
            "obj_contact": torch.from_numpy(obj_contact),
            "obj_vn": torch.from_numpy(obj_vn),
            "raw_obj_contact": torch.from_numpy(raw_obj_contact),
            "raw_obj_vn": torch.from_numpy(raw_obj_vn),
            "intent": torch.tensor(intent, dtype=torch.long),
            "caption_features": torch.from_numpy(caption_features),
            # Bookkeeping forwarded to the eval pipeline (string-only, batched).
            "object_code": str(obj_code),
            "scale": float(info.get("scale", 1.0)),
            "grasp_idx": int(info.get("grasp_idx", 0)),
            "pkl_path": str(target_path),
        }


def build_dataset(name, data_dir, categories=None, mode="train",
                  use_cache=False, use_language=False, **kwargs):
    """Factory used by train.py / eval.py to pick the dataset implementation."""
    name = (name or "").upper()
    if name in ("CMTDIFF", "OAKINK", "OAKINKSHAPE", ""):
        return ContactDataset(
            data_dir=data_dir,
            categories=categories or ['bottle'],
            mode=mode,
            use_cache=use_cache,
            use_language=use_language,
        )
    if name in ("CMTDIFF_DEXGRASP", "DEXGRASP", "DEXGRASPNET"):
        return DexGraspCMTDataset(
            data_dir=data_dir,
            categories=categories,
            mode=mode,
            use_cache=use_cache,
            use_language=use_language,
            template_mode=kwargs.get("template_mode", "same_object"),
            seed=kwargs.get("seed", 42),
            max_per_object=kwargs.get("max_per_object", 0),
        )
    raise ValueError(f"Unknown dataset name: {name}")