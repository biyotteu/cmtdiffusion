import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import pickle5 as pkl
import re
from tqdm import tqdm
import json
import hashlib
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