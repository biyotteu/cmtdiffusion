# Load the model and tokenizer to get the embedding of a sentence
import torch
from transformers import BertModel
from transformers import BertTokenizer


class LanguageEncoder:
    def __init__(self):
        self.model = BertModel.from_pretrained("google-bert/bert-base-uncased")
        self.tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-uncased")

    def get_embedding(self, sentence: str):
        tokens = self.tokenizer.tokenize(sentence)
        tokens = ['[CLS]'] + tokens + ['[SEP]']
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        input_ids = torch.tensor(input_ids).unsqueeze(0)  # Batch size 1

        # Get the hidden states
        with torch.no_grad():
            outputs = self.model(input_ids)
            # get the last hidden states
            last_hidden_states = outputs.last_hidden_state

        # Get the embedding of the [CLS] token
        # It stands for "classification" and is used to aggregate the information from the entire sequence for tasks like classification.
        embedding = last_hidden_states[0][0]
        return embedding

if __name__ == '__main__':
    from tqdm import tqdm
    from glob import glob
    import re
    import os
    import json
    import pickle as pkl
    import numpy as np


    language_encoder = LanguageEncoder()
    # sentence = 'I am a sentence for which I would like to get its embedding.'
    # embedding = language_encoder.get_embedding(sentence)
    # print(embedding)

    root = '/PATH/TO/YOUR/datasets/CapGrasp/CapGrasp/captions/'
    assert os.path.exists(root), "Root directory does not exist"
    
    caption_dir = os.path.join(root, 'v0_1')
    out_dir = os.path.join(root, 'embeddings')
    categories = os.listdir(caption_dir)

    for cat in tqdm(categories, desc="Process categories"):
        real_matcher = re.compile(rf"({cat}/(.{{6}})/.{{10}})/.+?\.json$")
        virtual_matcher = re.compile(rf"({cat}/(.{{6}})/.{{10}})/(.{{6}})/.+?\.json$")
        path = os.path.join(caption_dir, cat)

        for cur, dirs, files in os.walk(path, followlinks=False):
            dirs.sort()
            captions_path_list = []
            if len(files) == 0:
                continue
            for f in files:
                re_match = virtual_matcher.findall(os.path.join(cur, f))
                is_virtual = len(re_match) > 0
                re_match = re_match + real_matcher.findall(os.path.join(cur, f))
                if len(re_match) > 0:
                    # ? regex should return : [(path, raw_oid, tag, [oid])]
                    # assert len(re_match) == 1, "regex should return only one match"
                    obj_id = re_match[0][2] if is_virtual else re_match[0][1]
                    raw_obj_id = re_match[0][1] 

                    captions_path_list.append(os.path.join(cur, f))
            
            if len(captions_path_list) == 0:
                continue
            captions_path_list.sort()
            embedding_lst = []
            assert len(captions_path_list) == 6
            embedding_path = os.path.join(out_dir, re_match[0][0], obj_id, 'caption_feature.pkl')
            if os.path.exists(embedding_path):
                continue
            for caption_path in captions_path_list:
                with open(caption_path, 'r') as f:
                    caption_info = json.load(f)
                    # concat the "value" from dict 0 and dict 1 to make a sentence
                    try:
                        caption = caption_info[0]['from'] + ": "+  caption_info[0]['value'] + ' ' + caption_info[1]['from'] + ": " + caption_info[1]['value']
                    except:
                        print(f'path: {caption_path}')
                        try:
                            caption = caption_info[0]['from'] + ": "+  caption_info[0]['value']
                        except:
                            continue
                    embedding = language_encoder.get_embedding(caption)
                    embedding_lst.append(embedding.detach().cpu().numpy())
            embedding_lst = np.asarray(embedding_lst)
            os.makedirs(os.path.dirname(embedding_path), exist_ok=True)
            with open(embedding_path, 'wb') as f:
                pkl.dump({'caption_feature': embedding_lst}, f)

            
