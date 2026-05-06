import os
import numpy as np
import argparse
import time
import json
import pickle as pkl

import open3d
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils.util import visualize_cmp_contact, split_data, calc_diffusion_hyperparams, set_seed, ALL_INTENT_INVERSE, ALL_INTENT
from models.diffusion import sampling, sampling_ddim, sampling_hybrid
from utils.json_reader import restore_string_to_list_in_a_dict
from models.pointnet2_with_pcld_condition import PointNet2CloudCondition
from dataset import ContactDataset, build_dataset


def evaluate(
        config_file,
        model_path,
        print_every_n_steps=200,
        scale=1,
        npoints=2048,
        T=1000,
        step=30,
        save_dir = "./exps/test_result/",
        save_result = True,
        save_split = False,
        save_transfer = False,
        save_combine = False,
        save_middle = False, # save the middle results
        save_every_n_steps = 50,
        default_offset = 0.13
):

    # get the dataloader
    dataset_config = config["dataset_config"]
    use_language = config["pointnet_config"]["include_language_feature"]
    dataset_name = config.get("dataset_name", "CMTDIFF")
    dataset = build_dataset(
        name=dataset_name,
        data_dir=dataset_config['data_dir'],
        categories=dataset_config.get('obj_lst'),
        mode='testval',
        use_language=use_language,
        max_per_object=int(dataset_config.get('max_per_object', 0)),
    )
    testloader = DataLoader(dataset, batch_size=dataset_config['eval_batch_size'], shuffle=False, drop_last=True, num_workers=dataset_config['num_workers'])

    pointnet_config = config["pointnet_config"]
    net = PointNet2CloudCondition(pointnet_config).cuda()
    net.eval()

    try:
        # load checkpoint file
        print(f"---- Loading : {model_path} ----")
        checkpoint = torch.load(model_path, map_location='cpu')
        try:
            net.load_state_dict(checkpoint['model_state_dict'])
            print('checkpoint model loaded successfully', flush=True)
        except:
            checkpoint['model_state_dict'] = {k[7:]: v for k, v in checkpoint['model_state_dict'].items()}
            net.load_state_dict(checkpoint['model_state_dict'])
            print('parallel checkpoint model loaded successfully', flush=True)
    except:
        raise Exception('Model is not loaded successfully')


    total_len = len(testloader)

    metrics = {
        'pre': torch.rand(0).cuda(),
        'cond': torch.rand(0).cuda(),
    }

    total_time = 0
    times = 0
    save_path = save_dir

    # create the save path
    if not os.path.exists(save_path):
        os.mkdir(save_path)
        print(f"Create output directory: {save_path}")

    # for intent in ALL_INTENT.keys():
    #     save_path_intent = os.path.join(save_path, intent)
    #     if not os.path.exists(save_path_intent):
    #         os.mkdir(save_path_intent)


    for idx, data in enumerate(testloader):

        gt, template_condition, object_condition, label, caption = split_data(data)

        names = {"cat_id": [], "raw_obj_id": [], "obj_id": [], "intent": [], "re_match_id": []}

        names["cat_id"].extend(data['cate_id'])
        names["raw_obj_id"].extend(data['raw_obj_id'])
        names["obj_id"].extend(data['obj_id'])
        names["intent"].extend(data['intent'])
        names["re_match_id"].extend(data['re_match_id'])

        batch,num_points,_ = gt.shape
        net.reset_cond_features()

        start = time.time()
        start_time = time.time()


        if step < T:
            # hybrid ddpm
            generated_data, condition_pre, z, middle_x = sampling_hybrid(
                net=net,
                size=(batch,num_points,1),
                diffusion_hyperparams=diffusion_hyperparams,
                print_every_n_steps=print_every_n_steps,
                label=label,
                template_condition=template_condition,
                object_condition=object_condition,
                language_condition=caption,
                return_middle=save_middle,
                switch_step=500,    # time step to switch from ddpm to ddim
                ddim_steps=step,    # DDIM step
            )
        else:
            generated_data, condition_pre, z, middle_x = sampling(
                net=net,
                size=(batch,num_points,1),
                diffusion_hyperparams=diffusion_hyperparams,
                print_every_n_steps=print_every_n_steps,
                label=label,
                template_condition=template_condition,
                object_condition=object_condition,
                language_condition=caption,
                return_middle=save_middle
            )

        end_time = time.time() - start_time
        times += end_time

        generation_time = time.time() - start
        total_time = total_time + generation_time
        generated_data = generated_data/scale
        gt = gt/scale
        torch.cuda.empty_cache()

        pred_sub = generated_data - gt
        cond_sub = condition_pre - template_condition[:, :, -1].unsqueeze(-1)
        pred_loss = torch.mean(F.l1_loss(pred_sub, torch.zeros_like(pred_sub).cuda()))
        cond_loss = torch.mean(F.l1_loss(cond_sub, torch.zeros_like(cond_sub).cuda()))

        metrics['pre'] = torch.cat([metrics['pre'], pred_loss.unsqueeze(0)])
        metrics['cond'] = torch.cat([metrics['cond'], cond_loss.unsqueeze(0)])


        print('progress [%d/%d] %.4f (%d samples) Prediction error %.8f Condition error %.8f this batch time %.2f total generation time %.2f' % (
            idx, total_len,
            idx/total_len,
            batch,
            torch.mean(metrics['pre']),
            torch.mean(metrics['cond']),
            generation_time,
            total_time
        ), flush=True)



        if save_result:
            # ---- save data ----
            print(f"---- saving data: {idx} ----")
            
            object_contacts_gt = gt.detach().cpu().numpy()
            object_contact_pred = generated_data.detach().cpu().numpy()
            template_contact_pred = condition_pre.detach().cpu().numpy()
            xt = z.detach().cpu().numpy()
            
            template_condition_np = template_condition.detach().cpu().numpy()
            template_pcds = template_condition_np[:,:,:3]
            template_contacts_gt = template_condition_np[:,:,-1]

            object_condition_np = object_condition.detach().cpu().numpy()
            object_pcds = object_condition_np[:,:,:3]

            if save_middle:
                middle_x_np_lst = middle_x.detach().cpu().numpy()
            

            pcd_order_list = ['noise_contact', 'object_contact_pred', 'object_contacts_gt', 'template_contact_pred', 'template_contacts_gt']

            for i in range(len(object_contact_pred)):
                #name = f"{names['cat_id'][i]}_{names['raw_obj_id'][i]}_{names['obj_id'][i]}_{idx}"
                name = f"{names['cat_id'][i]}_{names['raw_obj_id'][i]}_{names['obj_id'][i]}_{names['re_match_id'][i].split('/')[-1]}"
                intent_i = str(names['intent'][i].item())
                intent_i = ALL_INTENT_INVERSE.get(intent_i, 'unknown')

                save_path_cat = os.path.join(save_path, names['cat_id'][i])
                #if not os.path.exists(save_path_cat):
                if not os.path.exists(save_path_cat) and idx % save_every_n_steps == 0 and (save_split or save_combine or save_middle):
                    print(f'Making dir for {save_path_cat}')
                    os.mkdir(save_path_cat)

                save_path_idx = os.path.join(save_path_cat, intent_i)
                name = f"{name}_{intent_i}"

                if not os.path.exists(save_path_idx):
                    os.makedirs(save_path_idx, exist_ok=True)

                pcd_lst = [object_pcds[i], object_pcds[i], object_pcds[i], template_pcds[i], template_pcds[i]]
                contact_lst = [xt[i], object_contact_pred[i], object_contacts_gt[i], template_contact_pred[i], template_contacts_gt[i]]
                # print the shape in constact_lst
                offset = 0.0 if save_split else default_offset
                color_pcd_lst = visualize_cmp_contact(pcd_lst, contact_lst, offset=offset)

                
                if save_split and idx % save_every_n_steps == 0:
                    save_path_i = os.path.join(save_path_idx,f"{name}")
                    os.mkdir(save_path_i)
                    #print(f"---- saving split generated colored point cloud: {save_path_i} ----")
                    for j in range(len(color_pcd_lst)):
                        open3d.io.write_point_cloud(filename=os.path.join(save_path_i,f"{pcd_order_list[j]}.ply"),pointcloud=color_pcd_lst[j])
                
                if save_combine and idx % save_every_n_steps == 0:
                    save_path_i = os.path.join(save_path_idx,f"{name}.ply")
                    # print(f"---- saving combined generated colored point cloud: {save_path_i} ----")
                    # combine all the point clouds
                    combined_lst = open3d.geometry.PointCloud()
                    for j in range(len(color_pcd_lst)):
                        combined_lst += color_pcd_lst[j]
                    open3d.io.write_point_cloud(filename=save_path_i,pointcloud=combined_lst)
                
                if save_middle and idx % save_every_n_steps == 0:
                    middle_x_i = middle_x_np_lst[i] # (T, N, 1)
                    t_middle = middle_x_i.shape[0]
                    middle_x_i_lst = [middle_x_i[t] for t in range(t_middle)]
                    pcd_lst = [object_pcds[i]]*t_middle
                    # add template gt at the beginning
                    pcd_lst.insert(0, template_pcds[i])
                    middle_x_i_lst.insert(0, template_contacts_gt[i])
                    # add gt at the end
                    pcd_lst.append(object_pcds[i])
                    middle_x_i_lst.append(object_contacts_gt[i])
                    colored_middle_lst = visualize_cmp_contact(pcd_lst, middle_x_i_lst, offset=default_offset)
                    combined_middle_lst = open3d.geometry.PointCloud()
                    for j in range(len(colored_middle_lst)):
                        combined_middle_lst += colored_middle_lst[j]
                    save_path_i = os.path.join(save_path_idx,f"{name}_middle.ply")
                    # print(f"---- saving middle generated colored point cloud: {save_path_i} ----")
                    open3d.io.write_point_cloud(filename=save_path_i,pointcloud=combined_middle_lst)

            # ---- save data ----

    print(f"Times : {times}")
    return metrics


if __name__ == '__main__':
    
    # ---- config ----
    dataset="CMTDIFF"
    check_name=""
    alpha=1.0
    gamma=0.5
    set_seed(42)
    # ---- config ----

    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default=dataset)
    parser.add_argument('-a', '--alpha', type=int, default=alpha)
    parser.add_argument('-m', '--model_path', type=str, default=None)
    parser.add_argument('-s', '--save_dir', type=str, default=None)
    args = parser.parse_args()

    args.config = f"./configs/{args.dataset}.json"

    # Parse configs. Globals nicer in this case
    with open(args.config) as f:
        data = f.read()
    config = json.loads(data)
    config = restore_string_to_list_in_a_dict(config)

    # ---- global ----
    global test_config
    global pointnet_config
    global diffusion_config
    global diffusion_hyperparams
    # ---- global ----

    test_config = config["test_config"]        # testing parameters
    pointnet_config = config["pointnet_config"]     # to define pointnet
    diffusion_config = config["diffusion_config"]    # basic hyperparameters
    dataset_config = config["dataset_config"]    # basic hyperparameters

    test_config['T'] = diffusion_config['T']
    test_config['npoints'] = dataset_config['npoints']
    # user_input higher than config file
    test_config['save_dir'] = args.save_dir if args.save_dir else test_config['save_dir']
    test_config['model_path'] = args.model_path if args.model_path else test_config['model_path']

    diffusion_hyperparams = calc_diffusion_hyperparams(**diffusion_config)  # dictionary of all diffusion hyperparameters
    
    num_gpus = torch.cuda.device_count()


    with torch.no_grad():
        evaluate(
            args.config,
            **test_config
        )   
