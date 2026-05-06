import os
import argparse
import copy
import json
import time
from termcolor import cprint

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
# import wandb

from models.pointnet2_with_pcld_condition import PointNet2CloudCondition
from models.diffusion import training_loss
from dataset import ContactDataset, build_dataset
from utils.util import calc_diffusion_hyperparams, set_seed, split_data
from utils.json_reader import replace_list_with_string_in_a_dict, restore_string_to_list_in_a_dict


def train(
        config_file,
        model_path,
        dataset,
        output_directory,
        n_epochs,
        epochs_per_ckpt,                # 当前多久保存一次模型
        iters_per_logging,
        learning_rate,
):

    # output dir
    if not os.path.exists(output_directory):
        os.makedirs(output_directory, exist_ok=True)
        print(f"Create output directory: {output_directory}")

    # get the dataloader
    dataset_config = config["dataset_config"]
    use_language = config["pointnet_config"]["include_language_feature"]
    dataset_name = config.get("dataset_name", "CMTDIFF")
    dataset = build_dataset(
        name=dataset_name,
        data_dir=dataset_config['data_dir'],
        categories=dataset_config.get('obj_lst'),
        mode='train',
        use_language=use_language,
        max_per_object=int(dataset_config.get('max_per_object', 0)),
    )
    dataloader = DataLoader(dataset, batch_size=dataset_config['batch_size'], shuffle=True, drop_last=True, num_workers=dataset_config['num_workers'])

    pointnet_config = config["pointnet_config"]
    net = PointNet2CloudCondition(pointnet_config).cuda()

    net.train()

    # optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    # load checkpoint model
    time0 = time.time()
    epoch = 0

    try:
        # load checkpoint file
        checkpoint = torch.load(model_path, map_location='cpu')

        # feed model dict and optimizer state
        try:
            net.load_state_dict(checkpoint['model_state_dict'])
        except:
            checkpoint['model_state_dict'] = {k[7:]: v for k, v in checkpoint['model_state_dict'].items()}
            net.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = int(checkpoint['epoch'])
        best_loss = checkpoint['loss']
        # best_loss = 1e10

        print(f"---- Loading : {model_path} ----")

        # record training time based on elapsed time
        time0 -= checkpoint['training_time_seconds']
        print('checkpoint model loaded successfully', flush=True)
    except:
        best_loss = 1e10
        print('No valid checkpoint model found, start training from initialization.', flush=True)

    # parallel
    num_gpus = torch.cuda.device_count()

    if num_gpus > 1:
        print(f"Using {num_gpus} GPUs")
        net = nn.DataParallel(net)
    
    loader_len = len(dataloader)
    n_iters = int(loader_len * n_epochs) # number of total training steps

    # Loss Function
    loss_function = nn.MSELoss()
    n_iter = epoch * loader_len
    while(n_iter < n_iters + 1):
        epoch += 1
        total_loss = 0
        for data in dataloader:
            # load data
            X, template_condition, object_condition, label, caption = split_data(data)
            optimizer.zero_grad()

            loss, mse_noise, mse_cond = training_loss(
                net,
                loss_function,
                X,
                diffusion_hyperparams,
                label=label,
                template_condition=template_condition,
                object_condition=object_condition,
                language_condition=caption
            )

            reduced_loss = loss.item()
            loss.backward()
            optimizer.step()
            total_loss += reduced_loss

            # output to log
            if(n_iter % iters_per_logging == 0):
                cprint("[{}]\tepoch({}): {} \titeration({}): {} \tMSE loss: {:.6f} \tNoise loss: {:.4f} \tCond loss: {:.8f}".format(
                    time.ctime(),
                    n_epochs,
                    epoch,
                    n_iters,
                    n_iter,
                    reduced_loss,
                    mse_noise.item(),
                    mse_cond.item()),
                    "blue"
                )

            n_iter += 1
        
        #wandb.log({"epoch": epoch, "loss": total_loss, "mse_noise": mse_noise.item(), "mse_cond": mse_cond.item(), "best_loss": best_loss})

        # save checkpoint
        if (epoch % epochs_per_ckpt == 0) or total_loss < best_loss:
            # ---- save checkpoint every epoch ----
            checkpoint_name = 'pointnet_ckpt_best.pkl' if total_loss < best_loss else 'pointnet_ckpt.pkl'
            checkpoint_path = os.path.join(output_directory, checkpoint_name)
            torch.save({'iter': n_iter,
                        'model_state_dict': net.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'training_time_seconds': int(time.time() - time0),
                        'epoch': epoch,
                        'loss': total_loss,
                        },
                       checkpoint_path
                       )
            cprint(f"---- Save : {checkpoint_path} ----","red")
        
        # update best_loss
        if (total_loss < best_loss):
            best_loss = total_loss
            cprint(f"---- Epoch :{epoch}, Best Loss : {best_loss:.4f} ----","green")


if __name__ == "__main__":

    # ---- config ----
    dataset="CMTDIFF"
    check_name=""
    model_path = ""
    alpha=1.0
    gamma=0.5
    set_seed(42)
    
    # ---- config ----

    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default=dataset)
    parser.add_argument('-a', '--alpha', type=int, default=alpha)
    parser.add_argument('-g', '--gamma', type=int, default=gamma)
    parser.add_argument('-m', '--model_path', type=str, default=model_path)
    args = parser.parse_args()

    args.config = f"./configs/{args.dataset}.json"
    # Parse configs. Globals nicer in this case
    with open(args.config) as f:
        data = f.read()
    config = json.loads(data)
    config = restore_string_to_list_in_a_dict(config)


    # wandb.init(
    #     project="cmt_diffusion",
    #     config=config,
    # )

    # ---- global ----
    global train_config
    global pointnet_config
    global diffusion_config
    global diffusion_hyperparams
    # ---- global ----

    train_config = config["train_config"]        # training parameters
    pointnet_config = config["pointnet_config"]     # to define pointnet
    diffusion_config = config["diffusion_config"]    # basic hyperparameters

    diffusion_hyperparams = calc_diffusion_hyperparams(**diffusion_config)  # dictionary of all diffusion hyperparameters


    train(
        args.config,
        args.model_path,
        **train_config
    )
