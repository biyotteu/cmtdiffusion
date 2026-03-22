import os
import numpy as np
import torch

def training_loss(
        net,
        loss_fn,
        x0,
        diffusion_hyperparams,
        label=None,
        template_condition=None,
        object_condition=None,
        language_condition=None,
        alpha=1.0,
        gamma=None
):
    # template_condition: (B, N, 4), template pcd + contact
    # x0: (B, N, 1) obj_contact
    # object_condition: (B, N, 3), obj_pcd
    _dh = diffusion_hyperparams
    T, Alpha_bar = _dh["T"], _dh["Alpha_bar"]
    B, N, D = x0.shape
    diffusion_steps = torch.randint(T, size=(B, 1, 1)).cuda()  # t ~ U[T]
    z = std_normal(x0.shape).cuda() # (B, N, 1)
    # xt = sqrt(at_) * X0 + sqrt(1-at_) * z ==> q(xt|x0)
    xt = torch.sqrt(Alpha_bar[diffusion_steps]) * x0 + torch.sqrt(1 - Alpha_bar[diffusion_steps]) * z
    xt = torch.cat([object_condition, xt], dim=-1) # (B, N, 4)
    
    epsilon_theta = net(
        xt, # (B, N, 4)
        template_condition, # (B, N, 4)
        ts=diffusion_steps.view(B, ),
        label=label,
        language_condition=language_condition
    )

    if (isinstance(epsilon_theta, tuple)):
        noisy, condition_pre = epsilon_theta
        mse_theta = loss_fn(noisy, z)
        mse_psi = loss_fn(condition_pre, template_condition[:, :, -1].unsqueeze(-1))
        loss = mse_theta + alpha * mse_psi
        return loss, mse_theta, mse_psi
    else:
        loss = loss_fn(epsilon_theta, z)
        return loss 

def sampling(
        net,
        size,
        diffusion_hyperparams,
        print_every_n_steps=100,
        label=0,
        template_condition=None,
        object_condition=None,
        language_condition=None,
        return_middle=False
):
    print("---- DDPM Sampling ----")

    _dh = diffusion_hyperparams
    T, Alpha, Alpha_bar, Sigma = _dh["T"], _dh["Alpha"], _dh["Alpha_bar"], _dh["Sigma"]
    assert len(Alpha) == T
    assert len(Alpha_bar) == T
    assert len(Sigma) == T
    assert len(size) == 3

    print('---- begin sampling, total steps : %s ----' % T)
    z = std_normal(size) # noise
    x = z
    if not label is None and isinstance(label, int):
        label = torch.ones(size[0]).long().cuda() * label
    start_iter = T - 1

    middle_x = []

    with torch.no_grad():
        print('reverse step: %d' % T, flush=True)
        for t in range(start_iter, -1, -1): # t from T-1 to 0
            if t % print_every_n_steps == 0:
                print('reverse step: %d' % t, flush=True)
            diffusion_steps = (t * torch.ones((size[0],))).cuda()
            x_ = torch.cat([object_condition, x], dim=-1) # [noise, interpolated points]
            results = net(x_, template_condition, ts=diffusion_steps, label=label, 
                          language_condition=language_condition, use_retained_condition_feature=True)
            if (isinstance(results, tuple)):
                epsilon_theta, condition_pre = results
            else:
                epsilon_theta = results

            # ---- xt -> xt-1 ----
            # xt_1 = 1/sqrt(at)[xt-1 - (1-at)/sqrt(1-at_) * epsilon] ==> (T)
            item_1 = (x - (1-Alpha[t])/torch.sqrt(1-Alpha_bar[t]) * epsilon_theta) / torch.sqrt(Alpha[t])
            # xt_2 = sigma * z ==> (T-1) t > 0
            item_2 = Sigma[t] * std_normal(size) if t > 0 else 0.0
            # xt = (xt_1 + xt_2) ==> q(xt-1|xt)
            x = item_1 + item_2 # here we didn't + i, so don't need gamma to scale
            # ---- xt -> xt-1 ----

            # save middle results
            if t == start_iter or t in [500, 200, 0]:
                middle_x.append(x)

    if not template_condition is None:
        net.reset_cond_features()
    if return_middle:
        middle_x = torch.stack(middle_x, dim=0)
        middle_x = middle_x.transpose(0, 1) # (B, T, N, 1)
        return x, condition_pre, z, middle_x
    return x, condition_pre, z, []



def sampling_ddim(
        net,
        size,
        diffusion_hyperparams,
        print_every_n_steps=10,
        label=0,
        template_condition=None,
        object_condition=None,
        language_condition=None,
        return_middle=False,
        step = 30
):

    print("---- DDIM Sampling ----")

    _dh = diffusion_hyperparams
    T, Alpha, Alpha_bar, Sigma = _dh["T"], _dh["Alpha"], _dh["Alpha_bar"], _dh["Sigma"]
    assert len(Alpha) == T
    assert len(Alpha_bar) == T
    assert len(Sigma) == T
    assert len(size) == 3

    print('---- begin sampling, total steps : %s ----' % step)
    z = std_normal(size)
    x = z
    if not label is None and isinstance(label, int):
        label = torch.ones(size[0]).long().cuda() * label

    ts1 = torch.linspace(T - 1, step // 2 + 1, (step // 2), dtype=torch.int64)
    ts2 = torch.linspace(step // 2, 0, (step // 2), dtype=torch.int64)
    ts = torch.cat([ts1, ts2], dim=0)
    steps = reversed(range(len(ts)))
    middle_x = []
    start_iter = step - 1
    
    with torch.no_grad():
        for step,t in zip(steps,ts): # t from T-1 to 0
            if (step + 1) % print_every_n_steps == 0 or step == 0:
                print('reverse step: %d' % (step+1 if step>0 else step), flush=True)
            diffusion_steps = (t * torch.ones((size[0],))).cuda()
            x_ = torch.cat([object_condition, x], dim=-1)
            results = net(x_, template_condition, ts=diffusion_steps, label=label, 
                          language_condition=language_condition,
                          use_retained_condition_feature=True)
            if (isinstance(results, tuple)):
                epsilon_theta, condition_pre = results
            else:
                epsilon_theta = results

            # ---- xt -> xs ----
            # x0 = (xt - sqrt(1-at_) * noise) / sqrt(at_)
            x0 = (x - torch.sqrt(1 - Alpha_bar[t]) * epsilon_theta) / torch.sqrt(Alpha_bar[t])
            if(t > 0):
                # sqrt(at-1_) * x0
                c_xs_1 = torch.sqrt(Alpha_bar[t - 1]) * x0
                # sqrt(1 - at-1_) * noise
                c_xs_2 = torch.sqrt(1 - Alpha_bar[t - 1]) * epsilon_theta
                # xs = gamma * (xs + i) ==> q(xs|x0)
                # x = gamma * (c_xs_1 + c_xs_2 + i)
                x = c_xs_1 + c_xs_2
            else:
                # x = gamma * (x0 + i)
                x = x0
            # ---- xt -> xs ----


            if step == start_iter or step in [20, 10, 0]:
                middle_x.append(x)

    if not template_condition is None:
        net.reset_cond_features()

    if return_middle:
        middle_x = torch.stack(middle_x, dim=0)
        middle_x = middle_x.transpose(0, 1) # (B, T, N, 1)
        return x, condition_pre, z, middle_x
    
    return x, condition_pre, z, []


def sampling_hybrid(
        net,
        size,
        diffusion_hyperparams,
        print_every_n_steps=10,
        label=0,
        template_condition=None,
        object_condition=None,
        language_condition=None,
        return_middle=False,
        switch_step=500,    # 从 DDIM 切换到 DDPM 的时间点
        ddim_steps=50,      # 在第一阶段（T-1 到 switch_step）中执行的 DDIM 步数
):
    """
    Correctly implemented hybrid sampling with DDIM acceleration.
    - Phase 1 (Accelerated DDIM): Samples `ddim_steps` from T-1 down to `switch_step`.
    - Phase 2 (Fine-tuning DDPM): Samples every step from `switch_step`-1 down to 0.
    """
    print(f"---- Hybrid Accelerated Sampling (DDIM steps: {ddim_steps}, DDPM steps: {switch_step}) ----")

    _dh = diffusion_hyperparams
    T, Alpha, Alpha_bar, Sigma = _dh["T"], _dh["Alpha"], _dh["Alpha_bar"], _dh["Sigma"]
    assert len(Alpha) == T
    
    # --- 初始化 ---
    z = torch.randn(size, device='cuda')
    x = z
    if not label is None and isinstance(label, int):
        label = torch.ones(size[0], device='cuda').long() * label
    
    middle_x = []

    with torch.no_grad():
        # ============================================================================
        # Phase 1: 加速的 DDIM 采样 (从 T-1 跳到 switch_step)
        # ============================================================================
        print(f"---- Phase 1: DDIM sampling from T-1 to {switch_step} in {ddim_steps} steps ----")
        
        # 1. 创建稀疏的时间步序列，例如 [999, 989, ..., 509, 500]
        ddim_timestep_seq = np.asarray(list(range(switch_step, T, (T - switch_step) // ddim_steps)))
        # 反转序列以从 T-1 开始
        ddim_timestep_seq = ddim_timestep_seq[::-1]
        
        # 为了精确地从 t 跳到 s，我们需要 t 和 s
        # zip(ddim_timestep_seq, ddim_timestep_seq[1:]) 会创建一个 (t, s) 对的列表
        time_pairs = list(zip(ddim_timestep_seq, ddim_timestep_seq[1:] + [0])) # 最后一个s用0占位，但不会被用到

        for i, (t, s) in enumerate(time_pairs):
            if i >= ddim_steps: break # 确保不多走

            if i % (print_every_n_steps // (switch_step // ddim_steps)) == 0:
                print(f'DDIM reverse step: {i+1}/{ddim_steps}, from t={t} to s={s}', flush=True)

            diffusion_steps = (t * torch.ones((size[0],), device='cuda'))
            
            # 2. 预测噪声
            x_ = torch.cat([object_condition, x], dim=-1)
            results = net(x_, template_condition, ts=diffusion_steps, label=label, 
                          language_condition=language_condition, use_retained_condition_feature=True)
            epsilon_theta = results[0] if isinstance(results, tuple) else results
            
            # 3. 预测 x0
            alpha_bar_t = Alpha_bar[t]
            pred_x0 = (x - torch.sqrt(1. - alpha_bar_t) * epsilon_theta) / torch.sqrt(alpha_bar_t)
            
            # 4. 计算 x_s (直接跳步)
            alpha_bar_s = Alpha_bar[s]
            
            dir_xt = torch.sqrt(1. - alpha_bar_s) * epsilon_theta
            
            # eta=0 (确定性)
            x = torch.sqrt(alpha_bar_s) * pred_x0 + dir_xt
        
        print(f"---- Finished DDIM phase, current x is at step {s} ----")
        # x 现在是 switch_step 附近的样本

        # ============================================================================
        # Phase 2: 精细的 DDPM 采样 (从 switch_step - 1 到 0)
        # ============================================================================
        print(f"---- Phase 2: DDPM sampling from {switch_step - 1} to 0 ----")
        
        for t in range(switch_step - 1, -1, -1):
            if t % print_every_n_steps == 0:
                print(f'DDPM reverse step: {t}', flush=True)
            
            diffusion_steps = (t * torch.ones((size[0],), device='cuda'))
            
            x_ = torch.cat([object_condition, x], dim=-1)
            results = net(x_, template_condition, ts=diffusion_steps, label=label, 
                          language_condition=language_condition, use_retained_condition_feature=True)
            epsilon_theta = results[0] if isinstance(results, tuple) else results
            
            # DDPM 更新规则
            term1 = (x - (1 - Alpha[t]) / torch.sqrt(1 - Alpha_bar[t]) * epsilon_theta) / torch.sqrt(Alpha[t])
            term2 = Sigma[t] * torch.randn(size, device='cuda') if t > 0 else 0.0
            x = term1 + term2

    # --- 清理和返回 ---
    if not template_condition is None:
        net.reset_cond_features()
    # (这里可以添加保存 middle_x 的逻辑)
    return x, results[1] if isinstance(results, tuple) else None, z, []


# ------ utils -------------
def std_normal(size):
    """
    Generate the standard Gaussian variable of a certain size
    """

    return torch.normal(0, 1, size=size).cuda()