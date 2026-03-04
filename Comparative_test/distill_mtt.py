"""
Dataset Distillation by Matching Training Trajectories (MTT)
Ref: Cazenavette et al., "Dataset Distillation by Matching Training Trajectories", CVPR 2022

Two phases:
  1) buffer: train expert models on real CIFAR-10, save parameter trajectories
  2) distill: optimize synthetic data so that training on it reproduces expert trajectories
"""
import os, sys, argparse, copy, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision, torchvision.transforms as T
import numpy as np
from models import ConvNetBN, set_seed, load_cifar10_by_class, init_syn_from_real, denormalize, CIFAR10_MEAN, CIFAR10_STD


# ==================== Phase 1: Buffer expert trajectories ====================
def buffer_experts(data_dir, device, num_experts=100, train_epochs=50,
                   lr=0.01, batch_size=256, save_dir='expert_buffer'):
    os.makedirs(save_dir, exist_ok=True)
    transform = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    criterion = nn.CrossEntropyLoss()

    print(f"[MTT] Buffering {num_experts} expert trajectories ({train_epochs} epochs each)...")
    t0 = time.time()

    for eid in range(num_experts):
        set_seed(eid)
        net = ConvNetBN().to(device)
        optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
        traj = [copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()})]

        for epoch in range(train_epochs):
            net.train()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                criterion(net(x), y).backward()
                optimizer.step()
            traj.append(copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()}))

        torch.save(traj, f"{save_dir}/expert_{eid}.pt")
        if (eid + 1) % 10 == 0:
            print(f"  Expert {eid+1}/{num_experts} done ({time.time()-t0:.0f}s)")

    print(f"  Buffer complete ({time.time()-t0:.0f}s)")


# ==================== Phase 2: Distillation ====================
def distill_mtt(ipc, device, data_dir='../data', iterations=1000, lr_img=1000.0,
                syn_steps=30, expert_epochs=2, max_start_epoch=25, num_experts=100,
                buffer_dir='expert_buffer', lr_student=0.01):
    set_seed(42)
    class_images = load_cifar10_by_class(data_dir, normalize=True)
    syn_images, syn_labels = init_syn_from_real(class_images, ipc, device)
    optimizer_img = torch.optim.SGD([syn_images], lr=lr_img, momentum=0.5)
    criterion = nn.CrossEntropyLoss()

    # Pre-load expert trajectories
    print(f"[MTT] Loading expert trajectories...")
    experts = []
    for eid in range(num_experts):
        path = f"{buffer_dir}/expert_{eid}.pt"
        if not os.path.exists(path):
            print(f"  Warning: {path} not found, using {len(experts)} experts")
            break
        experts.append(torch.load(path, map_location='cpu', weights_only=False))
    assert len(experts) > 0, "No expert trajectories found!"

    print(f"[MTT] IPC={ipc}, iterations={iterations}, experts={len(experts)}")
    t0 = time.time()

    for it in range(iterations):
        # Pick random expert and start epoch
        expert_traj = experts[np.random.randint(len(experts))]
        max_start = min(max_start_epoch, len(expert_traj) - expert_epochs - 1)
        start_epoch = np.random.randint(0, max(1, max_start))

        # Load starting params
        student = ConvNetBN().to(device)
        start_sd = expert_traj[start_epoch]
        student.load_state_dict({k: v.to(device) for k, v in start_sd.items()})

        # Target params
        target_sd = expert_traj[start_epoch + expert_epochs]
        target_flat = torch.cat([target_sd[k].flatten().to(device)
                                 for k in student.state_dict().keys()])
        starting_flat = torch.cat([start_sd[k].flatten().to(device)
                                   for k in student.state_dict().keys()])

        # Extract named params for functional updates
        param_names = [n for n, _ in student.named_parameters()]
        params = [p.detach().clone().requires_grad_(True)
                  for _, p in student.named_parameters()]
        buffer_dict = {n: b.clone() for n, b in student.named_buffers()}

        # Inner loop: train student on synthetic data (differentiable)
        n_syn = syn_images.shape[0]
        for step in range(syn_steps):
            # Mini-batch from synthetic data
            idx = torch.randperm(n_syn, device=device)[:min(256, n_syn)]
            x_syn = syn_images[idx]
            y_syn = syn_labels[idx]

            # Functional forward
            all_params = dict(zip(param_names, params))
            all_params.update(buffer_dict)
            out = torch.func.functional_call(student, all_params, (x_syn,))
            loss = criterion(out, y_syn)

            # Differentiable SGD
            grads = torch.autograd.grad(loss, params, create_graph=True)
            params = [p - lr_student * g for p, g in zip(params, grads)]

        # Trajectory matching loss (normalized)
        student_flat = torch.cat([p.flatten() for p in params])
        target_dir = target_flat - starting_flat
        student_dir = student_flat - starting_flat
        param_loss = torch.sum((target_dir - student_dir) ** 2) / (torch.sum(target_dir ** 2) + 1e-6)

        optimizer_img.zero_grad()
        param_loss.backward()
        optimizer_img.step()

        if (it + 1) % 200 == 0:
            elapsed = time.time() - t0
            print(f"  Iter {it+1}/{iterations}, Loss: {param_loss.item():.6f}, Time: {elapsed:.0f}s")

    # Save
    save_dir = f"distilled_data/mtt/ipc{ipc}"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(denormalize(syn_images.detach().cpu()), f"{save_dir}/images.pt")
    torch.save(syn_labels.cpu(), f"{save_dir}/labels.pt")
    print(f"  Saved to {save_dir}/ ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=str, default='all', choices=['buffer', 'distill', 'all'])
    parser.add_argument('--ipc', type=int, nargs='+', default=[10, 20, 30, 50])
    parser.add_argument('--num_experts', type=int, default=100)
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--data_dir', type=str, default='../data')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    if args.phase in ('buffer', 'all'):
        buffer_experts(args.data_dir, args.device, args.num_experts)

    if args.phase in ('distill', 'all'):
        for ipc in args.ipc:
            distill_mtt(ipc, args.device, args.data_dir, args.iterations,
                        num_experts=args.num_experts)

    print("MTT complete!")
