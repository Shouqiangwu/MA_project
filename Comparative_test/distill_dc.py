"""
Dataset Condensation with Gradient Matching (DC)
Ref: Zhao et al., "Dataset Condensation with Gradient Matching", ICLR 2021
"""
import os, sys, argparse, time
import torch
import torch.nn as nn
from models import ConvNetBN, set_seed, load_cifar10_by_class, init_syn_from_real, denormalize, dsa_augment


def match_loss(gw_syn, gw_real):
    """Per-layer cosine distance between gradient vectors."""
    loss = 0.0
    for gs, gr in zip(gw_syn, gw_real):
        gs_flat = gs.flatten()
        gr_flat = gr.flatten()
        loss += 1 - torch.sum(gs_flat * gr_flat) / (torch.norm(gs_flat) * torch.norm(gr_flat) + 1e-6)
    return loss


def distill_dc(ipc, device, data_dir='../data', iterations=1000, lr_img=1.0, batch_real=256):
    set_seed(42)
    class_images = load_cifar10_by_class(data_dir, normalize=True)
    syn_images, syn_labels = init_syn_from_real(class_images, ipc, device)
    optimizer_img = torch.optim.SGD([syn_images], lr=lr_img, momentum=0.5)
    criterion = nn.CrossEntropyLoss()

    print(f"[DC] IPC={ipc}, iterations={iterations}")
    t0 = time.time()

    for it in range(iterations):
        net = ConvNetBN().to(device)
        net.train()
        net_params = list(net.parameters())
        loss_total = torch.tensor(0.0, device=device)

        for c in range(10):
            # Real batch
            idx = torch.randperm(len(class_images[c]))[:batch_real]
            img_real = class_images[c][idx].to(device)
            lab_real = torch.full((len(idx),), c, dtype=torch.long, device=device)

            # Synthetic batch
            img_syn = syn_images[c*ipc:(c+1)*ipc]
            lab_syn = syn_labels[c*ipc:(c+1)*ipc]

            # DSA: same augmentation on both
            seed = int(time.time() * 1e6) % 100000
            img_real_aug = dsa_augment(img_real, seed=seed)
            img_syn_aug = dsa_augment(img_syn, seed=seed)

            # Gradient on real data (detached)
            loss_real = criterion(net(img_real_aug), lab_real)
            gw_real = torch.autograd.grad(loss_real, net_params)
            gw_real = [g.detach().clone() for g in gw_real]

            # Gradient on synthetic data (with graph for backprop to images)
            loss_syn = criterion(net(img_syn_aug), lab_syn)
            gw_syn = torch.autograd.grad(loss_syn, net_params, create_graph=True)

            loss_total += match_loss(gw_syn, gw_real)

        optimizer_img.zero_grad()
        loss_total.backward()
        optimizer_img.step()

        if (it + 1) % 200 == 0:
            elapsed = time.time() - t0
            print(f"  Iter {it+1}/{iterations}, Loss: {loss_total.item():.4f}, Time: {elapsed:.0f}s")

    # Save denormalized images [0,1]
    save_dir = f"distilled_data/dc/ipc{ipc}"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(denormalize(syn_images.detach().cpu()), f"{save_dir}/images.pt")
    torch.save(syn_labels.cpu(), f"{save_dir}/labels.pt")
    print(f"  Saved to {save_dir}/ ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ipc', type=int, nargs='+', default=[10, 20, 30, 50])
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--data_dir', type=str, default='../data')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    for ipc in args.ipc:
        distill_dc(ipc, args.device, args.data_dir, args.iterations)
    print("DC distillation complete!")
