"""
Dataset Condensation with Distribution Matching (DM)
Ref: Zhao & Bilen, "Dataset Condensation with Distribution Matching", WACV 2023
"""
import os, sys, argparse, time
import torch
import torch.nn as nn
from models import ConvNetBN, set_seed, load_cifar10_by_class, init_syn_from_real, denormalize


def distill_dm(ipc, device, data_dir='../data', iterations=10000, lr_img=1.0, batch_real=256):
    set_seed(42)
    class_images = load_cifar10_by_class(data_dir, normalize=True)
    syn_images, syn_labels = init_syn_from_real(class_images, ipc, device)
    optimizer_img = torch.optim.SGD([syn_images], lr=lr_img, momentum=0.5)

    print(f"[DM] IPC={ipc}, iterations={iterations}")
    t0 = time.time()

    for it in range(iterations):
        # Sample a fresh random network as feature extractor
        net = ConvNetBN().to(device)
        net.eval()

        loss_total = torch.tensor(0.0, device=device)

        for c in range(10):
            idx = torch.randperm(len(class_images[c]))[:batch_real]
            img_real = class_images[c][idx].to(device)
            img_syn = syn_images[c*ipc:(c+1)*ipc]

            # Feature mean matching
            with torch.no_grad():
                feat_real = net.embed(img_real).mean(dim=0)
            feat_syn = net.embed(img_syn).mean(dim=0)

            loss_total += torch.sum((feat_real - feat_syn) ** 2)

        optimizer_img.zero_grad()
        loss_total.backward()
        optimizer_img.step()

        if (it + 1) % 2000 == 0:
            elapsed = time.time() - t0
            print(f"  Iter {it+1}/{iterations}, Loss: {loss_total.item():.4f}, Time: {elapsed:.0f}s")

    # Save denormalized images [0,1]
    save_dir = f"distilled_data/dm/ipc{ipc}"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(denormalize(syn_images.detach().cpu()), f"{save_dir}/images.pt")
    torch.save(syn_labels.cpu(), f"{save_dir}/labels.pt")
    print(f"  Saved to {save_dir}/ ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ipc', type=int, nargs='+', default=[10, 20, 30, 50])
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--data_dir', type=str, default='../data')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    for ipc in args.ipc:
        distill_dm(ipc, args.device, args.data_dir, args.iterations)
    print("DM distillation complete!")
