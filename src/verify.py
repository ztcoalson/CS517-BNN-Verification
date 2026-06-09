import json
import math
import os
import torch
import argparse
import numpy as np

from torchvision import datasets, transforms

from model import BinarizeImage
from solver.network import BNN
from solver.verifier import verify_cegar


def result_path(save_dir, idx, target, eps):
    return os.path.join(save_dir, f"result_idx{idx}_target{target}_eps{eps}.json")


def run_verification_sweep(bnn, test_dataset, save_dir, n_inputs=50, epsilon=1,
                           targets_per_input='all', time_limit=600, n_classes=10,
                           num_shards=1, shard_idx=0):
    """
    Run verification on n_inputs correctly-classified test images (class-balanced),
    for the given epsilon, for each (or random) target class using CEGAR.
    """
    os.makedirs(save_dir, exist_ok=True)

    per_class = n_inputs // n_classes
    counts = {c: 0 for c in range(n_classes)}
    selected = []
    for idx in range(len(test_dataset)):
        img, label = test_dataset[idx]
        x_flat = img.view(-1).numpy().astype(int)
        if bnn.forward(x_flat) == label and counts[label] < per_class:
            selected.append((idx, x_flat, label))
            counts[label] += 1
        if len(selected) >= n_inputs:
            break

    print(f"Selected {len(selected)} correctly-classified inputs ({per_class} per class).")

    # Custom sharding logic to split the selected inputs across multiple parallel runs
    # -------------------------------------------------------------------------------
    chunk_size = len(selected) // num_shards
    start_idx = shard_idx * chunk_size
    
    if shard_idx < num_shards - 1:
        end_idx = start_idx + chunk_size
    else:
        end_idx = len(selected)
        
    selected = selected[start_idx:end_idx]
    print(f"Shard {shard_idx + 1}/{num_shards}: Running on {len(selected)} inputs.")
    # -------------------------------------------------------------------------------
    
    n_skipped = 0
    n_completed = 0

    for idx, x_orig, true_label in selected:
        if targets_per_input == 'all':
            targets = [c for c in range(10) if c != true_label]
        else:
            choices = [c for c in range(10) if c != true_label]
            targets = [np.random.choice(choices)]

        for target in targets:
            out_path = result_path(save_dir, idx, target, epsilon)
            if os.path.exists(out_path):
                n_skipped += 1
                continue

            print(f"  idx={idx} true={true_label} target={target} eps={epsilon}")
            try:
                r = verify_cegar(bnn, x_orig, epsilon, target, true_label, time_limit=time_limit)
                r['input_idx'] = idx
                r['true_label'] = true_label

                with open(out_path, 'w') as f:
                    json.dump(r, f, indent=2)
                n_completed += 1

                if r['verdict'] == 'TIMEOUT':
                    print(f"    -> TIMEOUT after {time_limit}s")
                else:
                    iters = r.get('cegar_iterations', 1)
                    print(f"    -> {r['verdict']} ({r['solve_time']:.2f}s, "
                          f"{r['n_vars']} vars, {r['n_clauses']} clauses, {iters} CEGAR iterations)")
            except Exception as e:
                print(f"    -> ERROR: {e}")
                raise

    print(f"Completed {n_completed} runs, skipped {n_skipped} already-finished runs.")


def parse_args():
    parser = argparse.ArgumentParser(description="Run BNN verification sweep")
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--n-inputs', type=int, default=50, help='Number of test inputs to verify')
    parser.add_argument('--model-path', type=str, default='weights/bnn_weights.pt', help='Path to the saved BNN weights')
    parser.add_argument('--epsilon', type=int, default=1, help='Epsilon value to test')
    parser.add_argument('--targets-per-input', choices=['all', 'one'], default='all', help='Whether to verify against all non-true targets or just one random target per input')
    parser.add_argument('--time-limit', type=int, default=900, help='Time limit in seconds for each verification query')
    parser.add_argument('--save-dir', type=str, required=True, help='Directory to write per-run result files')
    parser.add_argument('--data-dir', type=str, default='../data', help='Directory to download/load MNIST data')
    parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'FashionMNIST'], help='Dataset to use for verification')
    parser.add_argument('--num-shards', type=int, default=1, help='Total number of parallel shards')
    parser.add_argument('--shard-idx', type=int, default=0, help='Index of the current shard')
    return parser.parse_args()


def main():
    args = parse_args()

    bnn = BNN(args.model_path)
    img_size = math.isqrt(bnn.get_input_size())

    transform = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), BinarizeImage()])

    np.random.seed(args.seed)

    if args.dataset == 'MNIST':
        test_dataset = datasets.MNIST(root=args.data_dir, train=False, transform=transform, download=True)
    else:
        test_dataset = datasets.FashionMNIST(root=args.data_dir, train=False, transform=transform, download=True)

    shuffled_indices = np.random.permutation(len(test_dataset))
    test_dataset = torch.utils.data.Subset(test_dataset, shuffled_indices)

    run_verification_sweep(
        bnn,
        test_dataset,
        save_dir=args.save_dir,
        n_inputs=args.n_inputs,
        epsilon=args.epsilon,
        targets_per_input=args.targets_per_input,
        time_limit=args.time_limit,
        num_shards=args.num_shards,
        shard_idx=args.shard_idx
    )


if __name__ == "__main__":
    main()