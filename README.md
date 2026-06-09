## Setup

```bash
conda create -n bnn python=3.10
conda activate bnn
pip install -r requirements.txt
```

## Reproducing our results

Navigate to the source directory:

```bash
cd src
```

### Train the networks

Trains a BNN for every combination of dataset, hidden size, and image size, saving the binary weights to `weights/`:

```bash
bash scripts/train.sh
```

### Run verification

Run the verification sweep for each image size (each script covers all datasets, hidden sizes, and epsilons for that image size):

```bash
bash scripts/verify_14x14.sh
bash scripts/verify_21x21.sh
bash scripts/verify_28x28.sh
```

Results are written to `results/`.