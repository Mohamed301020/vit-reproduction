# Vision Transformer reproduction

An independent PyTorch implementation of the Vision Transformer architecture for
downstream image classification experiments. The supplied Google JAX repository is
a reference for architecture, checkpoints, and preprocessing; its code is not part
of this package. The original ImageNet-21k pretraining is reused, not repeated.

## Layout

- `src/vit_repro/model.py`: patch embedding, class and position tokens, final norm, head.
- `src/vit_repro/encoders/torch_encoder.py`: PyTorch TransformerEncoder baseline.
- `src/vit_repro/encoders/custom_encoder.py`: explicit QKV attention and MLP blocks.
- `src/vit_repro/weights.py`: checkpoint mapping and position interpolation.
- `src/vit_repro/data.py`: CIFAR data, transforms, and development split.
- `src/vit_repro/train.py`, `evaluate.py`: command-line experiments.
- `notebooks/demo.ipynb`: a thin demo that imports the package.

## Set up on the Linux GPU server

Create a Python environment, then install the CUDA-enabled `torch` and
`torchvision` command selected for the server at
https://docs.pytorch.org/get-started/locally/ . Do not use the JAX repository's
requirements file for this PyTorch project.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Run the PyTorch CUDA install command from the official selector here.
python -m pip install -e '.[dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m pip freeze > requirements-lock.txt
```

The first dataset or checkpoint run downloads data/weights. `data/`,
`checkpoints/`, and `runs/` are excluded from Git.

## Verify the model before training

```bash
python -m unittest discover -s tests -v
python -m vit_repro.verify --variant b32 --encoder torch
python -m vit_repro.verify --variant b32 --encoder custom
```

The unit test checks feature agreement using a small synthetic checkpoint.
`verify` checks real ImageNet-21k features against the `timm` reference and
requires a checkpoint download. Repeat it with `--variant b16` before B/16 runs.

## Run experiments

```bash
python -m vit_repro.train --config configs/smoke.yaml
python -m vit_repro.train --config configs/cifar100_b32.yaml
python -m vit_repro.train --config configs/cifar100_b32_custom.yaml
python -m vit_repro.evaluate --checkpoint checkpoints/cifar100_b32_torch/best.pt
```

The smoke run has random weights and only checks that the pipeline runs; it is
not a paper result. The full configs target 384-pixel fine-tuning and an
effective batch size of 512. The physical batch sizes are starting values:
measure GPU memory and throughput on the A6000 before committing to 10,000
steps. Change the physical batch and accumulation count together to preserve
the effective batch size.

Use the 2% held-out training split to choose a learning rate from the paper's
grid (0.001, 0.003, 0.01, 0.03). Then make a final config with a new run name,
the chosen learning rate, and `validation_fraction: 0.0` to retrain on all
training images. Evaluate its `last.pt` checkpoint on the test set. Do not use
test results to select a learning rate. The demo notebook can launch these
commands but the training code stays in Python files.

## Fidelity notes

The checkpoint mapping handles class and patch position embeddings separately.
For 224-to-384 transfer it uses bilinear grid interpolation with aligned
corners, corresponding to the linear grid interpolation in the supplied JAX
repository. The CIFAR transforms approximate its random crop and horizontal
flip; PyTorch and TensorFlow image decoding/interpolation can differ slightly.
Record those differences, along with checkpoint ID, library versions, seed,
batch size, and GPU runtime, in the final report.
