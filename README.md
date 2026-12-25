# Heavy-tailed noise in language model training

Experiments for [Sign-Based Optimizers Are Effective Under Heavy-Tailed Noise](https://arxiv.org/abs/2602.07425).
The scripts train a 124M-parameter GPT model on English C4 and measure gradient noise at saved model states.

## Setup

Run the commands from the root of this checkout. The default training recipe uses four CUDA GPUs with bfloat16 support, NCCL and PyTorch compilation. Install a CUDA-compatible PyTorch build for your machine.

```bash
conda create -n gradient-noise python=3.11
conda activate gradient-noise
python -m pip install -r requirements.txt
python src/data/c4.py --datasets_dir ./datasets
```

The data script tokenizes the first 4 million English C4 documents with the GPT-2 tokenizer. It holds out 0.01% of these documents for validation. It reuses `datasets/c4/train.bin` and `datasets/c4/val.bin` if both exist. Set `DATASETS_DIR` to use another data directory.

## Train

```bash
bash scripts/train.sh --dry-run
bash scripts/train.sh --check
bash scripts/train.sh --run all
```

Without arguments the launcher prints commands only. Replace `all` with a single optimizer to train just that model. Training prints a new `RUN_DIR` under `RESULTS_DIR` (default: `./results`). Keep this path for analysis. To resume an interrupted run, pass its directory explicitly:

```bash
RUN_DIR=./results/run-XXXXXXXX
RUN_DIR="$RUN_DIR" bash scripts/train.sh --run adamw
```

Replace `run-XXXXXXXX` with the printed directory name. An explicit `--resume_from` on the Python entry point takes priority over automatic resume. The loader accepts checkpoint keys from compiled and uncompiled models. When replaying from an earlier step, the logger backs up the longer CSV before it records new measurements.

The global batch contains 512 sequences of 512 tokens. The scheduler warms up for 1,000 of 10,000 updates and then uses cosine decay. All six runs enable `torch.compile` and use seed 42. Set `NPROC_PER_NODE` to change the worker count while keeping the global batch fixed.

| Optimizer | Peak base LR | Weight decay | Clip norm | Momentum or betas |
| --- | ---: | ---: | ---: | --- |
| adamw | 0.001 | 0.1 | 0.5 | 0.9, 0.999 |
| nsgd | 0.001 | 0.1 | 0.5 | 0.9 |
| signum | 0.001 | 0.1 | 0.5 | 0.9 |
| lion | 0.001 | 0.1 | 0.5 | 0.92, 0.95 |
| muon | 0.002 | 0 | 1.0 | 0.95, no Nesterov |
| muonlight | 0.002 | 0.1 | 0.5 | 0.95, Nesterov |

Signum (momentum SignSGD), Lion and NSGD initialize momentum from the first gradient. NSGD divides the momentum vector by its global Euclidean norm across parameter tensors, as in Algorithm 5. A zero vector gives a zero direction.

Muon and Muonlight use five Newton–Schulz iterations. Their matrix step uses the base rate times `0.2 * sqrt(max(rows, columns))`. Vectors and matrices with at least 10,000 rows use the auxiliary AdamW update with betas (0.9, 0.99). The decay column applies to the decay group only.

Each training loss is the mean over all workers and accumulation microsteps for that logged update. The report plots every logged step and compares runs at the last common step for each metric.

```bash
python plot/show_result.py "$RUN_DIR" --output "$RUN_DIR/training.pdf"
```

## Measure gradient noise

Use the same run directory and optimizer selection as in training. The default target is the middle attention block's `c_attn` weight. Set `LAYER_TYPE=embedding` for a fixed sample of up to 2,048 token-embedding rows.

```bash
bash scripts/noise.sh --dry-run "$RUN_DIR" all
bash scripts/noise.sh --run "$RUN_DIR" all
```

The training script saves five equally spaced checkpoints. To select a subset, pass a space-separated list of saved steps. For example, to measure one frozen state at initialization:

```bash
NOISE_STEPS=0 SAMPLE_ITR=1 bash scripts/noise.sh --run "$RUN_DIR" adamw
```

At each checkpoint the code draws 1,250 single-sequence gradients per worker with replacement. It holds the weights fixed within each measurement and centers the gradients on the mean across all workers. By default it measures up to 100 states starting from the checkpoint, with 256 new gradients per worker at each subsequent state. The training reader resumes at the checkpoint's batch offset. Noise samples use a separate reader.

The default exponent is the pooled log-norm tail index estimate at the checkpoint. Metadata records the raw estimate, the exponent used and all 25 sampled coordinate indices. Positive estimates outside (1, 2] trigger a warning and remain unmodified. For a fixed exponent in (1, 2], set `NOISE_P`. An undefined or nonpositive estimate requires an explicit exponent.

Following Appendix F.5, the two coordinate axes use the same power $p$. For centered matrix samples $N_b$ with $n$ columns, the diagonal weight for each row is

$$
v_i = \left(\frac{1}{Bn}\sum_{b=1}^B\sum_{j=1}^n |N_{b,ij}|^p\right)^{1/p} + 10^{-8}.
$$

Here $B$ counts samples across all workers. Each worker uses the same row weights. The matrix plot compares the nuclear norm of the mean gradient raised to $p$ with

$$
\frac{1}{B}\sum_{b=1}^B\left[\left(\sum_i v_i\right)\left(\sum_{i,j}\frac{|N_{b,ij}|^2}{v_i}\right)\right]^{p/2}.
$$

## Plot and test

Tables and metadata are local by default. Install Jupyter to run [the notebook](plot/plot_fig.ipynb), execute its cells, then pass the appropriate directory:

```python
from pathlib import Path

run = Path("results/run-XXXXXXXX")
tables = run / "noise" / "attention"
process_all(tables, run / "figures")
plot_horizontal_histograms(tables, "norm_val", run / "distributions.pdf")
```

The notebook plots all coordinate groups. It reports non-finite rows and non-positive log coordinates. The histogram includes all finite samples.

W&B is optional. Install `wandb` and set `USE_WANDB=1` to enable it. The scripts respect `WANDB_MODE`. Local CSV export does not require an account.

Run the CPU tests from the repository root without downloading C4:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Reference
```bibtex
@article{yu2026signheavytails,
  title={Sign-Based Optimizers Are Effective Under Heavy-Tailed Noise},
  author={Yu, Dingzhi and Tao, Hongyi and Wan, Yuanyu and Luo, Luo and Zhang, Lijun},
  journal={arXiv preprint arXiv:2602.07425},
  year={2026}
}
```

## Acknowledgements

The training code builds on [llm-optimizer-benchmark](https://github.com/epfml/llm-optimizer-benchmark). The tail index estimator follows [sgd_tail_index](https://github.com/umutsimsekli/sgd_tail_index).

## License

The original code in this repository is licensed under the [Apache License, Version 2.0](LICENSE). Third-party components retain their respective licenses. See [third-party notices](THIRD_PARTY_NOTICES.md) for details.
