# Third-party code

These notices apply to their respective components. They do not grant a license to unrelated code.

- The training pipeline extends [llm-optimizer-benchmark](https://github.com/epfml/llm-optimizer-benchmark), distributed under the [Apache License 2.0](LICENSE). The experiment configuration, optimizers, logging, checkpoint handling and noise measurements have been modified.
- The GPT implementation and data utilities draw on [nanoGPT](https://github.com/karpathy/nanoGPT). See the [MIT notice](licenses/nanoGPT.txt).
- The Lion implementation adapts [Google Research's PyTorch implementation](https://github.com/google/automl/blob/master/lion/lion_pytorch.py) (Copyright 2023 Google Research. All Rights Reserved.) under the [Apache License 2.0](LICENSE). The initial momentum uses the first gradient.
- The matrix optimizer adapts [Muon](https://github.com/KellerJordan/Muon) and [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) ([MIT notice](licenses/Muon.txt)), and draws on the [Megatron-LM distributed Muon implementation](https://github.com/toothacher17/Megatron-LM/tree/moonshot/distributedmuon-impl) ([NVIDIA notice](licenses/Megatron-LM.txt)). The learning-rate scaling follows [Moonlight](https://github.com/MoonshotAI/Moonlight).
- The log-norm tail index estimator follows [Simsekli et al.](https://github.com/umutsimsekli/sgd_tail_index). This implementation pools block statistics across workers before inversion.

The linked datasets and model weights are not distributed with the code.
