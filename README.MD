# GPT-2 (124M) from Scratch: Pretraining on FineWeb-Edu (10B)
A from-scratch PyTorch implementation of the GPT-2 (124M) architecture, pretrained on 10 billion tokens of the FineWeb-Edu dataset. This project replicates the original training pipeline and includes optimizations for efficient inference.

# 📊 Results

Final Validation Loss: 3.0547 after 19,073 training steps.

gpt-from-sc/GPT-2 124M/loss_curve.png

Training Throughput: ~178,000 tokens/sec (with torch.compile and bfloat16 on a single A100 - 80 GB).

# Model & Training Details
Architecture: GPT-2 (124M params) with 12 layers, 12 attention heads, and an embedding dimension of 768.

Tokenizer: GPT-2 BPE (tiktoken).
(if you dont know what that is, use https://tiktokenizer.vercel.app/ and select GPT-2 in the dropdown for  aquick viz!).

Dataset: HuggingFaceFW/fineweb-edu (10B token sample).

Hardware: 1x NVIDIA A100 80GB.

Training Time: ~10-12 hours.

# Inference Optimizations
I later added 2 optimisations to go above andbeyond the original tutorial.
1. KV Cache implementation (noticeable speedup)


KV Cache (inference_kv.py): Caches Key and Value matrices during generation, reducing per-token latency for long sequences. This converts generation complexity from O(T^2) to O(T)

2. Float 32 to INT8 quantsation

Dynamic Quantization (inference.py): Converts the model's Linear layers to 8-bit integers (int8) -> reducing the model size from 498 MB to 281.8 MB (1.8x smaller) without retraining.

# Quick start!
Install dependencies:

```
pip install torch tiktoken numpy matplotlib
```

Download the model checkpoint:
You will need the model_19072.pt file. (Email me for link if you want it or just train the model yourself if you have the resources!)

Place it in a folder (I have used: log/) and update the checkpoint_path in the inference scripts.

Run inference with KV Cache:

```
python inference_kv.py
```

# License
This project is open-sourced under the MIT License. The model architecture and training code are based on Andrej Karpathy's educational tutorials.

