# KV-Free Transformers: Training Cache-Less Models via Residual Stream Stabilisation

The key-value (KV) cache grows linearly with sequence length and dominates memory during autoregressive transformer inference. We observe that cached keys and values are deterministic projections of the residual stream and therefore carry zero additional information. We formalise this as the **KV-Free identity** and verify exact zero reconstruction error on six pretrained models from four architecture families (135M–4B parameters).

Replacing KV pairs with residual checkpoints yields **6.9–56× per-token compression** and **100% token match** under greedy decoding, while five cache eviction baselines degrade to 5–28%.

Across 48 controlled experiments on two platforms (NVIDIA A800 and Apple M3 Max), raising Adam's β₂ from 0.95 to 0.9999 stabilises the residual stream during training, reducing validation bits-per-byte by **11.4%**. The effective rank of the key projection matrix drops from 84 to 66, concentrating keys into a lower-dimensional subspace.

The entire recipe requires changing one optimizer line and no architectural modification.

## Method Overview

![Method Diagram](MethodDiagram.png)

**Left:** Standard KV cache stores all K/V pairs per layer (136 KB/token on Gemma 3-4B).
**Right — Inference:** KV-Free replaces evicted entries with residual checkpoints (5 KB/token) and recomputes K,V on demand.
**Right — Training:** High β₂ stabilises the residual stream, reducing the effective rank of W_k from 84 to 66 and improving val_bpb by 11.4%.

## Key Results

### β₂ Effect Across Platforms

![Beta2 Sensitivity](fig1_beta2_sensitivity.png)

Validation BPB decreases monotonically as β₂ increases from 0.95 to 0.9999 on both GPU and Apple Silicon. Effective rank tracks this improvement (84 → 66).

### Compression vs. Quality

![Pareto](fig4_pareto.png)

The β₂ recipe accounts for −10.3% of the improvement; LR tuning adds −1.2%; total −11.4%. The champion achieves 10× compression and the best quality simultaneously.

## Champion Configuration

| Parameter | Value |
|-----------|-------|
| Depth | 5 |
| Embedding dim | 384 |
| KV heads | 6 (full attention) |
| Batch size | 8 |
| Learning rate | 7×10⁻⁴ |
| Adam β₂ | **0.9999** |
| val_bpb | **1.245** |
| ρ_KV | **10×** |
| eff_rank | **66** |

## Citation

```bibtex
@article{qasim2025kvfree,
  title={KV-Free Transformers: Training Cache-Less Models via Residual Stream Stabilisation},
  author={Qasim, Kaleem Ullah and Zhang, Jiashu and Shaheen, Muhammad Kafeel and Alharith, Razan and Zhang, Heying},
  year={2025}
}
```

## License

This project is released under the MIT License.
