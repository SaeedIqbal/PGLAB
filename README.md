# Physics-Grounded Lifelong Anomaly Bottleneck (PGLAB)

**PGLAB** is a unified framework for trustworthy, adaptive, and efficient industrial anomaly detection that resolves the *representation trilemma*: the simultaneous pursuit of **open-world generalization**, **physics-grounded interpretability**, and **lifelong computational efficiency** under non-stationary, data-scarce, and multi-sensor conditions.

> **Paper**: *[Physics-Grounded Lifelong Anomaly Bottleneck (PGLAB): A Unified Framework for Trustworthy Industrial Anomaly Detection under Open-World Dynamics](https://arxiv.org/abs/XXXX.XXXXX)*  
> **Authors**: Saeed Iqbal  
> **Affiliation**: College of Mechatronics and Control Engineering, Shenzhen University

---

## 📌 Highlights

- ✅ **Continual Physical Prior Learning**: Adapts dictionary priors (e.g., ink diffusion, PCB connectivity) to new product variants without catastrophic forgetting.
- ✅ **Invertible Unlearning Mechanism**: Automatically corrects false alarms by selectively removing the influence of outdated or invalid physical assumptions.
- ✅ **Cross-Modal Physics Consistency**: Enforces first-principles laws (e.g., thermo-mechanical coupling, electrical continuity) as hard constraints across sensor modalities.
- ✅ **<1M Parameters, >100 FPS**: Lightweight architecture suitable for real-time edge deployment.
- ✅ **State-of-the-Art Performance**: Outperforms SOTA on MVTec AD, BTAD, VisA, and ISP-AD under extreme data scarcity and open-world protocols.

---

## 🧠 Core Innovation: Addressing the Representation Trilemma

Industrial Anomaly Detection (IAD) faces a fundamental challenge: simultaneously achieving:

1.  **Open-World Generalization**: Performing well on unseen product variants and evolving processes.
2.  **Physics-Grounded Interpretability**: Defining anomalies based on physical implausibility, not just statistical deviation.
3.  **Lifelong Computational Efficiency**: Maintaining performance over time with minimal computational resources.

Existing methods struggle with one or more of these due to static priors, lack of unlearning, and ignoring cross-modal physical consistency. PGLAB uniquely addresses all three through its four synergistic stages.

---

## 🗂️ Code Structure

```bash
pglab/
├── configs/                       # Dataset/model configurations (YAML)
│   ├── mvtec.yaml
│   ├── btad.yaml
│   ├── visa.yaml
│   └── ispad.yaml
├── data/                          # Dataset loaders and preprocessing
│   ├── __init__.py
│   ├── mvtec_ad.py
│   ├── btad.py
│   ├── visa.py
│   └── ispad.py
├── models/
│   ├── __init__.py
│   ├── physics_guided_compression.py      # Stage 1: ISTA unfolding + dictionary refinement
│   ├── adaptive_aggregation.py              # Stage 2: Uncertainty-aware fusion
│   ├── cross_modal_compression.py          # Stage 3: Shared bottleneck + physics loss
│   ├── lifelong_learning.py                # Stage 4: EWC + unlearning operator
│   └── backbone/                           # CNN (PGLABCNN) & ViT (PGLABViT)
├── utils/
│   ├── __init__.py
│   ├── metrics.py                 # AUROC, PRO, F1, FAR
│   ├── physics.py                 # Thermo-mechanical, electrical consistency
│   └── visualization.py           # Plotting utilities
├── experiments/
│   ├── __init__.py
│   ├── train.py                   # Training script
│   ├── evaluate.py                # Evaluation script
│   └── continual_learning.py     # Sequential task training
├── README.md
└── requirements.txt
```

---

## 🔬 Methodology

PGLAB consists of four integrated stages:

1.  **Physics-Guided Compression**: Projects raw sensor data onto a sparse, physics-aware dictionary (e.g., ink diffusion kernels, PCB connectivity graphs) using an ISTA-based unfolding network. Dictionary atoms are refined based on task-specific priors (e.g., depression angle in SAR).
2.  **Adaptive Aggregation**: Fuses multi-stage reconstructions using uncertainty-aware weights. Weights are computed by a shared fusion unit considering reconstruction error (uncertainty) and gradient magnitude (salience).
3.  **Cross-Modal Semantic Compression**: Reconstructs all sensor modalities (RGB, depth, thermal, logs) from a shared latent code. A physics-aware bottleneck enforces first-principles laws (e.g., `∇ · σ = ρ c_p ∂T/∂t`) as a hard constraint during reconstruction.
4.  **Lifelong Learning & Unlearning**: Employs Elastic Weight Consolidation (EWC) to prevent catastrophic forgetting when learning new tasks. Includes a replay buffer. Implements an invertible unlearning operator to selectively remove the influence of flawed priors when false alarms occur.

---

## 📊 Evaluation Metrics

We report standard metrics for anomaly detection:

- **Pixel-level**: AUROC (%), PRO@30% (%)
- **Image-level**: F1-score (%), Accuracy (%)
- **Trustworthiness**: False Alarm Rate (FAR %)
- **Efficiency**: Model Parameters (M), Frames Per Second (FPS)

**Protocols**:
- **Data Scarcity**: 5–10 normal samples per class.
- **Open-World Generalization**: Sequential introduction of new product variants.
- **Continual Learning**: Retaining performance on old tasks.
- **Unlearning**: Triggered correction of false alarms.
- **Cross-Modal Ablation**: Performance with/without depth/thermal/logs.

---

## ⚙️ Training Protocol

- **Optimizer**: AdamW (`lr=2e-4`, `weight_decay=0.05`)
- **Scheduler**: OneCycleLR
- **Epochs**: 100
- **Batch Size**: 16
- **Hardware**: 1x NVIDIA RTX 3090 (24GB VRAM)
- **Frameworks**: PyTorch, NumPy, SciPy, Matplotlib

### Key Hyperparameters

| Parameter | Symbol | Value | Description |
| :--- | :--- | :--- | :--- |
| Physics Weight | `eta` | `1e4` | Enforces cross-modal consistency |
| Sparsity Weight | `lambda_sp` | `300` | L1 reg. in ISTA |
| Uncertainty Weight | `beta` | `5.0` | Balances residual vs salience |
| EWC Coefficient | `lambda_ewc` | `5000` | Prevents forgetting |
| TV Smoothness | `beta_tv` | `1.0` | Spatial smoothness |
| Unlearning Rate | `eta_unl` | `1e-2` | Gradient step for unlearning |

---

## 🧱 Strengths of PGLAB

1.  **Trustworthy Detection**: Defines anomalies via *physical implausibility*, drastically reducing false alarms caused by benign variations.
2.  **Adaptability**: Continuously learns and updates physical priors, adapting to new products and processes.
3.  **Self-Correction**: Can unlearn invalid assumptions, improving reliability over time.
4.  **Efficiency**: Lightweight architecture (<1M params) enables deployment on resource-constrained edge devices.
5.  **Generalization**: Demonstrates robust performance across diverse industrial domains (textiles, PCBs, assemblies, screen printing).

---

## ❌ Issues/Gaps in SOTA

1.  **Static Priors**: Most methods (e.g., PaDiM, SPADE) use fixed assumptions (symmetry, homogeneity) that break under product redesigns (e.g., asymmetric PCBs in BTAD).
2.  **No Unlearning**: Models like EWC and iCaRL prevent forgetting but cannot correct *false positives* arising from invalid priors (e.g., non-uniform ink in ISP-AD).
3.  **Single-Modality Focus**: Ignoring cross-modal correlations (e.g., RGB + depth + thermal) leads to high false positives from sensor noise mimicking defects (e.g., shadows in VisA).
4.  **Lack of Interpretability**: Statistical outliers are flagged as anomalies without linking to physical causes, reducing trust in automated systems.

---

## 📦 Datasets

PGLAB is evaluated on four industrial anomaly detection benchmarks:

| Dataset | Description | Modalities | Link / Reference |
| :--- | :--- | :--- | :--- |
| **MVTec AD** | 15 object/texture categories | RGB | [MVTec](https://www.mvtec.com/company/research/mvtec-ad/), [1] |
| **BTAD** | 3 PCB product types | RGB | [BTAD](https://datasetninja.com/btad), [2] |
| **VisA** | 12 complex assemblies | RGB, Depth, Thermal | [VisA](https://github.com/amazon-science/spot-diff), [3] |
| **ISP-AD** | Screen printing defects | RGB, Process Logs (Pressure, Temp) | [ISP-AD](https://doi.org/10.5281/zenodo.14911042), [4] |

### Dataset References

1.  P. Bergmann et al., “MVTec AD – A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” *CVPR*, 2019. [DOI](https://doi.org/10.1109/CVPR.2019.00982)
2.  P. Mishra et al., “VT-ADL: A Vision Transformer Network for Image Anomaly Detection and Localization,” *IEEE ISIE*, 2021. [DOI](https://doi.ieeecomputersociety.org/10.1109/ISIE50273.2021.9576410)
3.  Z. Zou et al., “SPOT: Scalable Procedure Optimization Toolbox for Unsupervised Defect Detection,” *arXiv*, 2022. [arXiv](https://arxiv.org/abs/2202.13301)
4.  ISP-AD Krassnig et al., “ISP-AD: A large-scale real-world dataset for advancing industrial anomaly detection with synthetic and real defects,” 2025 ([arXiv preprint arXiv:2503.04997](https://arxiv.org/abs/2503.04997)).

---

## ▶️ Quick Start

### Installation

```bash
git clone https://github.com/SaeedIqbal/PGLAB.git
cd PGLAB
pip install -r requirements.txt
```

### Training

```bash
# Train on MVTec AD bottle category
python experiments/train.py --config configs/mvtec.yaml

# Run continual learning on BTAD products
python experiments/continual_learning.py --config configs/btad.yaml
```

### Evaluation

```bash
# Evaluate on VisA candle category
python experiments/evaluate.py --config configs/visa.yaml
```

---

## 📚 Citation

If you use PGLAB in your research, please cite our paper:

```bibtex
@article{iqbal2025pglab,
  title={Physics-Grounded Lifelong Anomaly Bottleneck (PGLAB): A Unified Framework for Trustworthy Industrial Anomaly Detection under Open-World Dynamics},
  author={Iqbal, Saeed},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Dataset licenses apply separately (see links above).

---

## 🙏 Acknowledgements

This work was supported in part by the Guangdong Major Project of Basic and Applied Basic Research (No. 2023B0303000009).
```
