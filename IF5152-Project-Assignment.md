# IF5152 Deep Learning for Computer Vision — Reproducibility Project

**Format:** Individual Project  
**Deadline:** Friday, 11 Dec 2026, 23:59 WIB / Western Indonesia Time  
**Primary Compute Environment:** Google Colab (T4 16GB) or Kaggle Notebooks (T4 / P100 16GB); students with access to other accelerators (Apple Silicon `mps`, local/cloud NVIDIA GPUs) may use them.  
**AI Coding Tools:** Permitted and encouraged (with mandatory verification & audit).

---

## 1. Objective

The goal of this individual project is to replicate key empirical results from a research paper across any of the four IF5152 course streams (Video Understanding, Generative Models, 3D Computer Vision, or Deployment & Edge AI) and write a rigorous Reproducibility & Failure-Analysis Report explaining:
1. **How you replicated the paper's results** (exact setup, hyperparameters, dataset subset, and quantitative match/gap), or
2. **Precisely why the results could not be replicated** under your compute, time, or software constraints—supported by concrete diagnostic evidence (compiler/CUDA logs, VRAM/runtime profiling, missing preprocessing details, or a scaled-down surrogate experiment).

> [!IMPORTANT]
> Negative replications are valid and rewarded if you isolate the *exact* technical root cause (e.g., CUDA kernel ABI mismatch on Colab/Kaggle, 16GB VRAM overflow, multi-GPU pretraining budget, dense-vs-sparse kernel gaps, or non-watertight mesh failures) rather than stopping at vague error messages.

---

## 2. Project Tracks (Choose One)

Select one of the nine curated tracks below across the four course streams. Each track is scoped for an individual project on Google Colab / Kaggle (16GB VRAM).

> [!TIP]
> **Custom Paper Option (Requires Instructor Pre-Approval):**  
> You may propose a research paper outside the curated list—especially if it directly supports your undergraduate (*Tugas Akhir*) or master's (*Tesis*) thesis—provided you submit a brief proposal before starting that satisfies all four criteria:
> 1. **Stream Alignment:** Falls under Video Understanding, Generative Models, 3D Computer Vision, or Deployment & Edge AI.
> 2. **Verifiable Quantitative Target:** Names the exact table/figure from a peer-reviewed venue (or reputable arXiv preprint) you will attempt to replicate.
> 3. **Defined Diagnostic / Ablation:** Specifies at least one controlled ablation or stress-test you will run beyond executing a default training script.
> 4. **Same Failure-Analysis Rule:** If the paper cannot be replicated under Colab/Kaggle constraints, you commit to isolating the exact technical root cause (VRAM, CUDA ABI, missing data/hyperparameters) and testing a scaled-down surrogate.

### Stream 1: Video Understanding

| Track | Target Paper & Venue | Replication Scope (Colab / Kaggle) | Common Reproducibility Friction Points | Mandatory Diagnostic / Ablation |
| :--- | :--- | :--- | :--- | :--- |
| **V1: Factorized 3D CNNs** | R(2+1)D (Tran et al., *CVPR 2018*) | Compare R3D-18 vs. R(2+1)D-18 vs. MC3-18 on a UCF101/HMDB51 subset (5–10 classes). | Video decoding I/O bottlenecks on Colab disk; Kinetics-400 pretraining scale; overfitting on small subsets. | Ablate clip length ($8$ vs. $16$ frames) and temporal stride, comparing Top-1 Acc vs. GFLOPs vs. FPS. |
| **V2: Video Transformers** | VideoMAE (Tong et al., *NeurIPS 2022*) or ViViT (Arnab et al., *ICCV 2021*) | Fine-tune a pretrained VideoMAE/ViViT head on a small action subset, and document why from-scratch pretraining cannot be replicated on 1×16GB GPU. | Self-supervised tube-masking pretraining requires 64×V100/A100s; quadratic attention memory at high frame counts. | Compare zero-shot CLIP temporal pooling vs. fine-tuned VideoMAE on motion-heavy vs. appearance-heavy classes. |

### Stream 2: Generative Models

| Track | Target Paper & Venue | Replication Scope (Colab / Kaggle) | Common Reproducibility Friction Points | Mandatory Diagnostic / Ablation |
| :--- | :--- | :--- | :--- | :--- |
| **G1: Diffusion & Fast Sampling** | DDPM (Ho et al., *NeurIPS 2020*) & DDIM (Song et al., *ICLR 2021*) | Train/evaluate DDPM on CIFAR-10 (or CelebA-64 subset) and replicate the DDIM sampling-step vs. FID/IS trade-off. | Paper's 800k-step training exceeds free-tier Colab session limits; FID variance when evaluating on $1\text{k}$ vs. $50\text{k}$ samples. | Measure FID and wall-clock sampling time across $1000 \to 100 \to 50 \to 20$ steps (DDPM vs. DDIM). |
| **G2: Rectified Flow vs. GANs** | Rectified Flow (Liu et al., *ICLR 2023*) or SNGAN (Miyato et al., *ICLR 2018*) | Replicate CIFAR-10 flow matching (straight-line ODE vs. curved diffusion trajectories) or Spectral Normalization stability in GANs. | Mode collapse / discriminator-generator imbalance without SN; ODE solver step sensitivity (Euler vs. RK45). | Ablate 1-step / few-step Euler sampling in Rectified Flow, or with vs. without Spectral Normalization in SNGAN. |

### Stream 3: 3D Computer Vision

| Track | Target Paper & Venue | Replication Scope (Colab / Kaggle) | Common Reproducibility Friction Points | Mandatory Diagnostic / Ablation |
| :--- | :--- | :--- | :--- | :--- |
| **3D-1: Point Clouds** | PointNet (Qi et al., *CVPR 2017*) or DGCNN (Wang et al., *ToG 2019*) | Replicate ModelNet10/40 classification ($1024$ points) and robustness tests. | Missing surface normals vs. XYZ-only; `TNet` $64\times 64$ orthogonality regularizer stability; $k$-NN VRAM scaling in DGCNN. | Test permutation invariance, random Y-axis / $SO(3)$ rotation (with vs. without `TNet`), and point dropout ($1024 \to 128$ pts). |
| **3D-2: Implicit Fields** | DeepSDF (Park et al., *CVPR 2019*) | Replicate auto-decoder SDF fitting on a 5–10 shape subset (ShapeNet/ModelNet) + Marching Cubes extraction + Chamfer evaluation. | Generating watertight ground-truth SDFs from non-watertight CAD meshes; clamped L1 vs. Eikonal loss sensitivity. | Ablate narrow-band surface sampling vs. uniform sampling, and with vs. without Eikonal loss ($\|\nabla_{\mathbf{x}} f_\theta\|_2 = 1$). |
| **3D-3: 3DGS Frontier** | 2DGS (*SIGGRAPH 2024*), Mip-Splatting (*CVPR 2024*), or MVSplat (*ECCV 2024*) | Replicate 1–2 scenes on Colab/Kaggle GPU (or pre-trained 2-view inference for MVSplat), documenting CUDA build / VRAM / multi-GPU blockers. | Compiling `diff-gaussian-rasterization` / `diff-surfel-rasterization` (`nvcc`/PyTorch ABI mismatch, 16GB OOM); MVSplat full training requires 8×A100s. | Compare 3DGS vs. 2DGS/Mip-Splatting (zoom/normal consistency), or wide-baseline failure cases in MVSplat. |

### Stream 4: Deployment & Edge AI

| Track | Target Paper & Venue | Replication Scope (Colab / Kaggle) | Common Reproducibility Friction Points | Mandatory Diagnostic / Ablation |
| :--- | :--- | :--- | :--- | :--- |
| **E1: Quantization & ONNX** | QAT / Integer-Only Inference (Jacob et al., *CVPR 2018*) | Replicate FP32 vs. INT8 PTQ vs. INT8 QAT on ResNet-18/MobileNetV2 (CIFAR-10/ImageNette) + export to ONNX Runtime and benchmark latency/size/accuracy. | PyTorch quantization backend differences (`fbgemm` x86 vs. `qnnpack` ARM); INT8 speedups not appearing on GPU without TensorRT INT8 calibration. | Compare FP32 vs. PTQ vs. QAT accuracy and latency on CPU ONNX Runtime, and diagnose quantization-sensitive layers. |
| **E2: Pruning & Distillation** | Structured Filter Pruning (Li et al., *ICLR 2017*) + Knowledge Distillation (Hinton et al., *2015*) | Replicate unstructured vs. structured channel pruning + KD recovery, measuring actual wall-clock latency & ONNX size vs. theoretical FLOPs. | Unstructured 80% pruning often gives 0% wall-clock speedup on standard dense hardware without specialized sparse kernels. | Plot Sparsity vs. Accuracy vs. Actual Latency (ms) for Unstructured vs. Structured Pruning (with and without KD recovery). |

---

## 3. Recommended Workflow & Milestones

| Phase | Milestone | Key Actions |
| :--- | :--- | :--- |
| **Phase 1** | Paper Deconstruction & Environment Audit | Read the target paper and official repository. Record exact claims (dataset, metrics, GPU hours, dependencies). Check Colab/Kaggle GPU, `nvcc` version, VRAM, and disk space to spot early blockers. |
| **Phase 2** | Baseline Setup & Minimum Viable Run | Use AI coding tools to adapt data loaders, paths, and configs for a 1-scene or category-subset run. Verify end-to-end forward/backward passes and metric logging. |
| **Phase 3** | Full Subset Run or Failure Isolation | Run the target experiment and compare against the paper's table. If blocked (CUDA build error, OOM, missing data), isolate the exact bottleneck and run a scaled-down or pure-PyTorch surrogate test. |
| **Phase 4** | Mandatory Ablation & Visual Evidence | Execute your track's required diagnostic/ablation study. Generate side-by-side renders/samples, failure cases, rate-distortion/loss plots, and VRAM/latency benchmarks. |
| **Phase 5** | Reproducibility Report & Submission | Write the 4–6 page Reproducibility Report, clean up your notebook/scripts with exact reproduction commands, and complete the AI-Usage Audit. |

---

## 4. Reproducibility Report Structure (4–6 Pages)

Write a concise 4–6 page report (`report.md` or `report.pdf`) covering:

1. **Paper Claim Summary:** Exact table/figure from the paper you targeted, including the paper's hardware, dataset, and hyperparameters.
2. **Environment & Implementation Gap Analysis:** Your accelerator (e.g., Colab T4 16GB, Kaggle P100), PyTorch/CUDA versions, and any undocumented hyperparameters, dependency conflicts, or preprocessing gaps discovered.
3. **Replication Results (or Root-Cause Failure Analysis):**
   - Quantitative table comparing Paper Reported vs. Your Replicated Result (and Surrogate/Scaled, if applicable).
   - If the paper could *not* be replicated, provide concrete evidence (compiler/CUDA logs, `torch.cuda.max_memory_allocated()`, step-time extrapolation, or render/latency artifacts) proving why.
4. **Diagnostic & Ablation Study:** Quantitative + visual evidence for your track's mandatory ablation.
5. **AI Coding Tool Audit:**
   - Which AI tool(s) you used and 2–3 tasks they accelerated.
   - At least one specific bug, hallucination, or silent failure introduced by the AI tool (e.g., wrong tensor transpose, deprecated API, incorrect loss scaling, or fabricated metric) and how you diagnosed and fixed it.

---

## 5. Submission & GitHub Repository Guidelines

Host all assignment artifacts in a dedicated GitHub repository and submit via Edunex before Sat, 5 Dec 2026, 23:59 WIB / Western Indonesia Time:

- **Edunex Submission (Mandatory):** You must also submit your work on the Edunex platform to officially declare your submission timestamp and provide your GitHub repository URL, chosen track (or approved custom paper title), and any Colab/Kaggle notebook links. *(The Edunex submission slot will be provided later on.)*
- **Recommended Repository Structure:**
  ```text
  ├── README.md            # Track chosen, environment setup, exact reproduction commands
  ├── requirements.txt     # Pinned package versions used in Colab/Kaggle
  ├── .gitignore           # Exclude raw datasets and large model checkpoints
  ├── notebooks/           # Runnable Colab / Kaggle .ipynb notebooks (with saved outputs)
  ├── src/                 # Modular scripts (if refactored from notebooks)
  ├── results/             # Plots, rendered samples, benchmark tables, and error logs
  └── report.pdf           # (or report.md) Your 4–6 page Reproducibility Report
  ```
- **Do Not Commit Datasets or Large Checkpoints:** Use `.gitignore` to exclude `data/`, `*.pt`, `*.pth`, `*.onnx`, and `*.zip` files to avoid GitHub's 100 MB limit. If you wish to share trained weights, link them via Google Drive or Hugging Face in your `README.md`.
- **Repository Visibility:** Keep your repository private until after the submission deadline.

---

## 6. Grading Rubric (100 Points)

| Criterion | Weight | What Earns Full Credit |
| :--- | :---: | :--- |
| **Experimental Execution & Rigor** | 30% | Runnable notebook/code with fixed seeds, exact reproduction commands, and honest hardware/metric reporting. |
| **Root-Cause Analysis (Why It Worked or Failed)** | 30% | Deep technical diagnosis of gaps (hyperparameters, data preprocessing, CUDA/VRAM bottlenecks, or hardware/geometry assumptions) backed by evidence. |
| **Diagnostic & Ablation Study** | 20% | Clear quantitative comparison and visual/benchmark evidence demonstrating why a core architectural component matters. |
| **AI Coding Tool Critical Reflection** | 10% | Honest, concrete audit of AI-assisted development, including a real debugging/verification case. |
| **Report Clarity & Presentation** | 10% | Well-structured tables, plots, figures, and concise scientific writing. |
