# Technical Design Report: Federated Learning with Differential Privacy

## 1. Motivation & Regulatory Context
Centralized machine learning pipelines require pooling raw user records into a single warehouse, creating privacy exposure and compliance risk under **GDPR**, **HIPAA**, and India's **DPDP Act**. This design addresses regulated multi-party training by keeping raw datasets strictly on client silos while sharing only privacy-sanitized model updates.

## 2. System Architecture & Components
1. **Local Client Trainers (Distributed Silos):**
   - Partition non-IID data across simulated client nodes.
   - Train local PyTorch models over private batches using per-sample gradient clipping ($L_2$ norm bound $C$).
2. **Differential Privacy Layer (DP-SGD via Opacus):**
   - Inject calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I)$ into clipped gradients.
   - Track cumulative privacy loss $(\varepsilon, \delta)$ across communication rounds via a Rényi Differential Privacy (RDP) accountant.
3. **Federated Aggregation Server (FedAvg & Robust Defenses):**
   - Aggregate client updates via Federated Averaging (`FedAvg`) across synchronous rounds.
   - Implement **Krum / Coordinate-wise Trimmed Mean** defenses to isolate poisoned or Byzantine client gradients.

## 3. Planned Experimental & Evaluation Protocol
- **Baselines to Compare:** Centralized training vs. Standard Federated (`FedAvg`) vs. Differentially Private Federated (`FedAvg + DP-SGD`) across multiple privacy budgets ($\varepsilon \in \{1.0, 3.0, 8.0\}$).
- **Privacy Stress Tests:** Membership Inference Attack (MIA) AUC reduction before and after Differential Privacy, plus accuracy resilience under simulated label-flipping / Byzantine clients.

## 4. Next Implementation Milestones
- [ ] Implement synthetic / benchmark tabular & medical data partitioning (`non-IID` Dirichlet split)
- [ ] Build standalone `FedAvg` + Opacus training loop and Flower (`flwr`) client/server runner
- [ ] Log privacy-utility tradeoff curves ($\varepsilon$ vs. Accuracy) and Byzantine defense benchmarks
