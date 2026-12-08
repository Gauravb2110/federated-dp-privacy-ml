# Privacy-Preserving Federated Learning with Differential Privacy

> **Project Status:** Architecture & Technical Design Specification (*Code implementation scheduled next*).

Decentralized machine learning architecture enabling multiple distributed institutions (e.g., hospitals or financial nodes) to collaboratively train predictive models **without centralizing raw sensitive data**, paired with formal **$(\varepsilon, \delta)$-Differential Privacy** gradient noise guarantees and **Byzantine-robust aggregation**.

## Core Architecture
```text
Client 1 (Local Data) -> Local Train + Clip/DP Noise -> Gradients \
Client 2 (Local Data) -> Local Train + Clip/DP Noise -> Gradients  --> Central Aggregator (FedAvg / Krum)
Client N (Local Data) -> Local Train + Clip/DP Noise -> Gradients /          |
                                                                 Privacy Budget Tracker (epsilon, delta)
```

## Planned Tech Stack
- **Federated Learning:** Flower (`flwr`), custom FedAvg / FedProx aggregation
- **Differential Privacy:** Opacus (PyTorch DP-SGD), Gaussian noise calibration & privacy accountant
- **Robustness & Auditing:** Byzantine fault injection & Krum / Trimmed-Mean defense, membership inference audit
- **Experimentation:** Python, PyTorch, Scikit-learn, Matplotlib

## Documentation
- See [DESIGN_REPORT.md](DESIGN_REPORT.md) for the mathematical design, privacy-utility evaluation protocol, and planned milestones.
