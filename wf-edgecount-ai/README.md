# wf-edgecount-ai

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.7%2B-blue.svg)](https://www.python.org/)

**Explainable Few-Shot Anomaly Detection using Weighted Frequency-Pruned EdgeCount.**

> [!WARNING]
> **Experimental Prototype**: This library is currently in an experimental prototype state. It is designed for research, evaluation, and proof-of-concept testing in fraud detection and explainable anomaly detection systems.

---

## 30-Second Quickstart

`wf-edgecount-ai` is a lightweight, graph-based classification and anomaly detection library designed for **data-scarce (few-shot)** and **noisy** categorical datasets. 

It constructs a bipartite relationship graph of feature co-occurrences (Graph A), prunes random noise, weights edges using a custom TF-IDF formula, and identifies new/unknown patterns (Graph B anomalies) without prior training on the unknown class.

### 10-Line Code Example

```python
from wf_edgecount import WeightedEdgeCountClassifier

# 1. Initialize classifier with custom thresholds
clf = WeightedEdgeCountClassifier(min_score=1.5, min_match_ratio=0.25)

# 2. Train on sparse categorical transactions (e.g., normal vs voice_phishing)
clf.fit(train_X, train_y)  # X is a list of dicts, y is a list of strings

# 3. Predict transaction labels (flags unseen mixtures as 'Unknown')
predictions = clf.predict(test_X)

# 4. Print transparent, step-by-step decision pathway readouts
clf.explain(test_X[0])
```

---

## Core Algorithm Paradigm

Unlike traditional ML classifiers (e.g., Random Forest) that build axis-aligned decision tree splits and struggle in sparse, high-dimensional spaces (the *Curse of Dimensionality*), `wf-edgecount-ai` maps transactions directly into a **co-occurrence network**.

```
    Categorical Input                     Pairwise Edge Mapping (Graph A)
[device: new, amount: high]   ===>   (device:new) <--- TF-IDF Weight ---> (amount:high)
```

1. **Dynamic Frequency Pruning**: Filter out random noise (e.g. data entry errors) during training by removing edges occurring below a 10% label-frequency threshold.
2. **TF-IDF Edge Weighting**: Specific indicators of a class receive high weights via Inverse Class Frequency (IDF), while generic background characteristics are discounted.
3. **Template Match Ratio**: Compares matching weights against the *Ideal Template Score* ($IdealScore(L)$). If a test instance matches less than $25\%$ of the template or is ambiguous, it is safely isolated as `Unknown` (anomalous).

---

## Installation

```bash
# Clone the repository
git clone https://github.com/jinwoo/wf-edgecount-ai.git
cd wf-edgecount-ai

# Install dependencies and package in editable mode
pip install -e .
```

## Running the Examples

### 1. Run the Quick API Demo
Launches a fit/predict/explain routine on a small pre-packaged transaction set:
```bash
python examples/demo.py
```

### 2. Run the Benchmark Simulation
Runs a noise-tolerant comparison benchmark between `WF-EdgeCount` and `RandomForest` at $K=30$ features from 5 to 500 samples:
```bash
python benchmark.py
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
