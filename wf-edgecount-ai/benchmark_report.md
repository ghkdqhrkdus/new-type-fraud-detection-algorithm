# Benchmark Report: WF-EdgeCount vs Random Forest (K=30)

Comparative evaluation of explainable few-shot anomaly detection vs. standard supervised ML.

| Size | Model | Known Accuracy | Unknown Recall | False Unknown Rate | Avg Inference Time |
|---|---|---|---|---|---|
| N=5 | WF-EdgeCount | 91.3% | 91.7% | 8.7% | 1.004 ms |
| N=5 | RandomForest | 90.5% | 0.0% | 9.5% | 0.090 ms |
| N=25 | WF-EdgeCount | 97.6% | 100.0% | 2.4% | 1.609 ms |
| N=25 | RandomForest | 100.0% | 79.2% | 0.0% | 0.087 ms |
| N=100 | WF-EdgeCount | 96.0% | 100.0% | 4.0% | 1.154 ms |
| N=100 | RandomForest | 100.0% | 16.7% | 0.0% | 0.078 ms |
| N=200 | WF-EdgeCount | 95.2% | 100.0% | 4.8% | 0.970 ms |
| N=200 | RandomForest | 98.4% | 12.5% | 1.6% | 0.087 ms |
| N=500 | WF-EdgeCount | 94.4% | 100.0% | 5.6% | 1.296 ms |
| N=500 | RandomForest | 99.2% | 37.5% | 0.8% | 0.074 ms |
