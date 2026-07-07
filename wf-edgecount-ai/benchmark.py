import time
import random
import numpy as np
from wf_edgecount import WeightedEdgeCountClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder

def generate_scale_dataset(num_samples, num_features, ratios, noise=0.10):
    dataset = []
    labels = list(ratios.keys())
    probs = list(ratios.values())
    
    for _ in range(num_samples):
        label = np.random.choice(labels, p=probs)
        features = {}
        
        for i in range(num_features):
            feat_name = f"f{i}"
            
            if label == "normal":
                if i < num_features // 2:
                    val = "val0" if random.random() < 0.8 else random.choice(["val1", "val2", "val3"])
                else:
                    val = "val1" if random.random() < 0.8 else random.choice(["val0", "val2", "val3"])
            elif label == "voice_phishing":
                if i < num_features // 2:
                    val = "val2" if random.random() < 0.8 else random.choice(["val0", "val1", "val3"])
                else:
                    val = "val3" if random.random() < 0.8 else random.choice(["val0", "val1", "val2"])
            elif label == "smishing":
                if i < num_features // 2:
                    val = "val0" if random.random() < 0.8 else random.choice(["val1", "val2", "val3"])
                else:
                    val = "val3" if random.random() < 0.8 else random.choice(["val0", "val1", "val2"])
            else:
                val = random.choice(["val0", "val1", "val2", "val3"])
                
            if random.random() < noise:
                val = random.choice(["val0", "val1", "val2", "val3"])
                
            features[feat_name] = val
            
        dataset.append((features, label))
    return dataset

# Scikit-learn Random Forest Wrapper
class RandomForestWrapper:
    def __init__(self, confidence_threshold=0.6):
        self.clf = RandomForestClassifier(n_estimators=100, random_state=42)
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.confidence_threshold = confidence_threshold
        self.feature_names = []

    def fit(self, X, y):
        self.feature_names = list(X[0].keys())
        # Convert dict to array
        X_arr = [[item[f] for f in self.feature_names] for item in X]
        # Encode categorical to one-hot
        X_encoded = self.encoder.fit_transform(X_arr)
        self.clf.fit(X_encoded, y)

    def predict(self, X):
        X_arr = [[item[f] for f in self.feature_names] for item in X]
        X_encoded = self.encoder.transform(X_arr)
        
        probs = self.clf.predict_proba(X_encoded)
        classes = self.clf.classes_
        
        predictions = []
        for prob in probs:
            max_idx = np.argmax(prob)
            max_prob = prob[max_idx]
            
            if max_prob < self.confidence_threshold:
                predictions.append("Unknown")
            else:
                predictions.append(classes[max_idx])
        return predictions

def main():
    train_sizes = [5, 25, 100, 200, 500]
    num_features = 30
    noise = 0.10
    test_size = 150
    
    print("="*80)
    print(f" COMPARATIVE BENCHMARK: WF-EDGECOUNT VS RANDOMFOREST (K={num_features} Features)")
    print("="*80)
    print(f"Environment: Noise = {noise:.0%}, Test Samples = {test_size}\n")
    
    # Generate fixed test set containing unknown class
    test_ratios = {"normal": 0.7, "voice_phishing": 0.15, "smishing": 0.15}
    test_data = generate_scale_dataset(test_size, num_features, test_ratios, noise)
    X_test = [item[0] for item in test_data]
    y_test = [item[1] for item in test_data]
    
    results = {}
    
    for size in train_sizes:
        print(f"Evaluating Train Size = {size}...")
        train_ratios = {"normal": 0.8, "voice_phishing": 0.2}
        train_data = generate_scale_dataset(size, num_features, train_ratios, noise)
        X_train = [item[0] for item in train_data]
        y_train = [item[1] for item in train_data]
        
        results[size] = {}
        
        # Instantiate models with scaled optimal thresholds
        models = {
            "WF-EdgeCount": WeightedEdgeCountClassifier(
                min_score=1.5 * ((num_features / 9.0) ** 2),
                min_match_ratio=0.35,
                margin_threshold=0.3 * ((num_features / 9.0) ** 2)
            ),
            "RandomForest": RandomForestWrapper(confidence_threshold=0.6)
        }
        
        for name, model in models.items():
            # Fit
            t0 = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - t0
            
            # Predict
            t0 = time.time()
            predictions = model.predict(X_test)
            inference_time = time.time() - t0
            avg_inf_ms = (inference_time / len(X_test)) * 1000.0
            
            # Calculate metrics
            correct_known = 0
            total_known = 0
            true_unknown = 0
            detected_unknown = 0
            false_unknown = 0
            
            for pred, true in zip(predictions, y_test):
                is_true_unknown = (true == "smishing")
                is_pred_unknown = (pred == "Unknown")
                
                if is_true_unknown:
                    true_unknown += 1
                    if is_pred_unknown:
                        detected_unknown += 1
                else:
                    total_known += 1
                    if is_pred_unknown:
                        false_unknown += 1
                    elif pred == true:
                        correct_known += 1
                        
            acc = correct_known / total_known if total_known > 0 else 0.0
            recall = detected_unknown / true_unknown if true_unknown > 0 else 0.0
            false_unk_rate = false_unknown / total_known if total_known > 0 else 0.0
            
            results[size][name] = {
                "accuracy": acc,
                "recall": recall,
                "false_unknown": false_unk_rate,
                "inf_time": avg_inf_ms
            }
            
    # Print Console Summary
    print("\n" + "="*90)
    print(" BENCHMARK COMPARISON SUMMARY TABLE")
    print("="*90)
    print(f"{'Size':6s} | {'Model':12s} | {'Known Acc':10s} | {'Unknown Recall':14s} | {'False Unknown':13s} | {'Inf Time':10s}")
    print("-" * 90)
    
    for size in sorted(results.keys()):
        for model in ["WF-EdgeCount", "RandomForest"]:
            metrics = results[size][model]
            print(f"N={size:<4d} | {model:12s} | {metrics['accuracy']*100.0:9.1f}% | {metrics['recall']*100.0:13.1f}% | {metrics['false_unknown']*100.0:12.1f}% | {metrics['inf_time']:7.3f} ms")
    print("="*90 + "\n")
    
    # Save markdown report
    import os
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Benchmark Report: WF-EdgeCount vs Random Forest (K={num_features})\n\n")
        f.write("Comparative evaluation of explainable few-shot anomaly detection vs. standard supervised ML.\n\n")
        f.write("| Size | Model | Known Accuracy | Unknown Recall | False Unknown Rate | Avg Inference Time |\n")
        f.write("|---|---|---|---|---|---|\n")
        for size in sorted(results.keys()):
            for model in ["WF-EdgeCount", "RandomForest"]:
                metrics = results[size][model]
                f.write(f"| N={size} | {model} | {metrics['accuracy']*100.0:.1f}% | {metrics['recall']*100.0:.1f}% | {metrics['false_unknown']*100.0:.1f}% | {metrics['inf_time']:.3f} ms |\n")
        print("[SUCCESS] benchmark_report.md generated successfully.")

if __name__ == "__main__":
    main()
