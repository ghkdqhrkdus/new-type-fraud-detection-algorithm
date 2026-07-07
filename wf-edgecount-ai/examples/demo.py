import os
import json
import sys

# Append the parent directory to python path to import the local wf_edgecount package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wf_edgecount import WeightedEdgeCountClassifier

def main():
    # 1. Load sample dataset
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    train_X = data["train_X"]
    train_y = data["train_y"]
    test_X = data["test_X"]
    test_y = data["test_y"]
    
    print("[INFO] Dataset loaded successfully.")
    print(f"       Training samples: {len(train_X)}")
    print(f"       Testing samples : {len(test_X)}")
    
    # 2. Initialize classifier
    # Using default thresholds
    clf = WeightedEdgeCountClassifier(
        min_score=1.5,
        min_match_ratio=0.25,
        margin_threshold=0.3
    )
    
    # 3. Train model on the sparse data (Graph A construction)
    print("\nTraining WeightedEdgeCountClassifier...")
    clf.fit(train_X, train_y)
    print("[SUCCESS] Model trained.")
    
    # 4. Predict test transactions
    print("\nRunning batch predictions...")
    preds = clf.predict(test_X)
    
    for idx, (pred, true) in enumerate(zip(preds, test_y)):
        print(f"  Sample #{idx+1} | True Label: {true:15s} -> Predicted: {pred}")
        
    # 5. Explain prediction pathway for the unknown/anomaly case
    print("\n" + "="*50)
    print(" Running Detailed Decision Explanation Pathway")
    print("="*50)
    
    # We will explain the third test transaction (Smishing, which should be flagged as Unknown)
    target_tx = test_X[2]
    clf.explain(target_tx)

if __name__ == "__main__":
    main()
