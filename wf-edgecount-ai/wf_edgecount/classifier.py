import networkx as nx
import math

class WeightedEdgeCountClassifier:
    def __init__(self, min_score=1.5, min_match_ratio=0.25, margin_threshold=0.3):
        """
        min_score: Minimum sum of edge weights required to classify as a known label.
        min_match_ratio: Minimum ratio of Score(L) / IdealScore(L) to classify as a known label.
        margin_threshold: Minimum difference in Score(L) between top and runner-up label.
        """
        self.min_score = min_score
        self.min_match_ratio = min_match_ratio
        self.margin_threshold = margin_threshold
        
        # Graph A (Verified Graph)
        # Nodes: feature tuple (name, val)
        # Edges have attribute 'weights' (dict of label: float) and 'labels' (set)
        self.graph_a = nx.Graph()
        
        # Graph B (Candidate Graph)
        self.graph_b = nx.Graph()
        
        self.labels = set()
        self.candidate_instances = []
        self.class_edge_weights = {}

    def fit(self, X, y):
        """
        Train Graph A on labeled dataset using frequency-based pruning and TF-IDF weights.
        X: List of feature dicts, e.g., [{"device": "new", "amount": "high"}, ...]
        y: List of label strings, e.g., ["normal", "voice_phishing", ...]
        """
        self.graph_a.clear()
        self.labels = set(y)
        
        # 1. Count co-occurrences and occurrences per label
        label_instances = {label: 0 for label in self.labels}
        node_counts = {label: {} for label in self.labels}
        edge_counts = {label: {} for label in self.labels}
        
        for features, label in zip(X, y):
            label_instances[label] += 1
            feature_tuples = [(k, v) for k, v in features.items()]
            
            # Count nodes
            for ft in feature_tuples:
                node_counts[label][ft] = node_counts[label].get(ft, 0) + 1
                
            # Count edges
            n = len(feature_tuples)
            for i in range(n):
                for j in range(i + 1, n):
                    ft1, ft2 = feature_tuples[i], feature_tuples[j]
                    edge = (ft1, ft2) if ft1 < ft2 else (ft2, ft1)
                    edge_counts[label][edge] = edge_counts[label].get(edge, 0) + 1
                    
        # 2. Prune and register in Graph A
        for label in self.labels:
            total_samples = label_instances[label]
            
            # Dynamic pruning count threshold: require at least 10% frequency (with a minimum of 2)
            min_count = max(2, int(0.10 * total_samples)) if total_samples >= 10 else 1
            
            # Register nodes
            for ft, count in node_counts[label].items():
                if count >= min_count:
                    if not self.graph_a.has_node(ft):
                        self.graph_a.add_node(ft, labels=set())
                    self.graph_a.nodes[ft]['labels'].add(label)
                    
            # Register edges
            for edge, count in edge_counts[label].items():
                if count >= min_count:
                    ft1, ft2 = edge
                    if (self.graph_a.has_node(ft1) and label in self.graph_a.nodes[ft1]['labels'] and
                        self.graph_a.has_node(ft2) and label in self.graph_a.nodes[ft2]['labels']):
                        
                        if not self.graph_a.has_edge(ft1, ft2):
                            self.graph_a.add_edge(ft1, ft2, labels=set(), weights={})
                        
                        self.graph_a.edges[ft1, ft2]['labels'].add(label)
                        if 'counts' not in self.graph_a.edges[ft1, ft2]:
                            self.graph_a.edges[ft1, ft2]['counts'] = {}
                        self.graph_a.edges[ft1, ft2]['counts'][label] = count

        # 3. Calculate TF-IDF weights for edges in Graph A
        edge_class_occurrences = {}
        for u, v, data in self.graph_a.edges(data=True):
            edge_class_occurrences[(u, v)] = len(data.get('labels', set()))
            
        num_classes = len(self.labels)
        
        for u, v, data in self.graph_a.edges(data=True):
            edge = (u, v)
            k = edge_class_occurrences[edge]
            # IDF = log(NumClasses / k + 1)
            idf = math.log((num_classes / k) + 1.0)
            
            raw_counts = data.get('counts', {})
            for label in data['labels']:
                # TF = count(e, L) / Total instances of L
                count = raw_counts.get(label, 1)
                tf = count / label_instances[label]
                data['weights'][label] = tf * idf
                
            # Clean up temporary counts
            if 'counts' in data:
                del data['counts']
                
        # 4. Precompute sorted edge weights for O(1) IdealScore queries
        self._precompute_edge_weights()

    def _precompute_edge_weights(self):
        """
        Precompute sorted edge weights per label to avoid sorting on the inference hot path.
        """
        self.class_edge_weights = {label: [] for label in self.labels}
        for u, v, data in self.graph_a.edges(data=True):
            for label in data.get('labels', set()):
                w = data['weights'].get(label, 0.0)
                self.class_edge_weights[label].append(w)
                
        for label in self.labels:
            self.class_edge_weights[label].sort(reverse=True)

    def predict_detailed(self, features):
        """
        Run inference on a single transaction and return a detailed result dict.
        """
        test_features = [(k, v) for k, v in features.items()]
        n = len(test_features)
        
        # 1. Generate all test edges
        test_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                ft1, ft2 = test_features[i], test_features[j]
                edge = (ft1, ft2) if ft1 < ft2 else (ft2, ft1)
                test_edges.append(edge)
                
        total_test_edges = len(test_edges)
        
        # 2. Score for each label
        label_scores = {label: 0.0 for label in self.labels}
        label_ratios = {label: 0.0 for label in self.labels}
        ideal_scores = {label: 0.0 for label in self.labels}
        matching_edges_by_label = {label: [] for label in self.labels}
        
        for label in self.labels:
            # Ideal Score: Sum of weights of top matching edges (precomputed)
            weights_list = self.class_edge_weights.get(label, [])
            ideal_scores[label] = sum(weights_list[:total_test_edges])
            
            # Actual Score: Sum of weights of matching test edges
            score = 0.0
            for edge in test_edges:
                u, v = edge
                if self.graph_a.has_edge(u, v):
                    data = self.graph_a.edges[u, v]
                    if label in data.get('labels', set()):
                        w = data['weights'].get(label, 0.0)
                        score += w
                        matching_edges_by_label[label].append(edge)
                        
            label_scores[label] = score
            if ideal_scores[label] > 0.0:
                label_ratios[label] = score / ideal_scores[label]
            else:
                label_ratios[label] = 0.0
                
        # 3. Sort labels by Score
        sorted_labels = sorted(label_scores.items(), key=lambda x: x[1], reverse=True)
        
        is_unknown = False
        reason = ""
        predicted_label = "Unknown"
        
        if not sorted_labels or sorted_labels[0][1] == 0.0:
            is_unknown = True
            reason = "No matching edges found in Graph A"
            predicted_label = "Unknown"
        else:
            top_label, top_score = sorted_labels[0]
            second_score = sorted_labels[1][1] if len(sorted_labels) > 1 else 0.0
            top_ratio = label_ratios[top_label]
            
            # Unknown Checks
            if top_score < self.min_score:
                is_unknown = True
                reason = f"Top score ({top_score:.2f}) is below threshold ({self.min_score:.2f})"
                predicted_label = "Unknown"
            elif top_ratio < self.min_match_ratio:
                is_unknown = True
                reason = f"Top match ratio ({top_ratio:.2%}) is below threshold ({self.min_match_ratio:.2%})"
                predicted_label = "Unknown"
            elif (top_score - second_score) < self.margin_threshold:
                is_unknown = True
                reason = f"Ambiguity: score margin between top ({top_label}: {top_score:.2f}) and runner-up ({sorted_labels[1][0]}: {second_score:.2f}) is below margin ({self.margin_threshold:.2f})"
                predicted_label = "Unknown"
            else:
                predicted_label = top_label
                
        # Save to Candidate Graph B if Unknown
        if is_unknown:
            self._save_to_candidate_graph(test_features)
            
        # Format matching/non-matching edges for explanation
        target_label = top_label if sorted_labels else None
        if is_unknown and sorted_labels:
            target_label = top_label
            
        matching_edges_info = []
        features_used = set()
        
        if target_label:
            matched = matching_edges_by_label[target_label]
            for edge in matched:
                u, v = edge
                w = self.graph_a.edges[u, v]['weights'].get(target_label, 0.0)
                matching_edges_info.append((u, v, w))
                features_used.add(u)
                features_used.add(v)
                
        matching_set = set(matching_edges_by_label.get(target_label, []))
        non_matching_edges = [edge for edge in test_edges if edge not in matching_set]
        
        scores_info = {}
        for l in label_scores:
            scores_info[l] = {
                "score": label_scores[l],
                "ideal_score": ideal_scores[l],
                "ratio": label_ratios[l]
            }
            
        return {
            "prediction": predicted_label,
            "is_unknown": is_unknown,
            "reason": reason,
            "scores": scores_info,
            "matching_edges": matching_edges_info,
            "non_matching_edges": non_matching_edges,
            "features_used": list(features_used),
            "total_test_edges": total_test_edges
        }

    def predict(self, X):
        """
        Predict labels for a batch of transactions.
        """
        predictions = []
        for features in X:
            res = self.predict_detailed(features)
            predictions.append(res["prediction"])
        return predictions

    def explain(self, features):
        """
        Explain the decision for a single transaction.
        Prints a detailed decision pathway and returns the structured detailed result.
        """
        res = self.predict_detailed(features)
        
        print("\n" + "="*60)
        print(" WF-EdgeCount Decision Explanation Pathway")
        print("="*60)
        print("Input Features:")
        for k, v in features.items():
            print(f"  - {k:15s} = {v}")
        print("-"*60)
        print(f"Final Prediction     : {res['prediction']}")
        print(f"Is Unknown (Anomaly) : {res['is_unknown']}")
        if res['is_unknown']:
            print(f"Reason               : {res['reason']}")
            
        print("-"*60)
        print("Class Template Matching Scores:")
        for label, info in res["scores"].items():
            print(f"  * {label:15s}: Score = {info['score']:6.2f} / Ideal = {info['ideal_score']:6.2f} (Match Ratio: {info['ratio']*100.0:5.1f}%)")
            
        print("-"*60)
        print("Top Matching Relationship Edges (with TF-IDF Weights):")
        matched = res["matching_edges"]
        if matched:
            matched_sorted = sorted(matched, key=lambda x: x[2], reverse=True)
            for u, v, w in matched_sorted[:5]:
                print(f"  [Match] ({u[0]}:{u[1]}) ↔ ({v[0]}:{v[1]}) (Weight: {w:.3f})")
            if len(matched) > 5:
                print(f"  ... and {len(matched) - 5} more matching edges.")
        else:
            print("  No matching edges found.")
            
        print("-"*60)
        print("Top Missing/Unmatched Expected Edges:")
        unmatched = res["non_matching_edges"]
        if unmatched:
            for u, v in unmatched[:5]:
                print(f"  [Missing] ({u[0]}:{u[1]}) <-x-> ({v[0]}:{v[1]})")
            if len(unmatched) > 5:
                print(f"  ... and {len(unmatched) - 5} more missing edges.")
        else:
            print("  Perfect template match! No expected edges missing.")
        print("="*60 + "\n")
        
        return res

    def _save_to_candidate_graph(self, feature_tuples):
        for ft in feature_tuples:
            if not self.graph_b.has_node(ft):
                self.graph_b.add_node(ft, count=1)
            else:
                self.graph_b.nodes[ft]['count'] = self.graph_b.nodes[ft].get('count', 0) + 1
                
        n = len(feature_tuples)
        for i in range(n):
            for j in range(i + 1, n):
                ft1, ft2 = feature_tuples[i], feature_tuples[j]
                if not self.graph_b.has_edge(ft1, ft2):
                    self.graph_b.add_edge(ft1, ft2, count=1)
                else:
                    self.graph_b.edges[ft1, ft2]['count'] = self.graph_b.edges[ft1, ft2].get('count', 0) + 1
                    
        instance_dict = dict(feature_tuples)
        if instance_dict not in self.candidate_instances:
            self.candidate_instances.append(instance_dict)

    def get_candidate_clusters(self, min_size=2):
        tx_graph = nx.Graph()
        for idx, tx in enumerate(self.candidate_instances):
            tx_graph.add_node(idx)
            
        n = len(self.candidate_instances)
        for i in range(n):
            for j in range(i + 1, n):
                tx1 = self.candidate_instances[i]
                tx2 = self.candidate_instances[j]
                shared = sum(1 for k, v in tx1.items() if tx2.get(k) == v)
                if shared >= 5:
                    tx_graph.add_edge(i, j)
                    
        clusters = []
        for component in nx.connected_components(tx_graph):
            instances = [self.candidate_instances[idx] for idx in component]
            if len(instances) >= min_size or len(component) == 1:
                consensus = {}
                first_tx = instances[0]
                for feat in first_tx:
                    vals = [tx[feat] for tx in instances]
                    if len(set(vals)) == 1:
                        consensus[feat] = vals[0]
                clusters.append({
                    "instances": instances,
                    "consensus": consensus,
                    "size": len(instances)
                })
        return sorted(clusters, key=lambda x: x["size"], reverse=True)

    def approve_candidate_pattern(self, consensus_pattern, label):
        feature_tuples = [(k, v) for k, v in consensus_pattern.items()]
        
        for ft in feature_tuples:
            if not self.graph_a.has_node(ft):
                self.graph_a.add_node(ft, labels=set())
            self.graph_a.nodes[ft]['labels'].add(label)
            
        n = len(feature_tuples)
        num_classes = len(self.labels) + (1 if label not in self.labels else 0)
        self.labels.add(label)
        
        for i in range(n):
            for j in range(i + 1, n):
                ft1, ft2 = feature_tuples[i], feature_tuples[j]
                if not self.graph_a.has_edge(ft1, ft2):
                    self.graph_a.add_edge(ft1, ft2, labels=set(), weights={})
                    
                self.graph_a.edges[ft1, ft2]['labels'].add(label)
                self.graph_a.edges[ft1, ft2]['weights'][label] = 1.0 * math.log((num_classes / 1) + 1.0)
                
        remaining_instances = []
        for tx in self.candidate_instances:
            matches = all(tx.get(k) == v for k, v in consensus_pattern.items())
            if not matches:
                remaining_instances.append(tx)
        self.candidate_instances = remaining_instances
        
        self.graph_b.clear()
        for tx in self.candidate_instances:
            self._save_to_candidate_graph([(k, v) for k, v in tx.items()])
            
        self._precompute_edge_weights()
