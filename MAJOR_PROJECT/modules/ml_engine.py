import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score, mean_absolute_error, calinski_harabasz_score, davies_bouldin_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor, AdaBoostClassifier, ExtraTreesClassifier, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Tuple, List
from imblearn.over_sampling import SMOTE

def run_ml_pipeline(df: pd.DataFrame, target_col: str = None) -> Dict[str, Any]:
    """
    Orchestrates the AutoML pipeline.
    Determines task (Classification, Regression, Clustering), trains multiple models,
    and returns the best one.
    """
    if target_col and target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Scale Data
    scaler = StandardScaler()
    
    is_large = df.shape[0] > 5000

    if not target_col:
        # Unsupervised: Clustering
        from sklearn.metrics import silhouette_score
        from sklearn.decomposition import PCA
        from sklearn.cluster import MiniBatchKMeans
        
        X = df.select_dtypes(include=[np.number])
        if X.empty:
            return {"error": "No numerical features available for clustering."}
            
        X_scaled = scaler.fit_transform(X)
        
        # 1. Dimensionality Reduction (PCA to 95% variance)
        if X_scaled.shape[1] > 3:
            pca = PCA(n_components=0.95, random_state=42)
            X_pca = pca.fit_transform(X_scaled)
        else:
            X_pca = X_scaled

        best_score = -float('inf')
        best_model_name = ""
        best_labels = None
        
        # 2. Dynamic K Selection (k=2 to min(10, N/2))
        max_k = min(10, max(2, X_pca.shape[0] // 2))
        k_range = range(2, max_k + 1)
        
        for k in k_range:
            if is_large:
                # Fast scalable clustering for large datasets
                candidates = [
                    (f"MiniBatch K-Means (k={k})", MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=1024))
                ]
            else:
                candidates = [
                    (f"K-Means (k={k})", KMeans(n_clusters=k, random_state=42, n_init=10)),
                    (f"Agglomerative Clustering (k={k})", AgglomerativeClustering(n_clusters=k)),
                    (f"Gaussian Mixture (k={k})", GaussianMixture(n_components=k, random_state=42))
                ]
                
            for name, model in candidates:
                try:
                    labels = model.fit_predict(X_pca)
                    if len(np.unique(labels)) > 1:
                        # Use Calinski-Harabasz as the optimization metric (very fast and robust)
                        score = calinski_harabasz_score(X_pca, labels)
                        if score > best_score:
                            best_score = score
                            best_model_name = name
                            best_labels = labels
                except Exception:
                    continue

        if best_labels is None:
             return {"error": "Failed to cluster dataset."}

        # Compute full clustering metrics
        n_clusters = len(np.unique(best_labels))
        cluster_metrics = {"Cluster Count": n_clusters}
        
        if n_clusters > 1:
            if not is_large:
                cluster_metrics["Silhouette Score"] = silhouette_score(X_pca, best_labels)
            cluster_metrics["Calinski-Harabasz Index"] = calinski_harabasz_score(X_pca, best_labels)
            cluster_metrics["Davies-Bouldin Index"] = davies_bouldin_score(X_pca, best_labels)

        return {
            "task_type": "Clustering",
            "best_model_name": best_model_name,
            "metrics": cluster_metrics,
            "clusters_assigned": np.unique(best_labels).tolist()
        }

    # Supervised Learning
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Determine task type
    task_type = "Classification" if y.nunique() < 20 or y.dtype == 'object' else "Regression"
    
    # Label encoding for classification targets if needed
    if task_type == "Classification" and y.dtype == 'object':
        y = y.astype('category').cat.codes
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Apply SMOTE for Classification if imbalanced
    if task_type == "Classification":
        class_counts = y_train.value_counts()
        if len(class_counts) > 1:
            min_class_count = class_counts.min()
            max_class_count = class_counts.max()
            if max_class_count > 1.5 * min_class_count and min_class_count >= 6:
                try:
                    smote = SMOTE(random_state=42)
                    X_train, y_train = smote.fit_resample(X_train, y_train)
                except Exception:
                    pass

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    is_large = df.shape[0] > 5000
    model_results = []

    if task_type == "Classification":
        candidates = [
            ("Random Forest", RandomForestClassifier(random_state=42)),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
            ("Logistic Regression", LogisticRegression(max_iter=1000)),
            ("Decision Tree", DecisionTreeClassifier(random_state=42)),
            ("K-Nearest Neighbors", KNeighborsClassifier()),
            ("Naive Bayes", GaussianNB()),
            ("AdaBoost", AdaBoostClassifier(random_state=42)),
            ("Extra Trees", ExtraTreesClassifier(random_state=42)),
            ("Neural Network", MLPClassifier(max_iter=500, random_state=42))
        ]
        
        if not is_large:
            candidates.extend([
                ("Support Vector Classifier", SVC(random_state=42))
            ])
        
        for name, model in candidates:
            try:
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
                acc = accuracy_score(y_test, preds)
                model_results.append((name, model, acc, preds))
            except Exception:
                continue
                
        # Sort by accuracy descending
        model_results.sort(key=lambda x: x[2], reverse=True)

    else:
        # Regression
        candidates = [
            ("Random Forest Regressor", RandomForestRegressor(random_state=42)),
            ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=42)),
            ("Linear Regression", LinearRegression()),
            ("Decision Tree Regressor", DecisionTreeRegressor(random_state=42)),
            ("K-Nearest Neighbors Regressor", KNeighborsRegressor()),
            ("Ridge Regression", Ridge()),
            ("Lasso Regression", Lasso()),
            ("ElasticNet", ElasticNet()),
            ("AdaBoost Regressor", AdaBoostRegressor(random_state=42)),
            ("Extra Trees Regressor", ExtraTreesRegressor(random_state=42)),
            ("Neural Network Regressor", MLPRegressor(max_iter=500, random_state=42))
        ]
        
        if not is_large:
            candidates.extend([
                ("Support Vector Regressor", SVR())
            ])
        
        for name, model in candidates:
            try:
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
                mse = mean_squared_error(y_test, preds)
                model_results.append((name, model, mse, preds))
            except Exception:
                continue
                
        # Sort by MSE ascending
        model_results.sort(key=lambda x: x[2], reverse=False)

    if not model_results:
        return {"error": "All models failed to train."}

    # --- Phase 2: Deep Optimization on Top 2 Models ---
    top_2 = model_results[:2]
    best_tuned_model_name = ""
    best_tuned_model = None
    best_tuned_preds = None
    best_tuned_score = -float('inf') if task_type == "Classification" else float('inf')

    for name, base_model, base_score, base_preds in top_2:
        param_grid = _get_hyperparameter_grid(name)
        if param_grid:
            try:
                search = RandomizedSearchCV(
                    estimator=base_model,
                    param_distributions=param_grid,
                    n_iter=10, # Cap at 10 iterations to keep it fast
                    cv=3,
                    random_state=42,
                    n_jobs=-1
                )
                search.fit(X_train_scaled, y_train)
                tuned_model = search.best_estimator_
                tuned_preds = tuned_model.predict(X_test_scaled)
                
                if task_type == "Classification":
                    score = accuracy_score(y_test, tuned_preds)
                    if score > best_tuned_score:
                        best_tuned_score = score
                        best_tuned_model_name = f"{name} (Tuned)"
                        best_tuned_model = tuned_model
                        best_tuned_preds = tuned_preds
                else:
                    score = mean_squared_error(y_test, tuned_preds)
                    if score < best_tuned_score:
                        best_tuned_score = score
                        best_tuned_model_name = f"{name} (Tuned)"
                        best_tuned_model = tuned_model
                        best_tuned_preds = tuned_preds
            except Exception:
                pass

    # Compare best tuned with absolute best base model
    absolute_best_base_name, absolute_best_base_model, absolute_best_base_score, absolute_best_base_preds = top_2[0]
    
    if task_type == "Classification":
        if best_tuned_model is None or best_tuned_score <= absolute_best_base_score:
            final_model = absolute_best_base_model
            final_name = absolute_best_base_name
            final_preds = absolute_best_base_preds
            final_score = absolute_best_base_score
        else:
            final_model = best_tuned_model
            final_name = best_tuned_model_name
            final_preds = best_tuned_preds
            final_score = best_tuned_score
            
        best_metrics = {
            "Accuracy": final_score,
            "Precision (Weighted)": precision_score(y_test, final_preds, average='weighted', zero_division=0),
            "Recall (Weighted)": recall_score(y_test, final_preds, average='weighted', zero_division=0),
            "F1-Score (Weighted)": f1_score(y_test, final_preds, average='weighted', zero_division=0)
        }
    else:
        if best_tuned_model is None or best_tuned_score >= absolute_best_base_score:
            final_model = absolute_best_base_model
            final_name = absolute_best_base_name
            final_preds = absolute_best_base_preds
            final_score = absolute_best_base_score
        else:
            final_model = best_tuned_model
            final_name = best_tuned_model_name
            final_preds = best_tuned_preds
            final_score = best_tuned_score
            
        best_metrics = {
            "MSE": final_score, 
            "RMSE": np.sqrt(final_score),
            "MAE": mean_absolute_error(y_test, final_preds),
            "R2_Score": r2_score(y_test, final_preds)
        }

    return {
        "task_type": task_type,
        "best_model_name": final_name,
        "metrics": best_metrics,
        "feature_importances": _get_feature_importances(final_model, X.columns)
    }

def _get_hyperparameter_grid(model_name: str) -> dict:
    if "Random Forest" in model_name:
        return {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5]}
    elif "Gradient Boosting" in model_name:
        return {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 7]}
    elif "Logistic Regression" in model_name:
        return {'C': [0.1, 1.0, 10.0], 'penalty': ['l2']}
    elif "Support Vector" in model_name:
        return {'C': [0.1, 1.0, 10.0], 'kernel': ['linear', 'rbf']}
    elif "Decision Tree" in model_name:
        return {'max_depth': [None, 10, 20, 30], 'min_samples_split': [2, 5, 10]}
    elif "K-Nearest" in model_name:
        return {'n_neighbors': [3, 5, 7, 10], 'weights': ['uniform', 'distance']}
    elif "AdaBoost" in model_name:
        return {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 1.0]}
    elif "Extra Trees" in model_name:
        return {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
    elif "Neural Network" in model_name:
        return {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001, 0.01]}
    elif "Ridge" in model_name or "Lasso" in model_name:
        return {'alpha': [0.1, 1.0, 10.0]}
    elif "ElasticNet" in model_name:
        return {'alpha': [0.1, 1.0, 10.0], 'l1_ratio': [0.2, 0.5, 0.8]}
    return {}

def _get_feature_importances(model, feature_names: List[str]) -> Dict[str, float]:
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        return dict(sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10])
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
        return dict(sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10])
    return {}
