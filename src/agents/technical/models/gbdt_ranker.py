"""
Gradient Boosted Decision Tree (LightGBM) Cross-Sectional Ranker with LambdaRankIC.

Optimizes Spearman Rank Correlation (Rank IC) directly across cross-sectional asset
groups using pairwise LambdaRank surrogates.

Key mathematical formulation:
- Swapping ranks of pair (i, j) on date t changes Spearman Rank Correlation by:
    |Delta RankIC_{ij}| = 12 * |r_i(s) - r_j(s)| * |r_i(y) - r_j(y)| / (N_t * (N_t^2 - 1))
- Surrogate cross-entropy pairwise loss:
    C_{ij} = log(1 + exp(-sigma * (s_i - s_j))) for y_i > y_j
- Analytical gradient:
    g_i = sum_{j: y_i > y_j} (-sigma / (1 + exp(sigma * (s_i - s_j)))) * |Delta RankIC_{ij}|
        + sum_{k: y_k > y_i} (+sigma / (1 + exp(sigma * (s_k - s_i)))) * |Delta RankIC_{ki}|
- Analytical Hessian:
    h_i = sum_{j != i} sigma^2 * P_{ij} * (1 - P_{ij}) * |Delta RankIC_{ij}| + h_min
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import lightgbm as lgb
except ImportError:
    lgb = None
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


def compute_group_grad_hess(
    s: np.ndarray,
    y: np.ndarray,
    sigma: float = 1.0,
    h_min: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized pairwise LambdaRankIC gradient and Hessian computation for a single cross-section.
    
    Args:
        s: 1D array of predicted scores for assets in group.
        y: 1D array of ground truth target values (e.g. sector-demeaned forward returns).
        sigma: Sigmoid temperature parameter (default 1.0).
        h_min: Floor on Hessian to guarantee positive definiteness for Newton-Raphson tree splits.
        
    Returns:
        (grad, hess) 1D numpy arrays matching input length.
    """
    N = len(s)
    if N <= 1:
        return np.zeros(N, dtype=float), np.ones(N, dtype=float) * h_min

    # Rank 1 to N
    r_s = np.argsort(np.argsort(s)).astype(float) + 1.0
    r_y = np.argsort(np.argsort(y)).astype(float) + 1.0
    norm_factor = 12.0 / (N * (N**2 - 1.0))

    # Pairwise differences (N, N)
    diff_s = s[:, None] - s[None, :]
    mask = (y[:, None] > y[None, :])

    diff_r_s = np.abs(r_s[:, None] - r_s[None, :])
    diff_r_y = np.abs(r_y[:, None] - r_y[None, :])
    w = norm_factor * diff_r_s * diff_r_y * mask

    # Probabilities: p_ji = 1 / (1 + exp(sigma * (s_i - s_j)))
    p_ji = 1.0 / (1.0 + np.exp(np.clip(sigma * diff_s, -30.0, 30.0)))
    lambda_mat = sigma * p_ji * w

    # Net gradient for asset i:
    # Asset i loses loss (moves up) when i > j (outgoing), gains loss when k > i (incoming)
    grad = -np.sum(lambda_mat, axis=1) + np.sum(lambda_mat, axis=0)

    # Net Hessian for asset i
    p_ij = 1.0 - p_ji
    h_mat = (sigma**2) * p_ij * p_ji * w
    hess = np.sum(h_mat, axis=1) + np.sum(h_mat, axis=0)
    hess = np.maximum(hess, h_min)

    return grad, hess


def lambdarank_ic_objective(
    preds: np.ndarray,
    dataset: lgb.Dataset,
    sigma: float = 1.0,
    h_min: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Custom LightGBM objective function for LambdaRankIC.
    Calculates pairwise gradients across discrete query groups (dates).
    """
    labels = dataset.get_label()
    groups = dataset.get_group()

    grad = np.zeros_like(preds, dtype=float)
    hess = np.zeros_like(preds, dtype=float)

    if groups is None or len(groups) == 0:
        groups = [len(preds)]

    offset = 0
    for sz in groups:
        if sz > 0:
            s_grp = preds[offset : offset + sz]
            y_grp = labels[offset : offset + sz]
            g_grp, h_grp = compute_group_grad_hess(s_grp, y_grp, sigma=sigma, h_min=h_min)
            grad[offset : offset + sz] = g_grp
            hess[offset : offset + sz] = h_grp
            offset += sz

    return grad, hess


def lambdarank_ic_eval(
    preds: np.ndarray,
    dataset: lgb.Dataset,
) -> Tuple[str, float, bool]:
    """
    Custom evaluation metric: Average Spearman Rank IC across all groups in dataset.
    Returns: ('rank_ic', mean_ic, True [higher is better])
    """
    labels = dataset.get_label()
    groups = dataset.get_group()

    if groups is None or len(groups) == 0:
        groups = [len(preds)]

    ics = []
    offset = 0
    for sz in groups:
        if sz >= 3:
            s_grp = preds[offset : offset + sz]
            y_grp = labels[offset : offset + sz]
            # If all targets or preds are identical, skip
            if np.std(s_grp) > 1e-8 and np.std(y_grp) > 1e-8:
                ic, _ = spearmanr(s_grp, y_grp)
                if not np.isnan(ic):
                    ics.append(ic)
        offset += sz

    mean_ic = float(np.mean(ics)) if ics else 0.0
    return "rank_ic", mean_ic, True


def check_numerical_gradients(
    N: int = 15,
    sigma: float = 1.0,
    eps: float = 1e-6,
    seed: int = 42,
) -> Dict[str, Union[float, bool]]:
    """
    Sanity check verifying the analytical gradient matches a brute-force finite-difference
    numerical gradient on synthetic cross-sectional data.
    """
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(N)
    y = rng.standard_normal(N)

    # Compute analytical gradient
    grad_analytical, hess_analytical = compute_group_grad_hess(s, y, sigma=sigma)

    # Numerical gradient holding surrogate rank weights fixed
    r_s = np.argsort(np.argsort(s)).astype(float) + 1.0
    r_y = np.argsort(np.argsort(y)).astype(float) + 1.0
    norm_factor = 12.0 / (N * (N**2 - 1.0))

    def surrogate_loss(s_vec: np.ndarray) -> float:
        total = 0.0
        for i in range(N):
            for j in range(N):
                if y[i] > y[j]:
                    w_ij = norm_factor * abs(r_s[i] - r_s[j]) * abs(r_y[i] - r_y[j])
                    total += w_ij * np.log1p(np.exp(-sigma * (s_vec[i] - s_vec[j])))
        return total

    grad_numerical = np.zeros(N, dtype=float)
    for k in range(N):
        s_plus = s.copy()
        s_plus[k] += eps
        s_minus = s.copy()
        s_minus[k] -= eps
        l_plus = surrogate_loss(s_plus)
        l_minus = surrogate_loss(s_minus)
        grad_numerical[k] = (l_plus - l_minus) / (2.0 * eps)

    norm_num = float(np.linalg.norm(grad_numerical))
    norm_ana = float(np.linalg.norm(grad_analytical))
    rel_error = float(np.linalg.norm(grad_analytical - grad_numerical) / (norm_num + norm_ana + 1e-12))
    passed = rel_error < 1e-5

    return {
        "passed": passed,
        "relative_error": rel_error,
        "norm_analytical": norm_ana,
        "norm_numerical": norm_num,
    }


class LightGBMLambdaRankIC:
    """
    LightGBM Cross-Sectional Ranker optimized with LambdaRankIC.
    Designed specifically for noisy, heavy-tailed financial return distributions.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.03,
        num_leaves: int = 8,
        max_depth: int = 3,
        min_child_samples: int = 50,
        feature_fraction: float = 0.7,
        sigma: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.feature_fraction = feature_fraction
        self.sigma = sigma
        self.random_state = random_state

        if lgb is None:
            raise ImportError(
                "LightGBM is required to instantiate LightGBMLambdaRankIC. "
                "Install it via `pip install lightgbm`."
            )

        self.booster_: Optional[Any] = None
        self.feature_names_: List[str] = []

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        groups: List[int],
        eval_X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        eval_y: Optional[Union[pd.Series, np.ndarray]] = None,
        eval_groups: Optional[List[int]] = None,
        early_stopping_rounds: Optional[int] = 15,
    ) -> "LightGBMLambdaRankIC":
        """
        Trains LightGBM model using the custom LambdaRankIC objective.
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            self.feature_names_ = [f"feat_{i}" for i in range(X_arr.shape[1])]

        y_arr = np.asarray(y, dtype=float)

        obj_wrapper = lambda p, d: lambdarank_ic_objective(p, d, sigma=self.sigma)

        params = {
            "objective": obj_wrapper,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "feature_fraction": self.feature_fraction,
            "feature_pre_filter": False,
            "seed": self.random_state,
            "verbose": -1,
        }

        train_data = lgb.Dataset(
            X_arr,
            label=y_arr,
            group=groups,
            feature_name=self.feature_names_,
            params=params,
            free_raw_data=False,
        )

        valid_sets = [train_data]
        valid_names = ["train"]

        if eval_X is not None and eval_y is not None and eval_groups is not None:
            if isinstance(eval_X, pd.DataFrame):
                eval_X_arr = eval_X.to_numpy(dtype=float)
            else:
                eval_X_arr = np.asarray(eval_X, dtype=float)
            eval_y_arr = np.asarray(eval_y, dtype=float)

            val_data = lgb.Dataset(
                eval_X_arr,
                label=eval_y_arr,
                group=eval_groups,
                reference=train_data,
                params=params,
                free_raw_data=False,
            )
            valid_sets.append(val_data)
            valid_names.append("valid")

        callbacks = []
        if early_stopping_rounds and len(valid_sets) > 1:
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))

        self.booster_ = lgb.train(
            params=params,
            train_set=train_data,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            feval=lambdarank_ic_eval,
            callbacks=callbacks,
        )

        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Outputs continuous relative ranking scores for input features.
        Higher score implies higher expected forward relative rank.
        """
        if self.booster_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if isinstance(X, pd.DataFrame):
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        return self.booster_.predict(X_arr)

    def predict_with_uncertainty(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        n_slices: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimates point score and tree prediction variance across boosting iterations.
        
        Args:
            X: Input feature matrix.
            n_slices: Number of tree slices across boosting history.
            
        Returns:
            (mean_prediction, variance_across_slices)
        """
        if self.booster_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if isinstance(X, pd.DataFrame):
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        total_trees = self.booster_.num_trees()
        if total_trees < n_slices:
            preds = self.booster_.predict(X_arr)
            return preds, np.zeros_like(preds)

        # Predict across cumulative slices
        slice_preds = []
        step = max(1, total_trees // n_slices)
        for end_tree in range(step, total_trees + 1, step):
            p = self.booster_.predict(X_arr, num_iteration=end_tree)
            slice_preds.append(p)

        arr = np.array(slice_preds)
        mean_pred = np.mean(arr, axis=0)
        var_pred = np.var(arr, axis=0)
        return mean_pred, var_pred

    @property
    def feature_importances_(self) -> Dict[str, float]:
        if self.booster_ is None:
            return {}
        gains = self.booster_.feature_importance(importance_type="gain")
        total = np.sum(gains) if np.sum(gains) > 0 else 1.0
        return {name: float(gain / total) for name, gain in zip(self.feature_names_, gains)}
