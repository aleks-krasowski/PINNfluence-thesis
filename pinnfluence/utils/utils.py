import json
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import scipy.stats as stats
import deepxde as dde
from pinnfluence.problem_factory import construct_problem
from pinnfluence.utils.models import ModelWrapper, PINNLoss

import pandas as pd
import torch


def set_default_device(device: str = "cpu"):
    if device == "cpu":
        torch.set_default_device("cpu")
        print("Using CPU")
    elif device == "cuda":
        if torch.cuda.is_available():
            torch.set_default_device("cuda")
            print("Using CUDA")
        else:
            print("CUDA not available. Using CPU")
            torch.set_default_device("cpu")
    elif device == "mps":
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            torch._dynamo.disable()
            torch.set_default_device("mps")
            torch._dynamo.reset()
            print("Using mps")
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            print("Using MPS")
        else:
            print("MPS not available. Using CPU")
            torch.set_default_device("cpu")
    else:
        print("Invalid device. Using CPU")
        torch.set_default_device("cpu")


def generate_experiment_df(experiment_path: str):
    experiment_path = Path(experiment_path)
    df = pd.DataFrame(
        columns=[
            "problem",
            "model_name",
            "strategy",
            "n_iterations_finetune",
            "n_iterations_lbfgs_finetune",
            "lr",
            "n_candidate_points",
            "n_samples",
            "distribution_k",
            "distribution_c",
            "scoring_method",
            "scoring_sign",
            "pertubation_strategy",
            "epoch",
            "criterion",
            "train_loss",
            "valid_loss",
            "test_loss",
            "l2re",
            "mse",
        ]
    )

    for dir in experiment_path.iterdir():
        config = dir / "config.json"

        if not config.exists():
            continue

        with open(config, "r") as f:
            config = json.load(f)

        model_name = config["model_name"]
        config["seed"] = int(model_name[model_name.rfind("_") + 1 :])

        csvs = list(dir.glob("*.csv"))
        if len(csvs) == 0:
            continue

        csv = csvs[0]
        df_ = pd.read_csv(csv)

        for criterion in ["train", "valid"]:

            best_row = df_.iloc[df_[f"{criterion}_loss"].idxmin()]

            config.update(
                {
                    "epoch": best_row["epoch"],
                    "criterion": criterion,
                    "train_loss": best_row["train_loss"],
                    "valid_loss": best_row["valid_loss"],
                    "test_loss": best_row["test_loss"],
                    "l2re": best_row["l2_relative_error"],
                    "mse": best_row["mse"],
                }
            )

            df = pd.concat([df, pd.DataFrame([config])])

    return df

def plot_prediction_heatmap(
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    residuals: np.ndarray,
    title: str,
    cmap: str = 'jet',
):
    if y_true.shape[1] == 1:
        fig, ax = plt.subplots(figsize=(15, 5), ncols=3)

        sc = ax[0].scatter(X[:, 0], X[:, 1], c=y_pred, cmap=cmap)
        ax[0].set_title('Predicted')
        fig.colorbar(sc, ax=ax[0])
        sc = ax[1].scatter(X[:, 0], X[:, 1], c=y_true, cmap=cmap)
        ax[1].set_title('True')
        fig.colorbar(sc, ax=ax[1])
        sc = ax[2].scatter(X[:, 0], X[:, 1], c=residuals, cmap=cmap)
        ax[2].set_title('Residuals')
        fig.colorbar(sc, ax=ax[2])
    
    else:
        fig, ax = plt.subplots(figsize=(15, 5 * y_true.shape[1]), ncols=3, nrows=y_true.shape[1], sharex=True, sharey=True)

        ax[0, 0].set_title('Predicted')
        ax[0, 1].set_title('True')
        ax[0, 2].set_title('Residuals')

        for i in range(y_true.shape[1]):
            sc = ax[i, 0].scatter(X[:, 0], X[:, 1], c=y_pred[:, i], cmap=cmap)
            fig.colorbar(sc, ax=ax[i, 0])
            sc = ax[i, 1].scatter(X[:, 0], X[:, 1], c=y_true[:, i], cmap=cmap)
            fig.colorbar(sc, ax=ax[i, 1])
            sc = ax[i, 2].scatter(X[:, 0], X[:, 1], c=residuals[i], cmap=cmap)
            fig.colorbar(sc, ax=ax[i, 2])

    fig.suptitle(title)
    
    return fig


def plot_heatmap(
    X: np.ndarray,
    y: np.ndarray,
    title: str = None,
    cmap: str = 'bwr',
    use_norm: bool = False,
    x_label: str = 'x1',
    y_label: str = 'x2',
    figsize: tuple = (10, 10),
):
    if use_norm:
        norm = TwoSlopeNorm(vmin=-np.max(np.abs(y)), vcenter=0, vmax=np.max(np.abs(y)))
    else:
        norm = None

    fig, ax = plt.subplots(figsize=figsize)

    sc = ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, norm=norm)
    fig.colorbar(sc, ax=ax)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title is not None:
        ax.set_title(title)

    return fig, ax 

def get_min_max_from_geom(geom):
    if hasattr(geom, 'timedomain'):
        x1_min, x1_max = geom.geometry.bbox 
        x2_min, x2_max = geom.timedomain.bbox
        x_min = np.concatenate([x1_min, x2_min])
        x_max = np.concatenate([x1_max, x2_max])
    else:
        x_min, x_max = geom.bbox 
    return x_min, x_max

def scale_x(x, x_min=0, x_max=1):
    return (x - x_min) / (x_max - x_min)

def scaled_rbf_kernel(X, Y, sigma=1, scale_fn=scale_x):
    return np.exp(- np.linalg.norm(scale_fn(X) - scale_fn(Y), ord=2, axis=1) / (2 * sigma ** 2))


def load_problem(
    problem_name: str,
    params_dict: dict,
    broken: bool = False,
    soft_constrained: bool = True,
    float64: bool = True,
    seed: int = 0,
    drop_single_point_type: str = "none",
    load_path: str = None,
    force_reinitialize: bool = False,
):
    return construct_problem(
        problem_name=problem_name,
        layers=params_dict['layers'],
        num_domain=params_dict['num_domain'],
        num_boundary=params_dict['num_boundary'],
        num_initial=params_dict['num_initial'],
        n_iterations=params_dict['n_iterations'],
        n_iterations_lbfgs=params_dict['n_iterations_lbfgs'],
        soft_constrained=soft_constrained,
        float64=float64,
        seed=seed,
        drop_single_point_type=drop_single_point_type,
        load_path=load_path,
        broken=broken,
        force_reinit=force_reinitialize,
    )

def get_X_y_true(model, num_points: int = 50_000):
    if model.data.soln is not None: 
        X = model.data.geom.uniform_points(num_points)
        Y = model.data.soln(X)
    else:
        X = model.data.holdout_test_x
        Y = model.data.holdout_test_y
    return X, Y


def get_influence_scores(
        model_name: str, 
        load_path: str
    ):
    return np.load(str(load_path / f"{model_name}_influence_scores.npz"))


def get_leave_one_out_diff(
        problem_name: str,
        params_dict: dict,
        seed: int = 0,
        drop_single_point_type: str = "IC",
        load_path: str = None,
    ):
        model, _, _, _ = load_problem(
            problem_name=problem_name,
            params_dict=params_dict,
            seed=seed,
            load_path=load_path,
        )

        model_loo, _, _, _ = load_problem(
            problem_name=problem_name,
            params_dict=params_dict,
            seed=seed,
            drop_single_point_type=drop_single_point_type,
            load_path=load_path,
        )

        test_x = model.data.holdout_test_x

        y_pred = model.predict(test_x)
        y_pred_loo = model_loo.predict(test_x)

        return y_pred - y_pred_loo

def get_loo_correlation(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    drop_single_point_type: str = "IC",
    load_path: str = None,
):
    _, _, model_name, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
    )

    influences = get_influence_scores(
        model_name=model_name,
        load_path=load_path,
    )

    loo_error = get_leave_one_out_diff(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        drop_single_point_type=drop_single_point_type,
        load_path=load_path,
    )

    removed_point_idx = get_removed_point_idx(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        drop_single_point_type=drop_single_point_type,
        load_path=load_path,
    )

    spearman_corr = []
    pearson_corr = []

    if loo_error.shape[1] > 1:
        for i in range(loo_error.shape[1]):
            spearman_corr.append(stats.spearmanr(influences['infl_scores_outputs'][i][:, removed_point_idx], loo_error[:, i].flatten()))
            pearson_corr.append(stats.pearsonr(influences['infl_scores_outputs'][i][:, removed_point_idx], loo_error[:, i].flatten()))
    else:
        spearman_corr.append(stats.spearmanr(influences['infl_scores_outputs'][0][:, removed_point_idx], loo_error.flatten()))
        pearson_corr.append(stats.pearsonr(influences['infl_scores_outputs'][0][:, removed_point_idx], loo_error.flatten()))

    return spearman_corr, pearson_corr


def get_removed_point_idx(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    drop_single_point_type: str = "IC",
    load_path: str = None,
):
    model_original, _, _, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
    )

    model_loo, _, _, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        drop_single_point_type=drop_single_point_type,
        load_path=load_path,
    )

    return np.where((model_original.data.train_x_all == model_loo.data.point_removed).all(axis=1))[0][0]


def get_loss(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    load_path: str = None,
    target: str = "train",
):
    model, _, _, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
    )

    if target == "train":
        X = model.data.train_x_all
    else:
        X = model.data.holdout_test_x

    X_tensor = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    
    wrapped_model = ModelWrapper(model.net, model.data.pde, model.data.bcs)
    residuals = wrapped_model(X_tensor)
    loss_fn = PINNLoss()
    loss = loss_fn(residuals, torch.zeros(X.shape[0], 1))

    return loss


def get_directionality_indicator(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    load_path: str = None,
    direction_dimension: int = 0,
    broken: bool = False,
    use_radial_distances: bool = False,
    influence_key: str = 'scores',
):
    """
    Calculate directionality indicator scores.
    
    For each test point, compute the ratio of influence scores from training points
    that are "upstream" in the specified direction dimension.
    
    Args:
        problem_name: Name of the problem
        params_dict: Problem parameters
        seed: Random seed
        load_path: Path to load models from
        direction_dimension: Which dimension to use for directionality (0 or 1)
        broken: Whether to use broken equation
        use_radial_distances: Whether to use radial distances instead of linear dimension
        influence_key: Which influence scores to use ('scores', 'infl_scores_pde', 'infl_scores_bc', 'infl_scores_outputs')
        
    Returns:
        dir_indicator_scores: List of directionality indicator scores for each test point
        point_ratios: List of point ratios for each test point
    """
    model, _, model_name, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
        broken=broken,
    )
    influences = get_influence_scores(
        model_name=model_name,
        load_path=load_path,
    )

    train_x = model.data.train_x_all
    test_x = model.data.holdout_test_x

    boundary_mask = model.data.geom.on_boundary(test_x)
    if hasattr(model.data.geom, 'on_initial'):
        boundary_mask = np.logical_or(boundary_mask, model.data.geom.on_initial(test_x))

    # Handle different influence keys
    if influence_key == 'infl_scores_outputs':
        # For outputs, we need to handle multiple dimensions
        influences_cur = influences[influence_key]
        num_outputs = influences_cur.shape[0]
        
        dir_indicator_scores = []
        point_ratios = []
        
        for i, x in enumerate(test_x):
            if boundary_mask[i]:
                dir_indicator_scores.append(np.nan)
                point_ratios.append(np.nan)
                continue
            
            if use_radial_distances:
                center = np.array([0, 0])
                indices = np.where(np.linalg.norm(train_x - center, axis=1) <= np.linalg.norm(x - center))[0]
            else:
                indices = np.where(train_x[:, direction_dimension] <= x[direction_dimension])[0]

            # Calculate for each output dimension
            output_scores = []
            for output_dim in range(num_outputs):
                total_abs_influence = np.abs(influences_cur[output_dim][i, :]).sum()
                if total_abs_influence > 0:
                    upstream_influence = np.abs(influences_cur[output_dim][i, indices]).sum()
                    output_scores.append(upstream_influence / total_abs_influence)
                else:
                    output_scores.append(np.nan)
            
            # Average across output dimensions
            dir_indicator_scores.append(np.mean(output_scores))
            point_ratios.append(len(indices) / len(train_x))
    else:
        # For other keys, handle as single dimension
        influences_cur = influences[influence_key]
        
        dir_indicator_scores = []
        point_ratios = []
        
        for i, x in enumerate(test_x):
            if boundary_mask[i]:
                dir_indicator_scores.append(np.nan)
                point_ratios.append(np.nan)
                continue
            
            if use_radial_distances:
                center = np.array([0, 0])
                indices = np.where(np.linalg.norm(train_x - center, axis=1) <= np.linalg.norm(x - center))[0]
            else:
                indices = np.where(train_x[:, direction_dimension] <= x[direction_dimension])[0]

            total_abs_influence = np.abs(influences_cur[i, :]).sum()
            if total_abs_influence > 0:
                upstream_influence = np.abs(influences_cur[i, indices]).sum()
                dir_indicator_scores.append(upstream_influence / total_abs_influence)
            else:
                dir_indicator_scores.append(np.nan)
            
            point_ratios.append(len(indices) / len(train_x))

    return dir_indicator_scores, point_ratios


def get_correlation(
    x,
    y
):  
    return stats.pearsonr(x, y), stats.spearmanr(x, y)


def get_loss_correlation(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    load_path: str = None,
    broken: bool = False,
):
    model, _, model_name, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,  
        broken=broken,
    )

    train_loss = get_loss(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
        target="train",
    )

    influences = get_influence_scores(
        model_name=model_name,
        load_path=load_path,
    )

    infl_abs_sum = np.abs(influences['scores']).sum(axis=0)
    train_loss_sum = train_loss.detach().numpy().sum(axis=1)
    pearson_corr = stats.pearsonr(infl_abs_sum, train_loss_sum)
    spearman_corr = stats.spearmanr(infl_abs_sum, train_loss_sum)

    print(f"Pearson correlation: {pearson_corr}")
    print(f"Spearman correlation: {spearman_corr}")

    return pearson_corr, spearman_corr


def get_influences_for_closest_point(
    point: np.ndarray,
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    load_path: str = None,
    broken: bool = False,
    target: str = "test",
    target_key: str = "infl_scores_outputs",
    target_dimension: int = 0,
):
    model, _, model_name, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        broken=broken,
        load_path=load_path,
    )

    if target == "train":
        X = model.data.train_x_all
    else:
        X = model.data.holdout_test_x

    influences = get_influence_scores(
        model_name=model_name,
        load_path=load_path,
    )

    target_influences = influences[target_key]
    target_influences *= len(model.data.train_x_all)
    if target_key == "infl_scores_outputs":
        target_influences = target_influences[target_dimension]

    distances = np.linalg.norm(X - point, axis=1)
    closest_point_idx = np.argmin(distances)

    if target == "train":
        return target_influences[:, closest_point_idx], X[closest_point_idx]
    else:
        return target_influences[closest_point_idx], X[closest_point_idx]


def get_proximity_indicator(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    load_path: str = None,
    sigma: float = 1.0,
    broken: bool = False,
    influence_key: str = 'scores',
):
    """
    Calculate proximity indicator scores using scaled RBF kernel.
    
    For each test point, compute the weighted sum of influence scores from training points,
    where weights are given by the scaled RBF kernel based on distance.
    
    Args:
        problem_name: Name of the problem
        params_dict: Problem parameters
        seed: Random seed
        load_path: Path to load models from
        sigma: RBF kernel bandwidth parameter
        broken: Whether to use broken equation
        influence_key: Which influence scores to use ('scores', 'infl_scores_pde', 'infl_scores_bc', 'infl_scores_outputs')
        
    Returns:
        proximity_scores: List of proximity indicator scores for each test point
    """
    from functools import partial
    
    model, _, model_name, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
        broken=broken,
    )
    
    influences = get_influence_scores(
        model_name=model_name,
        load_path=load_path,
    )

    train_x = model.data.train_x_all
    test_x = model.data.holdout_test_x
    
    # Get geometry bounds for scaling
    x_min, x_max = get_min_max_from_geom(model.data.geom)

    boundary_mask_test = model.data.geom.on_boundary(test_x)
    if hasattr(model.data.geom, 'on_initial'):
        boundary_mask_test = np.logical_or(boundary_mask_test, model.data.geom.on_initial(test_x))

    boundary_mask_train = model.data.geom.on_boundary(train_x)
    if hasattr(model.data.geom, 'on_initial'):
        boundary_mask_train = np.logical_or(boundary_mask_train, model.data.geom.on_initial(train_x))
    
    # Create partial function for scaled RBF kernel
    scale_x_partial = partial(scale_x, x_min=x_min, x_max=x_max)
    scaled_rbf_kernel_ = partial(scaled_rbf_kernel, scale_fn=scale_x_partial, sigma=sigma)


    
    proximity_scores = []
    
    # Handle different influence keys
    if influence_key == 'infl_scores_outputs':
        # For outputs, we need to handle multiple dimensions
        influences_ = influences[influence_key]
        num_outputs = influences_.shape[0]
        for output_dim in range(num_outputs):
            # Calculate for each output dimension
            output_scores = []
            influences_cur = influences_[output_dim][:, ~boundary_mask_train]
        
            for i, x in enumerate(test_x):
                if boundary_mask_test[i]:
                    proximity_scores.append(np.nan)
                    continue
                
                proximity_weights = scaled_rbf_kernel_(train_x[~boundary_mask_train], x)
            
                weighted_influence = np.abs(influences_cur[i, :] * proximity_weights).sum()
                total_abs_influence = np.abs(influences_cur[i, :]).sum()
                
                if total_abs_influence > 0:
                    output_scores.append(weighted_influence / total_abs_influence)
                else:
                    output_scores.append(np.nan)
            
            # Average across output dimensions
            proximity_scores.append(np.mean(output_scores))
    else:
        # For other keys, handle as single dimension
        influences_cur = influences[influence_key]

        influences_cur = influences_cur[:, ~boundary_mask_train]
        
        for i, x in enumerate(test_x):
            if boundary_mask_test[i]:
                proximity_scores.append(np.nan)
                continue
            
            proximity_weights = scaled_rbf_kernel_(train_x[~boundary_mask_train], x)
            weighted_influence = np.abs(influences_cur[i, :] * proximity_weights).sum()
            total_abs_influence = np.abs(influences_cur[i, :]).sum()
            
            if total_abs_influence > 0:
                proximity_scores.append(weighted_influence / total_abs_influence)
            else:
                proximity_scores.append(np.nan)

    return proximity_scores


def region_fraction(cur_infl, test_mask, train_mask, eps=1e-12):
    """
    Calculate the fraction of influence from train_mask region to test_mask region.
    
    Args:
        cur_infl: Influence matrix (test_points x train_points)
        test_mask: Boolean mask for test points
        train_mask: Boolean mask for train points
        eps: Small epsilon to avoid division by zero
        
    Returns:
        float: Fraction of influence from train region to test region
    """
    # num = np.abs(cur_infl[test_mask][:, train_mask]).sum()
    # den = np.abs(cur_infl[test_mask]).sum() + eps
    # return float(num/den)
    # macro average
    rows = cur_infl[np.asarray(test_mask)]                     # select B
    if rows.shape[0] == 0:
        return 0.0  # or float('nan') if you prefer signaling "no test points"

    num = np.abs(rows[:, np.asarray(train_mask)]).sum(axis=1)  # per-row numerator
    den = np.abs(rows).sum(axis=1) + eps                       # per-row denominator
    return float(np.mean(num / den))
    


def get_top_k_distance_indicator(
    problem_name: str,
    params_dict: dict,
    seed: int = 0,
    load_path: Path = None,
    broken: bool = False,
    influence_key: str = 'scores',
    k: int = 25,
):
    """
    Calculate the mean Euclidean distance to the top-k most influential training samples.
    
    Args:
        problem_name: Name of the problem
        params_dict: Problem parameters
        seed: Random seed
        load_path: Path to load models from
        broken: Whether to use broken equation
        influence_key: Which influence scores to use ('scores', 'infl_scores_pde', 'infl_scores_bc', 'infl_scores_outputs')
        k: Number of top influential training samples to consider
        
    Returns:
        distance_scores: List of mean distance scores for each test point
    """
    
    model, _, model_name, _ = load_problem(
        problem_name=problem_name,
        params_dict=params_dict,
        seed=seed,
        load_path=load_path,
        broken=broken,
    )
    
    influences = get_influence_scores(
        model_name=model_name,
        load_path=load_path,
    )

    train_x = model.data.train_x_all
    test_x = model.data.holdout_test_x
    
    boundary_mask_test = model.data.geom.on_boundary(test_x)
    if hasattr(model.data.geom, 'on_initial'):
        boundary_mask_test = np.logical_or(boundary_mask_test, model.data.geom.on_initial(test_x))
    
    distance_scores = []
    
    # Handle different influence keys
    if influence_key == 'infl_scores_outputs':
        # For outputs, we need to handle multiple dimensions
        influences_ = influences[influence_key]
        num_outputs = influences_.shape[0]
        for output_dim in range(num_outputs):
            # Calculate for each output dimension
            output_scores = []
            influences_cur = influences_[output_dim]
        
            for i, x in enumerate(test_x):
                if boundary_mask_test[i]:
                    distance_scores.append(np.nan)
                    continue
                
                # Get absolute influence scores for this test point
                abs_influences = np.abs(influences_cur[i, :])
                
                # Find top-k most influential training points
                if len(abs_influences) >= k:
                    top_k_indices = np.argsort(abs_influences)[-k:]
                else:
                    top_k_indices = np.arange(len(abs_influences))
                
                # Calculate Euclidean distances to top-k points
                distances = np.linalg.norm(x - train_x[top_k_indices], axis=1)
                
                # Return mean distance
                output_scores.append(np.mean(distances))
            
            # Average across output dimensions
            distance_scores.append(np.mean(output_scores))
    else:
        # For other keys, handle as single dimension
        influences_cur = influences[influence_key]
        
        for i, x in enumerate(test_x):
            if boundary_mask_test[i]:
                distance_scores.append(np.nan)
                continue
            
            # Get absolute influence scores for this test point
            abs_influences = np.abs(influences_cur[i, :])
            
            # Find top-k most influential training points
            if len(abs_influences) >= k:
                top_k_indices = np.argsort(abs_influences)[-k:]
            else:
                top_k_indices = np.arange(len(abs_influences))
            
            # Calculate Euclidean distances to top-k points
            distances = np.linalg.norm(x - train_x[top_k_indices], axis=1)
            
            # Return mean distance
            distance_scores.append(np.mean(distances))

    return distance_scores


