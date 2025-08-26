"""
This script precalculates the influence scores for a given model and saves them to a .npz file.

This is useful for evaluation of scoring and sampling strategies without the need to recalculate the influence scores
for each experiment.

Usage:
    python -m pinnfluence_resampling.precalculate_influences [options]

    Use --help to see all available options.
"""

import deepxde as dde
import numpy as np
import os

from . import problem_factory
from .utils.parse_args import parse_precalculate_args as parse_args
from .utils.sampling import (
    calculate_influence_scores,
    instantiate_grad_dot,
    instantiate_IF,
    sample_random_points,
)
from .utils.utils import set_default_device
from .utils.models import NetPredWrapper, PINNLoss


def main(
    n_candidate_points: int = 10_000,
    seed: int = 42,
    lr: float = 0.001,
    layers: list = [2] + [32] * 3 + [1],
    n_iterations: int = 10_000,
    n_iterations_lbfgs: int = 0,
    num_domain: int = 1_000,
    num_boundary: int = 0,
    num_initial: int = 0,
    save_path: str = "./model_zoo",
    problem_name: str = "burgers",
    optimizer: str = "adam",
    use_float64: bool = False,
    scoring_method: str = "PINNfluence",
    use_holdout_test: bool = False,
    precalc_infl_sample_uniformly: bool = False,
    device: str = "cpu",
    soft_constrained: bool = False,
    use_train_set: bool = False,
    load_path: str = None,
    broken: bool = False,
):
    assert scoring_method in [
        "PINNfluence",
        "grad_dot",
    ], "Can only precompute PINNfluence or grad_dot"
    if use_float64:
        dde.config.set_default_float("float64")
    dde.config.set_random_seed(seed)

    set_default_device(device)

    # Construct the problem and load the pretrained checkpoint
    model, data, model_name, chkpt_path = problem_factory.construct_problem(
        problem_name=problem_name,
        lr=lr,
        layers=layers,
        n_iterations=n_iterations,
        n_iterations_lbfgs=n_iterations_lbfgs,
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
        optimizer=optimizer,
        seed=seed,
        float64=use_float64,
        soft_constrained=soft_constrained,
        load_path=load_path,
        broken=broken,
    )

    assert (
        chkpt_path is not None
    ), "Could not load checkpoint. Influences shall be only calculated for already trained models"

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # reproduce sampling of Scorer class
    dde.config.set_random_seed(42)

    if not use_holdout_test:
        if precalc_infl_sample_uniformly:
            candidate_points = data.geom.uniform_points(n_candidate_points)
        else:
            candidate_points = sample_random_points(
                geometry=model.data.geom, num_points=n_candidate_points
            )
    else:
        # Use the holdout test set for candidate points
        # This is useful for evaluating the scoring strategy on the test set
        # without the need to recalculate the influence scores
        candidate_points = model.data.holdout_test_x

    batch_size = 1024
    
    if scoring_method == "grad_dot":
        graddot = instantiate_grad_dot(model)

        infl_scores = calculate_influence_scores(
            tda_instance=graddot, candidate_points=candidate_points, batch_size=batch_size
        )
        infl_scores_abs = np.abs(infl_scores).sum(axis=0)
        infl_scores_pos = infl_scores.sum(axis=0)
        infl_scores_neg = -infl_scores.sum(axis=0)

        np.savez_compressed(
            f"{save_path}/{model_name}_graddot_scores.npz",
            candidate_points=candidate_points,
            scores_abs=infl_scores_abs,
            scores_pos=infl_scores_pos,
            scores_neg=infl_scores_neg,
            scores=infl_scores,
        )

    else:
        IF_instance = instantiate_IF(model, use_train_set=use_train_set, show_progress=False)

        # influence w.r.t. output
        n_outputs = model.net.linears[-1].out_features
        if n_outputs > 1:
            infl_scores_outputs = []
            for i in range(n_outputs):
                IF_instance.model_test = NetPredWrapper(model.net, pred_idx=i)
                IF_instance.test_loss_fn = None 

                print(f"Calculating influence scores w.r.t. output {i}")
                infl_scores_i = calculate_influence_scores(
                    tda_instance=IF_instance, candidate_points=candidate_points, batch_size=batch_size
                ).astype(np.float32)
                infl_scores_outputs.append(infl_scores_i)
        else:
            IF_instance.model_test = NetPredWrapper(model.net)
            IF_instance.test_loss_fn = None 

            print("Calculating influence scores w.r.t. output")
            infl_scores_i = calculate_influence_scores(
                tda_instance=IF_instance, candidate_points=candidate_points, batch_size=batch_size
            ).astype(np.float32)
            infl_scores_outputs = [infl_scores_i]

        # influence w.r.t. all loss terms
        print("Calculating influence scores w.r.t. all loss terms")
        IF_instance.test_loss_fn = IF_instance.loss_fn
        IF_instance.model_test = IF_instance.model 

        infl_scores = calculate_influence_scores(
            tda_instance=IF_instance, candidate_points=candidate_points, batch_size=batch_size, show_progress=True
        ).astype(np.float32)    


        # in all our experiments we have equal PDEs and n_outputs 
        # thus we simplify it here 
        # you may need to change this if you have different number of PDEs and outputs
        num_pdes = n_outputs
        num_bcs = len(model.data.bcs)

        # PDE loss 
        pde_loss_fn = PINNLoss(include_all_losses=False, include_specific_ids=list(range(num_pdes)))
        IF_instance.test_loss_fn = pde_loss_fn
        IF_instance.test_reduction_type = 'none'

        print("Calculating influence scores w.r.t. PDE loss")
        infl_scores_pde = calculate_influence_scores(
            tda_instance=IF_instance, candidate_points=candidate_points, batch_size=batch_size
        ).astype(np.float32)

        # BC loss 
        bc_loss_fn = PINNLoss(include_all_losses=False, include_specific_ids=list(range(num_pdes, num_pdes + num_bcs)))
        IF_instance.test_loss_fn = bc_loss_fn
        IF_instance.test_reduction_type = 'none'

        print("Calculating influence scores w.r.t. BC loss")
        infl_scores_bc = calculate_influence_scores(
            tda_instance=IF_instance, candidate_points=candidate_points, batch_size=batch_size
        ).astype(np.float32)



        infl_scores_abs = np.abs(infl_scores).sum(axis=0)
        infl_scores_pos = infl_scores.sum(axis=0)
        infl_scores_neg = -infl_scores.sum(axis=0)

        np.savez_compressed(
            f"{save_path}/{model_name}_influence_scores.npz",
            candidate_points=candidate_points,
            scores_abs=infl_scores_abs,
            scores_pos=infl_scores_pos,
            scores_neg=infl_scores_neg,
            scores=infl_scores,
            infl_scores_pde=infl_scores_pde,
            infl_scores_bc=infl_scores_bc,
            infl_scores_outputs=infl_scores_outputs,
            train_x=model.data.train_x_all,
            holdout_test_x=model.data.holdout_test_x,
        )


if __name__ == "__main__":
    args = parse_args()
    main(
        n_candidate_points=args.n_candidate_points,
        seed=args.seed,
        lr=args.lr,
        layers=args.layers,
        n_iterations=args.n_iterations,
        n_iterations_lbfgs=args.n_iterations_lbfgs,
        num_domain=args.num_domain,
        num_boundary=args.num_boundary,
        num_initial=args.num_initial,
        save_path=args.save_path,
        problem_name=args.problem,
        optimizer=args.optimizer,
        use_float64=args.float64,
        scoring_method=args.scoring_method,
        use_holdout_test=args.precalc_infl_use_holdout_test,
        precalc_infl_sample_uniformly=args.precalc_infl_sample_uniformly,
        device=args.device,
        soft_constrained=args.soft_constrained,
        use_train_set=args.use_train_set,
        load_path=args.load_path,
        broken=args.broken,
    )
