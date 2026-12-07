"""Search of the hyperparameters with Optuna, tracked with MLflow"""

import mlflow
import optuna

from training.train import EXPERIMENT_NAME, SEED, train_model

MODEL_NAME = "mobilenet_v3_small"
N_TRIALS = 4
SEARCH_EPOCHS = 2
FINAL_EPOCHS = 3

SEARCH_SPACE = {
    "batch_size": [32, 64],
    "learning_rate": "log-uniform between 0.0001 and 0.01",
}


def objective(trial):
    """Train a model with the hyperparameters chosen by Optuna and return its validation accuracy"""
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    learning_rate = trial.suggest_float("learning_rate", 0.0001, 0.01, log=True)
    return train_model(
        MODEL_NAME, batch_size, learning_rate, SEARCH_EPOCHS, nested=True, trial=trial
    )


def main():
    """Run the search, log it in MLflow and register the best configuration"""
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="optuna_search"):
        sampler = optuna.samplers.TPESampler(seed=SEED)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=0)
        study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner
        )
        study.optimize(objective, n_trials=N_TRIALS)

        pruned_trials = study.get_trials(states=[optuna.trial.TrialState.PRUNED])
        mlflow.log_params(
            {
                "model_name": MODEL_NAME,
                "n_trials": N_TRIALS,
                "search_epochs": SEARCH_EPOCHS,
                "final_epochs": FINAL_EPOCHS,
                "sampler": "TPESampler",
                "pruner": "MedianPruner",
                "seed": SEED,
            }
        )
        mlflow.log_dict(SEARCH_SPACE, "search_space.json")
        mlflow.log_dict(study.best_params, "best_params.json")
        mlflow.log_metrics(
            {
                "best_val_accuracy": study.best_value,
                "n_pruned_trials": len(pruned_trials),
            }
        )
        mlflow.log_text(study.trials_dataframe().to_csv(index=False), "trials.csv")
        print("Best configuration:", study.best_params)

        # The best configuration is trained again with more epochs and registered
        best = study.best_params
        train_model(
            MODEL_NAME,
            best["batch_size"],
            best["learning_rate"],
            FINAL_EPOCHS,
            register=True,
            nested=True,
        )


if __name__ == "__main__":
    main()
