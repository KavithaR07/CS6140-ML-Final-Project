from sklearn.ensemble import RandomForestRegressor

from ensemble_shared import run_model

PARAMETER_GRID = [
    {"max_depth": 3, "min_samples_leaf": 20},
    {"max_depth": 5, "min_samples_leaf": 20},
    {"max_depth": 5, "min_samples_leaf": 50},
    {"max_depth": 8, "min_samples_leaf": 50}
]


def make_model(params):
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=0.7,
        random_state=42,
        n_jobs=-1
    )


if __name__ == "__main__":
    run_model(
        model_name="random_forest",
        make_model=make_model,
        parameter_grid=PARAMETER_GRID
    )