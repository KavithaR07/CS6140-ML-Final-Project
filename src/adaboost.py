from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

from ensemble_shared import run_model

PARAMETER_GRID = [
    {"max_depth": 2, "learning_rate": 0.01},
    {"max_depth": 2, "learning_rate": 0.1},
    {"max_depth": 3, "learning_rate": 0.01},
    {"max_depth": 3, "learning_rate": 0.1}
]


def make_model(params):
    estimator = DecisionTreeRegressor(
        max_depth=params["max_depth"],
        min_samples_leaf=20,
        random_state=42
    )

    return AdaBoostRegressor(
        estimator=estimator,
        n_estimators=100,
        learning_rate=params["learning_rate"],
        loss="linear",
        random_state=42
    )


if __name__ == "__main__":
    run_model(
        model_name="adaboost",
        make_model=make_model,
        parameter_grid=PARAMETER_GRID
    )