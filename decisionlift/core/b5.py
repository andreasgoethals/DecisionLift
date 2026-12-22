"""Fit identity shared by the B5 campaign and the portable results reader."""

VARIANT = (r"^(?P<view>[^+]+\+)?n(?P<size>[1-9][0-9]*)_draw(?P<draw>0|[1-9][0-9]*)"
           r"(?P<ridge>\+ridge_v[23])?\Z")


def fit_version(model, task_type, training_size, version=3):
    """Return the producer required for one B5 arm in the requested study edition.

    V2 added the two smallest budgets and replaced OLS with ridge. V3 changes
    only linear regression, across every budget, provider and input combination.
    """
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError(f"Unknown B5 version: {version}")
    if model == "linear" and task_type == "regression":
        return version
    return 2 if version >= 2 and training_size in (32, 64) else 1


def revised_fit(model, task_type, training_size):
    """The B5 revision adds two budgets and changes the entire linear regression curve.

    The other fits at the original budgets keep their v1 plans and fold identities.
    No outcome, provider or representation enters this decision.
    """
    return fit_version(model, task_type, training_size, version=2) == 2
