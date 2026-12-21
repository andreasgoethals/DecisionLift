"""Fit identity shared by the B5 campaign and the portable results reader."""

VARIANT = (r"^(?P<view>[^+]+\+)?n(?P<size>[1-9][0-9]*)_draw(?P<draw>0|[1-9][0-9]*)"
           r"(?P<ridge>\+ridge_v2)?\Z")


def revised_fit(model, task_type, training_size):
    """The B5 revision adds two budgets and changes the entire linear regression curve.

    The other fits at the original budgets keep their v1 plans and fold identities.
    No outcome, provider or representation enters this decision.
    """
    return training_size in (32, 64) or (model == "linear" and task_type == "regression")
