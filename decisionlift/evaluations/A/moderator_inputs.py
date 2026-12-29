"""Group A inputs for exploratory moderator analyses (`evaluations.common.moderators`).

The shared module never imports Group A. These wrappers read the verified A1 comparison,
the A2 robustness summaries and the model-property file, and pass them in.
"""

from __future__ import annotations

from decisionlift.evaluations.common import moderators


def read_a1_tables(tables=None, cohort=None):
    """`(frames, receipt)` of the verified A1 comparison (or an explicitly named ZIP)."""
    from decisionlift.evaluations.A import comparison_report

    return comparison_report.read_tables(comparison_report.report_config(cohort), tables, cohort=cohort)


def decision_properties(tables=None, *, cohort=None):
    return moderators.decision_properties(tables, cohort=cohort, read_a1=read_a1_tables)


def dataset_moderators(datasets=None, *, gains=None, decision_tables=None, cohort=None):
    return moderators.dataset_moderators(datasets, gains=gains, decision_tables=decision_tables, cohort=cohort,
                                         read_a1=read_a1_tables)


def model_covariates(properties=None):
    from decisionlift.evaluations.A.model_properties import covariates

    return moderators.model_covariates(properties, reader=covariates)


def model_robustness(effects=None):
    """A2 replay noise and presentation sensitivity from the compact A2 summaries."""
    if effects is None:
        from decisionlift.evaluations.A.study_reports import robustness_tables

        try:
            effects, _ = robustness_tables()
        except (OSError, ValueError, KeyError) as error:
            return moderators.model_robustness(None)[0], f"pending: {error}"
    return moderators.model_robustness(effects)


def model_level_associations(gains, covariates=None, **options):
    if covariates is None:
        covariates, _ = model_covariates()
    return moderators.model_level_associations(gains, covariates, **options)
