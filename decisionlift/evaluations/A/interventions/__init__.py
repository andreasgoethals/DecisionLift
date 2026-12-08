"""Built-in A2 interventions: ordinary `INTERVENTION` plug-ins, one per file.

Each exports `INTERVENTION` with `eligible(question, fields)`, `transform(payload)` and
`align(probabilities)` (`decisionlift.core.interfaces.Intervention`), exactly like an external
intervention. A built-in study (config/A/A2.yaml) selects one through its reviewed
`transformation` value; an external one through `handler`.
"""
