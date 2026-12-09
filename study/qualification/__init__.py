"""Campaign side of B0: identity bridges for historical predictor evidence.

The reusable predictor-contract machinery is the framework evaluation
`decisionlift.evaluations.contracts`; the identities and the generic bridge check are in
`decisionlift.evaluations.common.acceptance`. This package holds what belongs to this study
only: the tool that recomputes protocol and predictor identities at an archived commit
(`bridge`) and the reviewed bridge records it produced (`bridges/`). Nothing in
`decisionlift` imports it; a signed B0 acceptance names a bridge by path and checksum.
"""
