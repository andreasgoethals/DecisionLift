"""Alibaba decision-model. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "bailian", "Alibaba", "decision-model",
    "https://{resource}.eu-central-1.maas.aliyuncs.com/compatible-mode/v1/systemone", "DASHSCOPE_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
