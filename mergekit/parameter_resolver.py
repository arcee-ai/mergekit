# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

"""Resolve parameter filters, gradients, and defaults in descending precedence."""

from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

from mergekit.common import ModelReference
from mergekit.config import ConditionalParameter, ParameterSetting, evaluate_setting
from mergekit.merge_methods.base import (
    MergeMethodSpec,
    ParameterScope,
    ParameterSpec,
)

Settings = Optional[Mapping[str, ParameterSetting]]


def resolve_parameter(
    parameter: ParameterSpec,
    settings: Iterable[Settings],
    *,
    tensor_name: str,
    t: float = 0,
    model: Optional[ModelReference] = None,
) -> Any:
    for scope in settings:
        if scope is not None and parameter.name in scope:
            value = evaluate_setting(
                tensor_name, scope[parameter.name], t, validate=parameter.validate
            )
            if value is not None:
                return value
    if parameter.required:
        location = f"{model}.{tensor_name}" if model is not None else tensor_name
        raise RuntimeError(
            f"Missing required parameter {parameter.name} for {location}"
        )
    return parameter.validate(parameter.default)


def resolve_parameters(
    spec: MergeMethodSpec,
    *,
    tensor_name: str,
    inputs: Mapping[ModelReference, str],
    sources: Callable[[Optional[ModelReference]], Iterable[Settings]],
    base_model: Optional[ModelReference] = None,
    t: float = 0,
) -> Tuple[Dict[str, Any], Dict[ModelReference, Dict[str, Any]]]:
    shared_settings = tuple(sources(None))
    shared = {
        p.name: resolve_parameter(p, shared_settings, tensor_name=tensor_name, t=t)
        for p in spec.shared_parameters
    }
    per_input = {}
    for model, input_name in inputs.items():
        settings = tuple(sources(model))
        per_input[model] = {
            p.name: resolve_parameter(
                p, settings, tensor_name=input_name, model=model, t=t
            )
            for p in spec.input_parameters
            if model != base_model or p.scope == ParameterScope.INPUT
        }
    return shared, per_input


def _setting_matches_filter(target_name: str, setting: ParameterSetting) -> bool:
    if isinstance(setting, ConditionalParameter):
        setting = [setting]
    if not isinstance(setting, list) or all(
        isinstance(e, (float, int, bool, str)) for e in setting
    ):
        return False
    for cond in setting:
        if not isinstance(cond, ConditionalParameter):
            continue
        if cond.filter is not None and (
            cond.filter == "*" or (target_name and cond.filter in target_name)
        ):
            return True
    return False


def matches_any_filter(
    *,
    tensor_name: str,
    inputs: Mapping[ModelReference, str],
    sources: Callable[[Optional[ModelReference]], Iterable[Settings]],
) -> bool:
    """Return True if any parameter filter explicitly matches tensor_name or its inputs."""
    for scope in sources(None):
        if scope is None:
            continue
        for setting in scope.values():
            if _setting_matches_filter(tensor_name, setting):
                return True
    for model, input_name in inputs.items():
        for scope in sources(model):
            if scope is None:
                continue
            for setting in scope.values():
                if _setting_matches_filter(input_name, setting):
                    return True
    return False
