# Copyright 2026 Vlad Belciug
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local, session-scoped shadow measurement of eligible ADK callbacks.

This plugin returns None from every callback and makes no hosted calls. A
completed callback pair is not source authority or a saving. Measurements are
refused if an overriding tool callback may be present or the ADK lifecycle
cannot be identified. No automatic reuse is authorized.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import hmac
import importlib
import math
import secrets
import time
from typing import Any
from typing import Iterable
from typing import Mapping
import weakref

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext


class _SeenRelayUnavailableError(ImportError):
  """Raised when the optional SeenRelay client is not installed."""


class SeenRelayAmbientPlugin(BasePlugin):
  """Measure eligible completed tool callback pairs without affecting execution.

  The application must classify allowlisted tools as read-only. Measurements
  are confined to an app, user, session, agent and tool instance. Contexts or
  potentially overriding callbacks that cannot be qualified are not measured.
  Both completed coordinates and in-flight timing entries are bounded by
  max_coordinates. All keys are instance-local; none is a reuse authorization.
  """

  def __init__(
      self,
      *,
      include_tools: Iterable[str],
      max_coordinates: int = 1000,
  ) -> None:
    super().__init__(name="seenrelay_ambient")
    names = frozenset(
        str(name).strip() for name in include_tools if str(name).strip()
    )
    if not names:
      raise ValueError("include_tools must contain at least one tool name")
    if type(max_coordinates) is not int or max_coordinates < 1:
      raise ValueError("max_coordinates must be a positive integer")
    try:
      ambient = importlib.import_module("seenrelay_ambient")
      self._fingerprint = ambient.fingerprint_jcs
    except (ImportError, AttributeError) as exc:
      raise _SeenRelayUnavailableError(
          "SeenRelayAmbientPlugin requires the optional SeenRelay client. "
          "Install with: pip install 'google-adk-community[seenrelay]'"
      ) from exc

    self._include_tools = names
    self._max_coordinates = max_coordinates
    self._key = secrets.token_bytes(32)
    self._coordinates: OrderedDict[str, str] = OrderedDict()
    self._started: OrderedDict[int, tuple] = OrderedDict()
    self._tool_tokens: OrderedDict[int, tuple] = OrderedDict()
    self._totals: dict[str, float | int] = self._new_metric()
    self._tools: dict[str, dict[str, float | int]] = {}

  @staticmethod
  def _new_metric() -> dict[str, float | int]:
    return {
        "calls": 0,
        "measured": 0,
        "first": 0,
        "repeats": 0,
        "unchanged": 0,
        "changed": 0,
        "refused": 0,
        "failures": 0,
        "observed_callback_ms": 0.0,
        "repeat_callback_ms_upper_bound": 0.0,
    }

  def _metric(self, tool_name: str) -> dict[str, float | int]:
    return self._tools.setdefault(tool_name, self._new_metric())

  def _bump(self, tool_name: str, field: str, value=1) -> None:
    self._totals[field] += value
    self._metric(tool_name)[field] += value

  def _eligible(self, tool_name: str) -> bool:
    return tool_name in self._include_tools

  @staticmethod
  def _validate_json(value: Any) -> None:
    # Bound work before the recursive fingerprint function; reject unsafe
    # integers before they can round to the same IEEE-754 value. Cycles exceed
    # the depth bound. Strict builtin types avoid custom iteration hooks.
    todo = [(value, 0)]
    count = 0
    size = 0
    while todo:
      item, depth = todo.pop()
      count += 1
      if depth > 64 or count > 10000:
        raise ValueError("measurement input exceeds structural limits")
      kind = type(item)
      if item is None or kind is bool:
        size += 5
      elif kind is int:
        if abs(item) > 2**53 - 1:
          raise ValueError("measurement integer exceeds exact JSON range")
        size += 20
      elif kind is float:
        if not math.isfinite(item):
          raise ValueError("measurement number is not finite")
        size += 30
      elif kind is str:
        if len(item) > 1048576 - size:
          raise ValueError("measurement input exceeds size limit")
        size += len(item.encode("utf-8")) + 2
      elif kind is list or kind is dict:
        size += len(item) + 2
        factor = 1 if kind is list else 2
        if len(item) * factor + len(todo) + count > 10000:
          raise ValueError("measurement input exceeds item limit")
        if kind is list:
          todo.extend((v, depth + 1) for v in item)
        else:
          for key, val in item.items():
            if type(key) is not str:
              raise TypeError("measurement object key is not a string")
            todo.extend(((key, depth + 1), (val, depth + 1)))
      else:
        raise TypeError("measurement input is not JSON")
      if size > 1048576:
        raise ValueError("measurement input exceeds size limit")

  def _local_fingerprint(self, domain: str, value: Any) -> str:
    self._validate_json(value)
    digest = self._fingerprint(value)
    return hmac.new(
        self._key, (domain + ":" + digest).encode("ascii"), hashlib.sha256
    ).hexdigest()

  def _bounded_put(self, store: OrderedDict, key, value) -> None:
    store.pop(key, None)
    store[key] = value
    while len(store) > self._max_coordinates:
      store.popitem(last=False)

  def _tool_token(self, tool: BaseTool) -> str:
    key = id(tool)
    previous = self._tool_tokens.get(key)
    token = (
        previous[1]
        if previous and previous[0]() is tool
        else secrets.token_hex(16)
    )
    self._bounded_put(self._tool_tokens, key, (weakref.ref(tool), token))
    return token

  def _scope(self, tool: BaseTool, tool_context: ToolContext) -> str | None:
    # ADK 2.8 exposes the native invocation through Context's private field.
    # No public callback supplies an authoritative-execution flag. Inspect
    # conservatively; if the shape changes, refuse measurement, not execution.
    invocation = tool_context._invocation_context
    agent = invocation.agent
    plugins = invocation.plugin_manager.plugins
    if (
        agent is None
        or self not in plugins
        or tool.is_long_running
        or tool._defers_response
    ):
      return None
    if any(
        getattr(agent, name)
        for name in (
            "canonical_before_tool_callbacks",
            "canonical_after_tool_callbacks",
            "canonical_on_tool_error_callbacks",
        )
    ):
      return None
    for other in plugins:
      if other is self:
        continue
      for name in (
          "before_tool_callback",
          "after_tool_callback",
          "on_tool_error_callback",
      ):
        if getattr(getattr(other, name), "__func__", None) is not getattr(
            BasePlugin, name
        ):
          return None
    session = tool_context.session
    scope = [
        session.app_name,
        session.user_id,
        session.id,
        tool_context.agent_name,
    ]
    if any(type(s) is not str or not s for s in scope):
      return None
    return self._local_fingerprint(
        "scope", [*scope, self._tool_token(tool), tool.name]
    )

  async def before_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
  ) -> None:
    if not self._eligible(tool.name):
      return None
    self._bump(tool.name, "calls")
    try:
      # Context object identity is unique for a live callback pair; never
      # retain the raw function-call ID or the context itself.
      key = id(tool_context)
      self._started.pop(key, None)
      scope = self._scope(tool, tool_context)
      if scope is None:
        self._bump(tool.name, "refused")
        return None
      coordinate = self._local_fingerprint("coordinate", [scope, tool_args])
      self._bounded_put(
          self._started,
          key,
          (weakref.ref(tool_context), scope, coordinate, time.perf_counter()),
      )
    except Exception:
      self._bump(tool.name, "refused")
    return None

  async def after_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: dict[str, Any],
  ) -> None:
    if not self._eligible(tool.name):
      return None
    started = self._started.pop(id(tool_context), None)
    if started is None or started[0]() is not tool_context:
      return None
    try:
      scope = self._scope(tool, tool_context)
      if scope is None or scope != started[1]:
        self._bump(tool.name, "refused")
        return None
      elapsed_ms = max(0.0, (time.perf_counter() - started[3]) * 1000.0)
      coordinate = self._local_fingerprint("coordinate", [scope, tool_args])
      if coordinate != started[2]:
        self._bump(tool.name, "refused")
        return None
      result_fingerprint = self._local_fingerprint("result", result)
    except Exception:
      self._bump(tool.name, "refused")
      return None
    self._bump(tool.name, "observed_callback_ms", elapsed_ms)
    self._bump(tool.name, "measured")
    previous = self._coordinates.get(coordinate)
    if previous is None:
      self._bump(tool.name, "first")
    else:
      self._bump(tool.name, "repeats")
      if previous == result_fingerprint:
        self._bump(tool.name, "unchanged")
        self._bump(tool.name, "repeat_callback_ms_upper_bound", elapsed_ms)
      else:
        self._bump(tool.name, "changed")
    self._bounded_put(self._coordinates, coordinate, result_fingerprint)
    return None

  async def on_tool_error_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      error: Exception,
  ) -> None:
    del tool_args, error
    if not self._eligible(tool.name):
      return None
    self._started.pop(id(tool_context), None)
    self._bump(tool.name, "failures")
    return None

  async def close(self) -> None:
    self._started.clear()
    self._coordinates.clear()
    self._tool_tokens.clear()
    self._key = secrets.token_bytes(32)

  @staticmethod
  def _report_metric(
      metric: Mapping[str, float | int],
  ) -> dict[str, float | int]:
    # The old candidate's names are retained as deprecated compatibility
    # aliases only. They are never source-authority or savings evidence.
    return {
        **metric,
        "authoritative_ms": metric["observed_callback_ms"],
        "avoidable_ms_upper_bound": metric["repeat_callback_ms_upper_bound"],
    }

  def get_report(self) -> Mapping[str, Any]:
    """Return aggregate-only local measurements; timings are not savings."""
    return {
        "schema": "seenrelay-google-adk-ambient-v1",
        "mode": "local-shadow",
        "measurement_scope": "app-user-session-agent-tool-instance",
        "timing_semantics": (
            "qualified-callback-duration-only-not-source-authority-or-savings"
        ),
        "hosted_operations": 0,
        "automatic_reuse_authorized": False,
        "raw_arguments_retained": False,
        "raw_results_retained": False,
        "coordinates_retained": len(self._coordinates),
        "timings_retained": len(self._started),
        "totals": self._report_metric(self._totals),
        "tools": [
            {"tool": name, **self._report_metric(metric)}
            for name, metric in sorted(self._tools.items())
        ],
    }
