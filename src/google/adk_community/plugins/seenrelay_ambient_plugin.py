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

"""Local shadow measurement for repeated read-only ADK tool validations.

The plugin never replaces a tool result and never performs hosted SeenRelay
CHECK or OBSERVE operations. It measures exact repetition so an application can
evaluate a workload before considering any reuse policy.
"""

from __future__ import annotations

from collections import OrderedDict
import importlib
import time
from typing import Any
from typing import Iterable
from typing import Mapping

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext


class _SeenRelayUnavailableError(ImportError):
  """Raised when the optional SeenRelay client is not installed."""


class SeenRelayAmbientPlugin(BasePlugin):
  """Measure exact repeated tool validations without suppressing execution.

  Args:
    include_tools: Explicit allowlist of tool names that the application has
      classified as read-only validation operations.
    max_coordinates: Maximum number of local fingerprints retained in memory.

  Raises:
    ValueError: If ``include_tools`` is empty or ``max_coordinates`` is less
      than one.
    ImportError: If the optional ``seenrelay`` package is not installed.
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
    if max_coordinates < 1:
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
    self._max_coordinates = int(max_coordinates)
    self._coordinates: OrderedDict[str, str] = OrderedDict()
    self._started: dict[str | int, float] = {}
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
        "authoritative_ms": 0.0,
        "avoidable_ms_upper_bound": 0.0,
    }

  def _metric(self, tool_name: str) -> dict[str, float | int]:
    return self._tools.setdefault(tool_name, self._new_metric())

  def _eligible(self, tool_name: str) -> bool:
    return tool_name in self._include_tools

  @staticmethod
  def _call_key(tool_context: ToolContext) -> str | int:
    function_call_id = getattr(tool_context, "function_call_id", None)
    return function_call_id if function_call_id else id(tool_context)

  def _touch(self, coordinate: str, result_fingerprint: str) -> None:
    self._coordinates.pop(coordinate, None)
    self._coordinates[coordinate] = result_fingerprint
    while len(self._coordinates) > self._max_coordinates:
      self._coordinates.popitem(last=False)

  async def before_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
  ) -> None:
    del tool_args
    if not self._eligible(tool.name):
      return None
    self._totals["calls"] += 1
    self._metric(tool.name)["calls"] += 1
    self._started[self._call_key(tool_context)] = time.perf_counter()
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

    started = self._started.pop(self._call_key(tool_context), None)
    elapsed_ms = (
        max(0.0, (time.perf_counter() - started) * 1000.0)
        if started is not None
        else 0.0
    )
    metric = self._metric(tool.name)
    self._totals["authoritative_ms"] += elapsed_ms
    metric["authoritative_ms"] += elapsed_ms

    try:
      coordinate = self._fingerprint(
          {
              "protocol": "google-adk-tool-call-exact-v1",
              "tool": tool.name,
              "arguments": tool_args,
          }
      )
      result_fingerprint = self._fingerprint(result)
    except (TypeError, ValueError, OverflowError):
      self._totals["refused"] += 1
      metric["refused"] += 1
      return None

    self._totals["measured"] += 1
    metric["measured"] += 1
    previous = self._coordinates.get(coordinate)
    if previous is None:
      self._totals["first"] += 1
      metric["first"] += 1
      self._touch(coordinate, result_fingerprint)
      return None

    self._totals["repeats"] += 1
    metric["repeats"] += 1
    if previous == result_fingerprint:
      self._totals["unchanged"] += 1
      metric["unchanged"] += 1
      self._totals["avoidable_ms_upper_bound"] += elapsed_ms
      metric["avoidable_ms_upper_bound"] += elapsed_ms
    else:
      self._totals["changed"] += 1
      metric["changed"] += 1
    self._touch(coordinate, result_fingerprint)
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
    self._started.pop(self._call_key(tool_context), None)
    self._totals["failures"] += 1
    self._metric(tool.name)["failures"] += 1
    return None

  def get_report(self) -> Mapping[str, Any]:
    """Return aggregate-only local measurements."""
    return {
        "schema": "seenrelay-google-adk-ambient-v1",
        "mode": "local-shadow",
        "hosted_operations": 0,
        "automatic_reuse_authorized": False,
        "raw_arguments_retained": False,
        "raw_results_retained": False,
        "coordinates_retained": len(self._coordinates),
        "totals": dict(self._totals),
        "tools": [
            {"tool": name, **dict(metric)}
            for name, metric in sorted(self._tools.items())
        ],
    }
