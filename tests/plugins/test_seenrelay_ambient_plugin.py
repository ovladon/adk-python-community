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

from __future__ import annotations

import hashlib
import json
from types import ModuleType

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
import pytest

from google.adk_community.plugins.seenrelay_ambient_plugin import SeenRelayAmbientPlugin


class _Tool(BaseTool):

  def __init__(self, name: str = "validate_price") -> None:
    super().__init__(name=name, description="test tool")


def _fingerprint(value):
  payload = json.dumps(
      value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
  )
  return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


@pytest.fixture(autouse=True)
def fake_seenrelay(monkeypatch):
  module = ModuleType("seenrelay_ambient")
  module.fingerprint_jcs = _fingerprint
  monkeypatch.setitem(__import__("sys").modules, "seenrelay_ambient", module)


def _context(manager, call_id):
  invocation = InvocationContext(
      invocation_id=call_id,
      session_service=InMemorySessionService(),
      session=Session(
          id="test-session", app_name="test-app", user_id="test-user"
      ),
      agent=LlmAgent(name="test_agent", model="gemini-2.5-flash"),
      plugin_manager=manager,
  )
  return ToolContext(invocation, function_call_id=call_id)


async def _complete(manager, plugin, tool, args, result, call_id="call-1"):
  context = _context(manager, call_id)
  before = await manager.run_before_tool_callback(
      tool=tool, tool_args=args, tool_context=context
  )
  assert before is None
  after = await manager.run_after_tool_callback(
      tool=tool, tool_args=args, tool_context=context, result=result
  )
  assert after is None
  return plugin.get_report()


@pytest.mark.asyncio
async def test_exact_repeat_never_short_circuits_authoritative_execution():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  tool = _Tool()
  executions = 0

  for call_id in ("a", "b"):
    context = _context(manager, call_id)
    assert (
        await manager.run_before_tool_callback(
            tool=tool, tool_args={"sku": "A"}, tool_context=context
        )
        is None
    )
    executions += 1
    assert (
        await manager.run_after_tool_callback(
            tool=tool,
            tool_args={"sku": "A"},
            tool_context=context,
            result={"price": 10},
        )
        is None
    )

  assert executions == 2
  totals = plugin.get_report()["totals"]
  assert totals["repeats"] == 1
  assert totals["unchanged"] == 1


@pytest.mark.asyncio
async def test_changed_result_is_not_counted_as_unchanged():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  tool = _Tool()
  await _complete(manager, plugin, tool, {"sku": "A"}, {"price": 10}, "a")
  report = await _complete(
      manager, plugin, tool, {"sku": "A"}, {"price": 11}, "b"
  )
  assert report["totals"]["changed"] == 1
  assert report["totals"]["unchanged"] == 0


@pytest.mark.asyncio
async def test_different_arguments_are_distinct_coordinates():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  tool = _Tool()
  await _complete(manager, plugin, tool, {"sku": "A"}, {"price": 10}, "a")
  report = await _complete(
      manager, plugin, tool, {"sku": "B"}, {"price": 10}, "b"
  )
  assert report["totals"]["first"] == 2
  assert report["totals"]["repeats"] == 0


@pytest.mark.asyncio
async def test_non_json_input_fails_open_without_replacing_result():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  tool = _Tool()
  context = _context(manager, "a")
  assert (
      await manager.run_before_tool_callback(
          tool=tool, tool_args={"bad": {1, 2}}, tool_context=context
      )
      is None
  )
  assert (
      await manager.run_after_tool_callback(
          tool=tool,
          tool_args={"bad": {1, 2}},
          tool_context=context,
          result={"ok": True},
      )
      is None
  )
  assert plugin.get_report()["totals"]["refused"] == 1


@pytest.mark.asyncio
async def test_report_retains_no_raw_arguments_or_results():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  report = await _complete(
      manager,
      plugin,
      _Tool(),
      {"secret_argument": "DO_NOT_RETAIN"},
      {"secret_result": "DO_NOT_RETAIN_EITHER"},
  )
  rendered = json.dumps(report, sort_keys=True)
  assert "DO_NOT_RETAIN" not in rendered
  assert "DO_NOT_RETAIN_EITHER" not in rendered
  assert report["raw_arguments_retained"] is False
  assert report["raw_results_retained"] is False


@pytest.mark.asyncio
async def test_bounded_state_evicts_old_coordinates():
  plugin = SeenRelayAmbientPlugin(
      include_tools=["validate_price"], max_coordinates=1
  )
  manager = PluginManager([plugin])
  tool = _Tool()
  await _complete(manager, plugin, tool, {"sku": "A"}, {"price": 10}, "a")
  report = await _complete(
      manager, plugin, tool, {"sku": "B"}, {"price": 20}, "b"
  )
  assert report["coordinates_retained"] == 1


@pytest.mark.asyncio
async def test_unlisted_tool_is_not_measured():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  report = await _complete(
      manager,
      plugin,
      _Tool("write_price"),
      {"sku": "A"},
      {"ok": True},
  )
  assert report["totals"]["calls"] == 0
  assert report["coordinates_retained"] == 0


@pytest.mark.asyncio
async def test_tool_error_is_observed_without_recovery():
  plugin = SeenRelayAmbientPlugin(include_tools=["validate_price"])
  manager = PluginManager([plugin])
  tool = _Tool()
  context = _context(manager, "a")
  assert (
      await manager.run_before_tool_callback(
          tool=tool, tool_args={"sku": "A"}, tool_context=context
      )
      is None
  )
  assert (
      await manager.run_on_tool_error_callback(
          tool=tool,
          tool_args={"sku": "A"},
          tool_context=context,
          error=RuntimeError("boom"),
      )
      is None
  )
  assert plugin.get_report()["totals"]["failures"] == 1
