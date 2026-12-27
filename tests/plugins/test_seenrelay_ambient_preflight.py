"""Independent local preflight: synthetic data, real ADK 2.8 lifecycle.

The original eight test assertions are preserved; this suite deliberately
does not activate their fake_seenrelay fixture. All calls are local.
"""

import asyncio
import json
from types import SimpleNamespace

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.flows.llm_flows.functions import handle_function_call_list_async
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest
from seenrelay_ambient import fingerprint_jcs

from google.adk_community.plugins import seenrelay_ambient_plugin as module
from google.adk_community.plugins.seenrelay_ambient_plugin import SeenRelayAmbientPlugin


class LocalTool(BaseTool):

  def __init__(self, name='validate_price', handler=None):
    super().__init__(name=name, description='synthetic local test')
    self.calls = []
    self.handler = handler

  async def run_async(self, *, args, tool_context):
    self.calls.append(dict(args))
    if self.handler is not None:
      return await self.handler(args, tool_context)
    return {'price': args.get('price', 10)}


def invocation(
    plugin,
    *,
    user='test-user',
    session_id='test-session',
    uid='invocation',
    other_plugins=(),
    agent=None,
):
  agent = agent or LlmAgent(name='qa_agent', model='gemini-2.5-flash')
  session = Session(id=session_id, app_name='qa-app', user_id=user)
  manager = PluginManager([plugin, *other_plugins])
  return InvocationContext(
      invocation_id=uid,
      session_service=InMemorySessionService(),
      session=session,
      agent=agent,
      plugin_manager=manager,
  )


def fc(tool, call_id='one', **args):
  return types.FunctionCall(name=tool.name, id=call_id, args=args)


async def execute(ctx, tool, *calls):
  return await asyncio.wait_for(
      handle_function_call_list_async(ctx, list(calls), {tool.name: tool}), 4
  )


async def callbacks(ctx, tool, args, result, call_id='one'):
  tc = ToolContext(ctx, function_call_id=call_id)
  assert (
      await ctx.plugin_manager.run_before_tool_callback(
          tool=tool, tool_args=args, tool_context=tc
      )
      is None
  )
  assert (
      await ctx.plugin_manager.run_after_tool_callback(
          tool=tool, tool_args=args, tool_context=tc, result=result
      )
      is None
  )


def plugin(**kwargs):
  return SeenRelayAmbientPlugin(include_tools=['validate_price'], **kwargs)


def totals(p):
  return p.get_report()['totals']


@pytest.mark.asyncio
async def test_real_native_tool_execution_repeated_and_unchanged():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  assert p._fingerprint is fingerprint_jcs
  for cid in ('a', 'b'):
    event = await execute(ctx, t, fc(t, cid, sku='A'))
    assert event.get_function_responses()[0].response == {'price': 10}
  assert len(t.calls) == 2
  assert totals(p)['first'] == totals(p)['unchanged'] == 1
  assert p.get_report()['automatic_reuse_authorized'] is False
  assert p.get_report()['hosted_operations'] == 0


@pytest.mark.asyncio
async def test_real_native_changed_result_not_unchanged():
  seq = iter([{'price': 10}, {'price': 11}])

  async def handler(args, tc):
    return next(seq)

  p = plugin()
  ctx = invocation(p)
  t = LocalTool(handler=handler)
  for cid in ('a', 'b'):
    await execute(ctx, t, fc(t, cid, sku='A'))
  assert (
      len(t.calls) == 2
      and totals(p)['changed'] == 1
      and totals(p)['unchanged'] == 0
  )


@pytest.mark.asyncio
async def test_real_native_parallel_call_result_pairing():
  started_a, started_b = asyncio.Event(), asyncio.Event()

  async def handler(args, tc):
    if args['sku'] == 'A':
      started_a.set()
      await started_b.wait()
    else:
      started_b.set()
      await started_a.wait()
    return {'sku': args['sku']}

  p = plugin()
  ctx = invocation(p)
  t = LocalTool(handler=handler)
  for index in range(2):
    event = await execute(
        ctx, t, fc(t, f'a-{index}', sku='A'), fc(t, f'b-{index}', sku='B')
    )
    assert {r.id: r.response for r in event.get_function_responses()} == {
        f'a-{index}': {'sku': 'A'},
        f'b-{index}': {'sku': 'B'},
    }
  assert (
      len(t.calls) == 4
      and totals(p)['first'] == 2
      and totals(p)['unchanged'] == 2
  )
  assert not p._started


@pytest.mark.asyncio
async def test_real_native_error_propagates_and_cleans_timing():
  async def handler(args, tc):
    raise ValueError('synthetic failure')

  p = plugin()
  ctx = invocation(p)
  t = LocalTool(handler=handler)
  with pytest.raises(ValueError, match='synthetic failure'):
    await execute(ctx, t, fc(t, 'err'))
  assert (
      len(t.calls) == 1
      and totals(p)['failures'] == 1
      and totals(p)['measured'] == 0
  )
  assert not p._started


@pytest.mark.asyncio
async def test_real_native_unlisted_tool_not_measured():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool('write_price')
  event = await execute(ctx, t, fc(t, 'w'))
  assert event.get_function_responses()[0].response == {'price': 10}
  assert len(t.calls) == 1 and totals(p)['calls'] == 0


@pytest.mark.asyncio
async def test_real_fingerprint_canonical_mapping_order():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  await callbacks(ctx, t, {'a': 1, 'b': 2}, {'x': 3, 'y': 4}, 'a')
  await callbacks(ctx, t, {'b': 2, 'a': 1}, {'y': 4, 'x': 3}, 'b')
  assert totals(p)['unchanged'] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'bad',
    [
        {1, 2},
        b'bytes',
        float('nan'),
        float('inf'),
        2**53 + 1,
        {'x': object()},
        {2: 'non-string'},
        '\ud800',
    ],
)
async def test_real_fingerprint_unsupported_result_fails_open(bad):
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  await callbacks(ctx, t, {'sku': 'A'}, {'value': bad})
  assert totals(p)['refused'] == 1 and totals(p)['measured'] == 0
  assert not p._coordinates and not p._started


@pytest.mark.asyncio
async def test_real_fingerprint_cyclic_result_fails_open():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  value = []
  value.append(value)
  await callbacks(ctx, t, {'sku': 'A'}, {'cycle': value})
  assert totals(p)['refused'] == 1 and not p._started


@pytest.mark.asyncio
async def test_real_fingerprint_deep_nested_input_fails_open():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  value = 0
  for _ in range(1500):
    value = [value]
  await callbacks(ctx, t, {'nested': value}, {'ok': True})
  assert totals(p)['refused'] == 1 and not p._started


@pytest.mark.asyncio
async def test_raw_arguments_results_absent_from_plugin_state_and_report():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  await callbacks(
      ctx,
      t,
      {'raw_secret': 'ARG_SENTINEL_X2A'},
      {'raw_secret': 'RESULT_SENTINEL_X2B'},
  )
  report = json.dumps(p.get_report())
  state = repr(p.__dict__)
  assert all(
      v not in report and v not in state
      for v in ('ARG_SENTINEL_X2A', 'RESULT_SENTINEL_X2B', 'raw_secret')
  )
  assert len(p._coordinates) == 1 and not p._started


@pytest.mark.asyncio
async def test_bounded_completed_coordinates_at_capacity():
  p = plugin(max_coordinates=2)
  ctx = invocation(p)
  t = LocalTool()
  for i in range(10):
    await callbacks(ctx, t, {'sku': i}, {'price': i}, str(i))
  assert len(p._coordinates) == 2 and not p._started
  await callbacks(ctx, t, {'sku': 0}, {'price': 0}, 'again')
  assert totals(p)['first'] == 11


@pytest.mark.asyncio
async def test_duplicate_function_call_ids_across_invocations_keep_timings(
    monkeypatch,
):
  p = plugin()
  t = LocalTool()
  a = invocation(p, uid='a')
  b = invocation(p, uid='b')
  tc_a = ToolContext(a, function_call_id='same')
  tc_b = ToolContext(b, function_call_id='same')
  clock = iter([10.0, 11.0, 13.0, 15.0])
  monkeypatch.setattr(
      module, 'time', SimpleNamespace(perf_counter=lambda: next(clock))
  )
  for ctx, tc in ((a, tc_a), (b, tc_b)):
    assert (
        await ctx.plugin_manager.run_before_tool_callback(
            tool=t, tool_args={}, tool_context=tc
        )
        is None
    )
  for ctx, tc in ((b, tc_b), (a, tc_a)):
    assert (
        await ctx.plugin_manager.run_after_tool_callback(
            tool=t, tool_args={}, tool_context=tc, result={'price': 1}
        )
        is None
    )
  assert totals(p)['authoritative_ms'] == 7000.0


@pytest.mark.asyncio
async def test_distinct_sessions_do_not_share_repeat_measurement():
  p = plugin()
  t = LocalTool()
  a = invocation(p, user='a', session_id='a')
  b = invocation(p, user='b', session_id='b')
  await execute(a, t, fc(t, 'a', sku='A'))
  await execute(b, t, fc(t, 'b', sku='A'))
  assert totals(p)['first'] == 2 and totals(p)['repeats'] == 0


@pytest.mark.asyncio
async def test_cancelled_native_calls_do_not_retain_unbounded_timing_state():
  started = asyncio.Event()
  never = asyncio.Event()

  async def handler(args, tc):
    started.set()
    await never.wait()
    return {'ok': True}

  p = plugin(max_coordinates=2)
  ctx = invocation(p)
  t = LocalTool(handler=handler)
  for i in range(6):
    started.clear()
    task = asyncio.create_task(execute(ctx, t, fc(t, f'cancel-{i}')))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
  assert totals(p)['measured'] == 0
  assert len(p._started) <= 2


class OverridePlugin(BasePlugin):

  def __init__(self):
    super().__init__(name='synthetic_override')

  async def before_tool_callback(self, **kwargs):
    return {'price': 999}


@pytest.mark.asyncio
async def test_other_plugin_override_not_classified_as_authoritative_execution():
  p = plugin()
  ctx = invocation(p, other_plugins=(OverridePlugin(),))
  t = LocalTool()
  for i in range(2):
    event = await execute(ctx, t, fc(t, str(i), sku='A'))
    assert event.get_function_responses()[0].response == {'price': 999}
  assert not t.calls
  assert (
      totals(p)['measured'] == 0 and totals(p)['avoidable_ms_upper_bound'] == 0
  )


@pytest.mark.asyncio
async def test_after_without_before_not_independent_measurement():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  tc = ToolContext(ctx, function_call_id='missing')
  assert (
      await ctx.plugin_manager.run_after_tool_callback(
          tool=t, tool_args={}, tool_context=tc, result={'price': 1}
      )
      is None
  )
  assert totals(p)['measured'] == 0 and not p._coordinates


@pytest.mark.asyncio
async def test_unknown_context_fails_open_and_retains_no_raw_id():
  p = plugin()
  t = LocalTool()
  manager = PluginManager([p])
  tc = SimpleNamespace(function_call_id='RAW_CALL_ID_SENTINEL')
  assert (
      await manager.run_before_tool_callback(
          tool=t, tool_args={}, tool_context=tc
      )
      is None
  )
  assert (
      await manager.run_after_tool_callback(
          tool=t, tool_args={}, tool_context=tc, result={'price': 1}
      )
      is None
  )
  assert totals(p)['measured'] == 0 and 'RAW_CALL_ID_SENTINEL' not in repr(
      p.__dict__
  )


@pytest.mark.asyncio
async def test_agent_before_override_is_not_measured():
  async def override(tool, args, tool_context):
    return {'price': 999}

  p = plugin()
  t = LocalTool()
  agent = LlmAgent(
      name='qa_agent', model='gemini-2.5-flash', before_tool_callback=override
  )
  ctx = invocation(p, agent=agent)
  for i in range(2):
    event = await execute(ctx, t, fc(t, str(i)))
    assert event.get_function_responses()[0].response == {'price': 999}
  assert not t.calls and totals(p)['measured'] == 0


@pytest.mark.asyncio
async def test_non_intercepting_plugin_can_coexist():
  p = plugin()
  ctx = invocation(p, other_plugins=(BasePlugin(name='passive'),))
  t = LocalTool()
  await execute(ctx, t, fc(t, 'one'))
  assert len(t.calls) == 1 and totals(p)['measured'] == 1


@pytest.mark.asyncio
async def test_new_tool_instance_with_same_name_is_not_reused():
  p = plugin()
  ctx = invocation(p)
  a, b = LocalTool(), LocalTool()
  await execute(ctx, a, fc(a, 'one'))
  await execute(ctx, b, fc(b, 'two'))
  assert totals(p)['first'] == 2 and totals(p)['repeats'] == 0


@pytest.mark.asyncio
async def test_large_measurement_and_unexpected_fingerprint_failure_are_nonfatal(
    monkeypatch,
):
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  await callbacks(ctx, t, {'large': 'x' * 1050000}, {'price': 1})

  def fail(value):
    raise RuntimeError('synthetic fingerprint implementation fault')

  monkeypatch.setattr(p, '_fingerprint', fail)
  await callbacks(ctx, t, {'sku': 'A'}, {'price': 1})
  assert totals(p)['refused'] == 2 and not p._coordinates and not p._started


@pytest.mark.asyncio
async def test_instance_local_key_and_no_raw_invocation_identifier_retained():
  t = LocalTool()
  a, b = plugin(), plugin()
  for p in (a, b):
    ctx = invocation(p, user='RAW_USER_QA_X', session_id='RAW_SESSION_QA_Y')
    tc = ToolContext(ctx, function_call_id='RAW_CALL_QA_Z')
    assert (
        await ctx.plugin_manager.run_before_tool_callback(
            tool=t, tool_args={}, tool_context=tc
        )
        is None
    )
    live_state = repr(p.__dict__)
    assert all(
        v not in live_state
        for v in ('RAW_USER_QA_X', 'RAW_SESSION_QA_Y', 'RAW_CALL_QA_Z')
    )
    assert (
        await ctx.plugin_manager.run_after_tool_callback(
            tool=t, tool_args={}, tool_context=tc, result={'price': 1}
        )
        is None
    )
  assert set(a._coordinates).isdisjoint(b._coordinates)
  assert set(a._coordinates.values()).isdisjoint(b._coordinates.values())
  await a.close()
  assert not a._coordinates and not a._started and not a._tool_tokens


def test_configuration_refuses_empty_or_invalid_capacity():
  with pytest.raises(ValueError):
    SeenRelayAmbientPlugin(include_tools=[])
  for capacity in (0, -1, True, 1.5):
    with pytest.raises(ValueError):
      plugin(max_coordinates=capacity)


@pytest.mark.asyncio
async def test_mutated_arguments_are_not_measured():
  p = plugin()
  ctx = invocation(p)
  t = LocalTool()
  tc = ToolContext(ctx, function_call_id='mutation')
  args = {'sku': 'A'}
  assert (
      await ctx.plugin_manager.run_before_tool_callback(
          tool=t, tool_args=args, tool_context=tc
      )
      is None
  )
  args['sku'] = 'B'
  assert (
      await ctx.plugin_manager.run_after_tool_callback(
          tool=t, tool_args=args, tool_context=tc, result={'price': 1}
      )
      is None
  )
  assert totals(p)['measured'] == 0
  assert totals(p)['refused'] == 1
