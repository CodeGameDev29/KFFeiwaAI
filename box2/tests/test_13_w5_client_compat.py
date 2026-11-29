"""


Hermetic: the module needs no litellm (it falls back to a plain base class off the gateway image), so every row
here runs on the host. The proxy-level proof - the real LiteLLM 1.101.0 proxy, the shipped config, fake backends
that reject a late system message - is box2/scripts/verify_w5_messages_offline.py (rows Y, Y2, Y3, Y4).

"""

import asyncio
import base64
import copy
import importlib.util
import json

import pytest
import yaml

from conftest import BOX2_DIR

HOOK_FILE = BOX2_DIR / "gateway" / "w5_client_compat.py"
CONFIG_FILE = BOX2_DIR / "gateway" / "config.yaml"
ROLES = ("feiwa-exec", "feiwa-judge", "feiwa-fast", "feiwa-plan-q", "feiwa-judge-b3")
NOT_ROLES = ("feiwa", "feiwa-300b", "feiwa-plan", "primary", "primary-box3", "fallback", "omni", "image-sdxl", "Feiwa-Exec",
             "feiwa-exec ", "openai/feiwa-exec", None)
CALLS = ("acompletion", "anthropic_messages", "aresponses")
NOTE_SYS = ("Operator note (not from the user): the following was originally a mid-conversation system-role "
            "reminder.")
NOTE_DEV = ("Operator note (not from the user): the following was originally a mid-conversation developer-role "
            "reminder.")


def _load():
    spec = importlib.util.spec_from_file_location("w5_client_compat_under_test", HOOK_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load()


class _CallType:  # the proxy passes a CallTypes enum member on some paths, a plain route string on others
    def __init__(self, value):
        self.value = value


def _hook(data, call_type):
    return asyncio.run(W.handler.async_pre_call_hook(None, None, data, call_type))


def _fix(data, call_type):
    """Run the hook on a deep copy; return (result, original) so a row can compare both."""
    original = copy.deepcopy(data)
    return _hook(data, call_type), original


def _bodies_with_late_system():
    chat = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "system", "content": "late"}], "max_tokens": 8, "stream": True}
    msgs = {"system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.296"},
                       {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]},
                         {"role": "system", "content": "# Environment"}], "max_tokens": 8,
            "metadata": {"user_id": "u"}}
    resp = {"instructions": "You are Codex.", "store": False,
            "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "d"}]},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
                      {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "late"}]}]}
    return {"acompletion": chat, "anthropic_messages": msgs, "aresponses": resp}


# ------------------------------------------------------------------------------------------ other names untouched


@pytest.mark.parametrize("model", NOT_ROLES)
@pytest.mark.parametrize("call", CALLS)
def test_every_other_model_name_passes_through_byte_identical(model, call):
    body = dict(_bodies_with_late_system()[call], model=model)
    before = json.dumps(body, sort_keys=False)
    inner = body.get("messages", body.get("input"))
    out = _hook(body, call)
    assert out is body
    assert json.dumps(out, sort_keys=False) == before
    assert out.get("messages", out.get("input")) is inner


def test_the_role_set_is_exactly_the_four_w5_names_and_no_phase1_name():
    assert W.ROLE_NAMES == frozenset(ROLES)
    assert not W.ROLE_NAMES & {"feiwa", "feiwa-300b", "feiwa-plan", "primary", "primary-box3", "fallback", "extraction"}


def test_the_role_names_are_the_gateways_role_names():
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    names = {m["model_name"] for m in cfg["model_list"]} | set(cfg["router_settings"].get("model_group_alias") or {})
    assert W.ROLE_NAMES <= names


@pytest.mark.parametrize("call", ("aembedding", "aimage_generation", "atext_completion", "anthropic_count_tokens", None))
def test_other_call_types_on_a_role_name_are_untouched(call):
    body = dict(_bodies_with_late_system()["acompletion"], model="feiwa-exec")
    before = json.dumps(body)
    assert _hook(body, call) is body and json.dumps(body) == before


# ---------------------------------------------------------------------------------------------- chat completions


@pytest.mark.parametrize("model", ROLES)
@pytest.mark.parametrize("messages", ([], [{"role": "user", "content": "q"}],
                                      [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                      [{"role": "system", "content": [{"type": "text", "text": "s"}]},
                                       {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]))
def test_chat_with_nothing_to_fix_is_untouched(model, messages):
    body = {"model": model, "messages": messages, "max_tokens": 64}
    inner = body["messages"]
    before = json.dumps(body)
    assert _hook(body, "acompletion") is body
    assert body["messages"] is inner and json.dumps(body) == before


def test_chat_missing_or_odd_messages_are_untouched():
    for body in ({"model": "feiwa-exec"}, {"model": "feiwa-exec", "messages": None},
                 {"model": "feiwa-exec", "messages": "text"}):
        before = json.dumps(body)
        assert json.dumps(_hook(body, "acompletion")) == before


@pytest.mark.parametrize("call", ("acompletion", "completion", _CallType("acompletion")))
def test_chat_late_system_becomes_a_user_note_in_place(call):
    body = {"model": "feiwa-exec", "messages": [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "# Environment\ncwd /tmp"},
        {"role": "user", "content": "q2"}]}
    kept = body["messages"]
    out, _ = _fix(body, call)
    m = out["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "user"]
    assert m[3] == {"role": "user", "content": NOTE_SYS + "\n\n# Environment\ncwd /tmp"}
    # the messages around it are the very same objects (nothing else rewritten)
    assert m[0] is kept[0] and m[1] is kept[1] and m[2] is kept[2] and m[4] is kept[4]


def test_chat_one_leading_developer_becomes_system():
    body = {"model": "feiwa-fast", "messages": [{"role": "developer", "content": "d"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "acompletion")
    assert out["messages"] == [{"role": "system", "content": "d"}, {"role": "user", "content": "q"}]


def test_chat_leading_run_merges_into_one_system_message_in_order():
    body = {"model": "feiwa-judge", "messages": [
        {"role": "system", "content": "one"}, {"role": "developer", "content": "two"},
        {"role": "system", "content": "three"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "acompletion")
    assert out["messages"] == [{"role": "system", "content": "one\n\ntwo\n\nthree"}, {"role": "user", "content": "q"}]


def test_chat_leading_run_with_content_arrays_keeps_every_part():
    p1 = {"type": "text", "text": "one", "cache_control": {"type": "ephemeral"}}
    body = {"model": "feiwa-plan-q", "messages": [
        {"role": "system", "content": [p1]}, {"role": "system", "content": "two"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "acompletion")
    head = out["messages"][0]
    assert head["role"] == "system"
    assert head["content"] == [p1, {"type": "text", "text": "\n\n"}, {"type": "text", "text": "two"}]


def test_chat_late_system_with_content_array_keeps_the_parts_after_the_note():
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    body = {"model": "feiwa-exec", "messages": [{"role": "user", "content": "q"}, {"role": "system", "content": parts}]}
    out, _ = _fix(body, "acompletion")
    assert out["messages"][1] == {"role": "user", "content": [{"type": "text", "text": NOTE_SYS}] + parts}


def test_chat_late_developer_note_names_the_developer_role():
    body = {"model": "feiwa-exec", "messages": [{"role": "user", "content": "q"}, {"role": "developer", "content": "d"}]}
    out, _ = _fix(body, "acompletion")
    assert out["messages"][1] == {"role": "user", "content": NOTE_DEV + "\n\nd"}


def test_chat_many_system_messages():
    body = {"model": "feiwa-exec", "messages": [
        {"role": "system", "content": "s1"}, {"role": "system", "content": "s2"},
        {"role": "user", "content": "q1"}, {"role": "system", "content": "m1"}, {"role": "system", "content": "m2"},
        {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}, {"role": "system", "content": "t"}]}
    out, _ = _fix(body, "acompletion")
    m = out["messages"]
    assert [x["role"] for x in m] == ["system", "user", "user", "user", "assistant", "user", "user"]
    assert m[0]["content"] == "s1\n\ns2"
    assert [x["content"].split("\n\n", 1)[1] for x in (m[2], m[3], m[6])] == ["m1", "m2", "t"]
    assert all(x["role"] != "system" for x in m[1:])


def test_chat_note_never_splits_a_tool_call_from_its_results():
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}},
        {"id": "c2", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]}
    body = {"model": "feiwa-exec", "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "q"}, call,
        {"role": "system", "content": "between call and result"},
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
        {"role": "system", "content": "between the results"},
        {"role": "tool", "tool_call_id": "c2", "content": "r2"},
        {"role": "assistant", "content": "done"}]}
    out, _ = _fix(body, "acompletion")
    m = out["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "tool", "user", "user", "assistant"]
    assert m[3]["content"] == "r1" and m[4]["content"] == "r2"
    assert m[5]["content"].endswith("between call and result") and m[6]["content"].endswith("between the results")


def test_chat_note_after_trailing_tool_results_goes_last():
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                                  "function": {"name": "Bash", "arguments": "{}"}}]}
    body = {"model": "feiwa-exec", "messages": [{"role": "user", "content": "q"}, call,
                                                {"role": "system", "content": "env"},
                                                {"role": "tool", "tool_call_id": "c1", "content": "r1"}]}
    out, _ = _fix(body, "acompletion")
    assert [x["role"] for x in out["messages"]] == ["user", "assistant", "tool", "user"]


def test_chat_other_request_fields_are_untouched():
    body = {"model": "feiwa-exec", "temperature": 0.2, "tools": [{"type": "function", "function": {"name": "x"}}],
            "stream": True, "messages": [{"role": "user", "content": "q"}, {"role": "system", "content": "e"}]}
    out, original = _fix(body, "acompletion")
    assert {k: v for k, v in out.items() if k != "messages"} == {k: v for k, v in original.items() if k != "messages"}


# ------------------------------------------------------------------------------------- /v1/messages (Anthropic)


def test_messages_without_system_entries_are_untouched_billing_header_included():
    body = dict(_bodies_with_late_system()["anthropic_messages"], model="feiwa-exec")
    body["messages"] = body["messages"][:1]
    before = json.dumps(body)
    assert _hook(body, "anthropic_messages") is body and json.dumps(body) == before


@pytest.mark.parametrize("model", ROLES)
def test_messages_claude_code_environment_block_becomes_a_user_turn_in_place(model):
    body = dict(_bodies_with_late_system()["anthropic_messages"], model=model)
    system_before = copy.deepcopy(body["system"])
    out, _ = _fix(body, "anthropic_messages")
    assert out["system"] == system_before  # untouched: no leading run to hoist
    assert out["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "q"}]},
        {"role": "user", "content": [{"type": "text", "text": NOTE_SYS}, {"type": "text", "text": "# Environment"}]}]


def test_messages_leading_run_is_hoisted_into_system_strings_stay_a_string():
    body = {"model": "feiwa-exec", "system": "top", "messages": [
        {"role": "system", "content": "lead"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "anthropic_messages")
    assert out["system"] == "top\n\nlead"
    assert out["messages"] == [{"role": "user", "content": "q"}]


def test_messages_leading_run_with_blocks_keeps_cache_control_blocks():
    top = [{"type": "text", "text": "top", "cache_control": {"type": "ephemeral"}}]
    body = {"model": "feiwa-exec", "system": copy.deepcopy(top), "messages": [
        {"role": "system", "content": "lead"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "anthropic_messages")
    assert out["system"] == top + [{"type": "text", "text": "\n\n"}, {"type": "text", "text": "lead"}]


def test_messages_leading_run_without_a_system_field():
    body = {"model": "feiwa-exec", "messages": [{"role": "system", "content": "lead"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "anthropic_messages")
    assert out["system"] == "lead" and out["messages"] == [{"role": "user", "content": "q"}]


def test_messages_note_goes_after_the_tool_result_turn():
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "hi"},
                                          {"type": "text", "text": "and more"}]}
    body = {"model": "feiwa-exec", "messages": [{"role": "user", "content": "q"}, use,
                                                {"role": "system", "content": "env"}, result,
                                                {"role": "assistant", "content": "ok"}]}
    out, _ = _fix(body, "anthropic_messages")
    m = out["messages"]
    assert m[1] is use and m[2] is result
    assert m[3] == {"role": "user", "content": [{"type": "text", "text": NOTE_SYS}, {"type": "text", "text": "env"}]}
    assert m[4] == {"role": "assistant", "content": "ok"}


def test_messages_empty_list_is_untouched():
    body = {"model": "feiwa-exec", "messages": []}
    assert _hook(body, "anthropic_messages") == {"model": "feiwa-exec", "messages": []}


# -------------------------------------------------------------------------------------- /v1/responses (Codex)


@pytest.mark.parametrize("model", ROLES)
def test_responses_codex_shape_folds_the_leading_developer_and_notes_the_late_one(model):
    body = dict(_bodies_with_late_system()["aresponses"], model=model)
    out, _ = _fix(body, "aresponses")
    assert out["instructions"] == "You are Codex.\n\nd"
    assert out["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": NOTE_DEV},
                                                         {"type": "input_text", "text": "late"}]}]
    assert out["store"] is False


def test_responses_without_instructions_or_with_string_input():
    body = {"model": "feiwa-exec", "input": [{"role": "developer", "content": "d"}, {"role": "user", "content": "q"}]}
    out, _ = _fix(body, "aresponses")
    assert out["instructions"] == "d" and out["input"] == [{"role": "user", "content": "q"}]
    s = {"model": "feiwa-exec", "input": "just a string", "instructions": "i"}
    before = json.dumps(s)
    assert json.dumps(_hook(s, "aresponses")) == before


def test_responses_with_nothing_to_fix_is_untouched():
    body = {"model": "feiwa-exec", "instructions": "i", "input": [{"type": "message", "role": "user", "content": "q"}]}
    before = json.dumps(body)
    assert _hook(body, "aresponses") is body and json.dumps(body) == before


def test_responses_leading_item_with_non_text_content_is_not_folded_but_kept_as_a_note():
    img = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
    body = {"model": "feiwa-exec", "input": [{"type": "message", "role": "developer", "content": [img]},
                                             {"type": "message", "role": "user", "content": "q"}]}
    out, _ = _fix(body, "aresponses")
    assert "instructions" not in out
    assert out["input"][0] == {"type": "message", "role": "user",
                               "content": [{"type": "input_text", "text": NOTE_DEV}, img]}


def test_responses_note_never_splits_a_function_call_from_its_output():
    body = {"model": "feiwa-exec", "input": [
        {"type": "message", "role": "user", "content": "q"},
        {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
        {"type": "message", "role": "developer", "content": "env"},
        {"type": "function_call_output", "call_id": "c1", "output": "hi"},
        {"type": "message", "role": "user", "content": "next"}]}
    out, _ = _fix(body, "aresponses")
    assert [i.get("type") for i in out["input"]] == ["message", "function_call", "function_call_output", "message",
                                                     "message"]
    assert out["input"][3]["content"] == NOTE_DEV + "\n\nenv"



A_TOOLS = [{"name": "Read", "input_schema": {"type": "object"}},
           {"name": "Bash", "description": "Run a shell command", "input_schema": {"type": "object"},
            "cache_control": {"type": "ephemeral"}},
           {"type": "web_search_20250305", "name": "web_search"}]
C_TOOLS = [{"type": "function", "function": {"name": "Read", "parameters": {"type": "object"}}},
           {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}]
R_TOOLS = [{"type": "function", "name": "Read", "parameters": {"type": "object"}},
           {"type": "function", "name": "shell_command", "parameters": {"type": "object"}}]
NINFER_ROLES = ("feiwa-exec", "feiwa-judge", "feiwa-plan-q")
OTHER_ROLES = ("feiwa-fast", "feiwa-judge-b3")
NOTE_BASH = "Operator note (not from the user): you must call the tool Bash now."
NOTE_SHELL = "Operator note (not from the user): you must call the tool shell_command now."
NOTE_ANY = "Operator note (not from the user): you must call one of the offered tools now."


def _forced_bodies():
    return {
        "anthropic_messages": {"max_tokens": 64, "tools": copy.deepcopy(A_TOOLS),
                               "tool_choice": {"type": "tool", "name": "Bash"},
                               "messages": [{"role": "user", "content": "run echo hi"}]},
        "acompletion": {"max_tokens": 64, "tools": copy.deepcopy(C_TOOLS),
                        "tool_choice": {"type": "function", "function": {"name": "Bash"}},
                        "messages": [{"role": "user", "content": "run echo hi"}]},
        "aresponses": {"input": "run echo hi", "tools": copy.deepcopy(R_TOOLS), "max_output_tokens": 64,
                       "tool_choice": {"type": "function", "name": "shell_command"}},
    }


def test_role_backend_table_names_every_role_once():
    assert set(W.ROLE_BACKEND) == W.ROLE_NAMES
    assert W.ROLE_BACKEND == {"feiwa-exec": "ninfer", "feiwa-judge": "ninfer", "feiwa-fast": "vllm",
                              "feiwa-plan-q": "ninfer", "feiwa-judge-b3": "mlx"}
    assert "llama-server" not in W.BACKEND_API_BASE and not any(":8090" in b for b in W.BACKEND_API_BASE.values())
    assert W.FORCE_TO_AUTO == {"ninfer"} and W.DROP_PARALLEL_FALSE == {"ninfer"}


def test_role_backend_table_matches_the_config_api_bases():
    # the table is what a future backend change edits (one line); this row fails until config.yaml agrees
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    by_name = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
    alias = cfg["router_settings"].get("model_group_alias") or {}
    for role, backend in W.ROLE_BACKEND.items():
        params = by_name[alias.get(role, role)]
        assert params["api_base"].rstrip("/") == W.BACKEND_API_BASE[backend].rstrip("/"), role


@pytest.mark.parametrize("model", NINFER_ROLES)
def test_messages_forced_named_tool_becomes_auto_with_only_that_tool_and_a_note(model):
    body = dict(_forced_bodies()["anthropic_messages"], model=model)
    first = body["messages"][0]
    out = _hook(body, "anthropic_messages")
    assert out is body
    assert out["tool_choice"] == {"type": "auto"}
    assert out["tools"] == [A_TOOLS[1]], "only the forced tool, every field of it kept (cache_control included)"
    assert out["messages"][0] is first and out["max_tokens"] == 64
    assert out["messages"][-1] == {"role": "user", "content": [{"type": "text", "text": NOTE_BASH}]}
    assert len(out["messages"]) == 2


def test_messages_forced_any_becomes_auto_keeps_every_tool_and_the_choice_extras():
    body = dict(_forced_bodies()["anthropic_messages"], model="feiwa-exec",
                tool_choice={"type": "any", "disable_parallel_tool_use": True})
    out = _hook(body, "anthropic_messages")
    assert out["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert out["tools"] == A_TOOLS
    assert out["messages"][-1]["content"] == [{"type": "text", "text": NOTE_ANY}]


def test_messages_forced_named_tool_keeps_disable_parallel_tool_use():
    # LiteLLM's Anthropic->chat adapter does not translate it (adapters/transformation.py :688-704): inert, kept
    body = dict(_forced_bodies()["anthropic_messages"], model="feiwa-exec")
    body["tool_choice"] = {"type": "tool", "name": "Bash", "disable_parallel_tool_use": True}
    out = _hook(body, "anthropic_messages")
    assert out["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}


@pytest.mark.parametrize("choice", ({"type": "function", "function": {"name": "Bash"}},
                                    {"type": "function", "name": "Bash"}))
@pytest.mark.parametrize("call", ("acompletion", "completion", _CallType("acompletion")))
def test_chat_forced_named_function_becomes_auto_with_only_that_tool_and_a_note(choice, call):
    body = dict(_forced_bodies()["acompletion"], model="feiwa-exec", tool_choice=choice)
    out = _hook(body, call)
    assert out["tool_choice"] == "auto"
    assert out["tools"] == [C_TOOLS[1]]
    assert out["messages"] == [{"role": "user", "content": "run echo hi"}, {"role": "user", "content": NOTE_BASH}]


@pytest.mark.parametrize("model", NINFER_ROLES)
def test_chat_required_becomes_auto_keeps_every_tool(model):
    body = dict(_forced_bodies()["acompletion"], model=model, tool_choice="required")
    out = _hook(body, "acompletion")
    assert out["tool_choice"] == "auto" and out["tools"] == C_TOOLS
    assert out["messages"][-1] == {"role": "user", "content": NOTE_ANY}


@pytest.mark.parametrize("choice", ({"type": "function", "name": "shell_command"},
                                    {"type": "function", "function": {"name": "shell_command"}},
                                    {"type": "custom", "name": "shell_command"}))
def test_responses_forced_named_function_becomes_auto_with_only_that_tool_and_a_note(choice):
    body = dict(_forced_bodies()["aresponses"], model="feiwa-judge", tool_choice=choice)
    out = _hook(body, "aresponses")
    assert out["tool_choice"] == "auto"
    assert out["tools"] == [R_TOOLS[1]]
    assert out["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run echo hi"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": NOTE_SHELL}]}]


@pytest.mark.parametrize("choice", ("required", {"type": "required"}, {"type": "any"}, {"type": "tool"},
                                    {"type": "function"}, {"type": "custom"}))
def test_responses_nameless_forced_forms_become_auto(choice):
    # the forms the Responses bridge itself turns into "required" (transformation.py :209-268)
    body = dict(_forced_bodies()["aresponses"], model="feiwa-exec", tool_choice=choice,
                input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]}])
    out = _hook(body, "aresponses")
    assert out["tool_choice"] == "auto" and out["tools"] == R_TOOLS
    assert out["input"][-1]["content"] == [{"type": "input_text", "text": NOTE_ANY}]
    assert len(out["input"]) == 2


def test_the_note_never_lands_after_an_assistant_prefill_and_never_as_a_system_message():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Sure,"}]
    body = dict(_forced_bodies()["acompletion"], model="feiwa-exec", tool_choice="required", messages=msgs)
    out = _hook(body, "acompletion")
    assert [m["role"] for m in out["messages"]] == ["system", "user", "user", "assistant"]
    assert out["messages"][2]["content"] == NOTE_ANY
    assert [m["role"] for m in out["messages"]].count("system") == 1


def test_the_note_after_a_tool_result_keeps_the_call_and_its_result_together():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                                  "function": {"name": "Read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "file"}]
    body = dict(_forced_bodies()["acompletion"], model="feiwa-exec", messages=msgs)
    out = _hook(body, "acompletion")
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "tool", "user"]
    assert out["messages"][:3] == msgs


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("model", NINFER_ROLES)
def test_forced_tool_that_is_not_offered_is_left_for_the_backend_to_refuse(call, model):
    body = dict(_forced_bodies()[call], model=model)
    body["tool_choice"] = ({"type": "tool", "name": "Nope"} if call == "anthropic_messages"
                           else {"type": "function", "function": {"name": "Nope"}} if call == "acompletion"
                           else {"type": "function", "name": "Nope"})
    before = json.dumps(body)
    tools = body["tools"]
    out = _hook(body, call)
    assert out is body and json.dumps(out) == before and out["tools"] is tools


UNFORCED = {"anthropic_messages": ("auto", "required", "none", {"type": "auto"}, {"type": "none"},
                                   {"type": "required"}, {"type": "tool"}, {"type": "function"}, None),
            "acompletion": ("auto", "none", {"type": "auto"}, {"type": "any"}, {"type": "none"},
                            {"type": "required"}, {"type": "tool"}, {"type": "function"}, None),
            "aresponses": ("auto", "none", {"type": "auto"}, {"type": "none"}, None)}


@pytest.mark.parametrize("call,choice", [(c, x) for c, xs in UNFORCED.items() for x in xs])
@pytest.mark.parametrize("model", NINFER_ROLES)
def test_unforced_or_unknown_tool_choice_is_untouched(call, choice, model):
    body = dict(_forced_bodies()[call], model=model, tool_choice=choice)
    before = json.dumps(body)
    assert _hook(body, call) is body and json.dumps(body) == before


@pytest.mark.parametrize("call", CALLS)
def test_forced_tool_with_no_or_empty_tools_list_is_untouched(call):
    for tools in (None, []):
        body = dict(_forced_bodies()[call], model="feiwa-exec")
        body.pop("tools")
        if tools is not None:
            body["tools"] = tools
        before = json.dumps(body)
        assert json.dumps(_hook(body, call)) == before


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("model", OTHER_ROLES)
def test_fast_passes_every_forced_choice_through_unchanged(call, model):
    # fast: vLLM refuses every tool form but `none` (without its parser), no mapping fixes it, its 400 reaches the
    # client
    choices = {"anthropic_messages": ({"type": "tool", "name": "Bash"}, {"type": "any"}),
               "acompletion": ({"type": "function", "function": {"name": "Bash"}}, "required"),
               "aresponses": ({"type": "function", "name": "shell_command"}, "required")}[call]
    for choice in choices:
        body = dict(_forced_bodies()[call], model=model, tool_choice=choice, parallel_tool_calls=False)
        before = json.dumps(body)
        tools = body["tools"]
        out = _hook(body, call)
        assert out is body and json.dumps(out) == before and out["tools"] is tools


@pytest.mark.parametrize("call", ("acompletion", "aresponses"))
@pytest.mark.parametrize("model", NINFER_ROLES)
def test_parallel_tool_calls_false_is_dropped_on_ninfer_roles_only(call, model):
    body = dict(_forced_bodies()[call], model=model, tool_choice="auto", parallel_tool_calls=False)
    out = _hook(body, call)
    assert "parallel_tool_calls" not in out and out["tool_choice"] == "auto"
    assert W.normalize_report(dict(body, parallel_tool_calls=False), call) == ["parallel_tool_calls"]


@pytest.mark.parametrize("value", (True, None, 0, "false"))
def test_parallel_tool_calls_other_values_are_kept(value):
    body = dict(_forced_bodies()["acompletion"], model="feiwa-exec", tool_choice="auto", parallel_tool_calls=value)
    before = json.dumps(body)
    assert json.dumps(_hook(body, "acompletion")) == before


def test_codex_shape_on_exec_drops_parallel_false_and_keeps_auto():
    # Codex 0.144.6 sends parallel_tool_calls false + tool_choice auto on every turn (captured, verify rows J)
    body = {"model": "feiwa-exec", "stream": True, "store": False, "parallel_tool_calls": False, "tool_choice": "auto",
            "instructions": "You are Codex.", "tools": copy.deepcopy(R_TOOLS),
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]}]}
    assert W.normalize_report(body, "aresponses") == ["parallel_tool_calls"]
    assert body["tool_choice"] == "auto" and body["tools"] == R_TOOLS and len(body["input"]) == 1


@pytest.mark.parametrize("model", NOT_ROLES)
@pytest.mark.parametrize("call", CALLS)
def test_forced_tool_on_every_other_model_name_passes_through_byte_identical(model, call):
    body = dict(_forced_bodies()[call], model=model, parallel_tool_calls=False)
    before = json.dumps(body)
    tools = body["tools"]
    out = _hook(body, call)
    assert out is body and json.dumps(out) == before and out["tools"] is tools


def test_feiwa_300b_and_feiwa_plan_are_both_passed_through():
    for model in ("feiwa-300b", "feiwa-plan"):
        body = dict(_forced_bodies()["anthropic_messages"], model=model)
        before = json.dumps(body)
        assert json.dumps(_hook(body, "anthropic_messages")) == before


def test_count_tokens_with_a_forced_tool_is_untouched():
    body = dict(_forced_bodies()["anthropic_messages"], model="feiwa-exec")
    before = json.dumps(body)
    assert json.dumps(_hook(body, "anthropic_count_tokens")) == before


def test_both_fixes_apply_together_on_one_request():
    body = dict(_forced_bodies()["anthropic_messages"], model="feiwa-exec")
    body["messages"] = body["messages"] + [{"role": "system", "content": "# Environment"}]
    assert W.normalize_report(body, "anthropic_messages") == ["system messages", "forced tool_choice"]
    assert body["tool_choice"] == {"type": "auto"} and [t["name"] for t in body["tools"]] == ["Bash"]
    assert all(m["role"] != "system" for m in body["messages"])
    assert body["messages"][-1]["content"][0]["text"] == NOTE_BASH
    assert body["messages"][-2]["content"][0]["text"].startswith(NOTE_SYS)


def test_all_three_fixes_on_one_chat_request_leave_one_leading_system_message():
    body = {"model": "feiwa-judge", "parallel_tool_calls": False, "tools": copy.deepcopy(C_TOOLS),
            "tool_choice": {"type": "function", "function": {"name": "Bash"}},
            "messages": [{"role": "system", "content": "a"}, {"role": "developer", "content": "b"},
                         {"role": "user", "content": "q"}, {"role": "system", "content": "late"}]}
    assert W.normalize_report(body, "acompletion") == ["system messages", "parallel_tool_calls", "forced tool_choice"]
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "user", "user"] and roles.count("system") == 1
    assert body["messages"][-1]["content"] == NOTE_BASH and body["tool_choice"] == "auto"


def test_the_tool_fix_fails_open_too(monkeypatch):
    body = dict(_forced_bodies()["acompletion"], model="feiwa-exec")
    before = json.dumps(body)

    def boom(data, kind):
        raise RuntimeError("simulated")

    monkeypatch.setattr(W, "map_forced_tool_choice", boom)
    assert _hook(body, "acompletion") is body and json.dumps(body) == before


# -------------------------------------------------------------------------------------------- the hook object


def test_hook_fails_open_and_returns_the_request_unchanged(monkeypatch):
    body = dict(_bodies_with_late_system()["acompletion"], model="feiwa-exec")
    before = json.dumps(body)

    def boom(data):
        raise RuntimeError("simulated")

    monkeypatch.setattr(W, "normalize_chat", boom)
    assert _hook(body, "acompletion") is body and json.dumps(body) == before


def test_hook_returns_the_same_dict_it_was_given_on_a_role_name():
    body = dict(_bodies_with_late_system()["acompletion"], model="feiwa-exec")
    assert _hook(body, "acompletion") is body


def test_normalised_requests_never_keep_a_system_message_after_position_0():
    for call, body in _bodies_with_late_system().items():
        for model in ROLES:
            out = _hook(copy.deepcopy(dict(body, model=model)), call)
            items = out.get("messages", out.get("input"))
            assert all(i.get("role") not in ("system", "developer") for i in items[1:]), (call, model)
            if call != "acompletion":
                assert all(i.get("role") not in ("system", "developer") for i in items), (call, model)


# ---------------------------------------------------------------------------------------------------- wiring


def test_config_registers_the_hook_as_a_litellm_callback():
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    assert cfg["litellm_settings"].get("callbacks") == ["w5_client_compat.handler"]
    for key in ("success_callback", "failure_callback"):
        assert "w5_client_compat.handler" not in (cfg["litellm_settings"].get(key) or [])


def test_the_hook_module_exposes_the_handler_the_config_names():
    assert hasattr(W, "handler") and hasattr(W.handler, "async_pre_call_hook")



from types import SimpleNamespace as NS  # noqa: E402

BL42_CAPTURE = BOX2_DIR.parent / "box2" / "tests" / "fixtures" / "w5" / "bl42" / "capture"


def _tc(index, name=None, arguments="", id_=None):
    return NS(index=index, id=id_, type="function" if name else None, function=NS(name=name, arguments=arguments))


def _chunk(tool_calls, role=None, content=None, finish=None, usage=None, n_choices=1):
    delta = NS(role=role, content=content, tool_calls=tool_calls, reasoning_content=None, thinking_blocks=None,
               function_call=None)
    return NS(id="chatcmpl-x", model="primary", usage=usage,
              choices=[NS(index=0, finish_reason=finish, delta=copy.deepcopy(delta)) for _ in range(n_choices)])


def _delta(**kw):
    return NS(content=None, reasoning_content=None, thinking_blocks=None, function_call=None, **kw)


def _clear_usage(chunk):
    chunk.usage = None


def _ninfer_two_calls(usage=None):
    return _chunk([_tc(0, "Read", '{"file_path":"/proj/README.md"}', "call_a"),
                   _tc(1, "Bash", '{"command":"git status --short"}', "call_b")], usage=usage)


def test_split_turns_a_two_call_chunk_into_one_chunk_per_call_in_order():
    pieces = W.split_tool_call_chunk(_ninfer_two_calls(), _delta, clear_usage=_clear_usage)
    assert len(pieces) == 2
    got = [(p.choices[0].delta.tool_calls[0].id, p.choices[0].delta.tool_calls[0].function.name,
            p.choices[0].delta.tool_calls[0].function.arguments, len(p.choices[0].delta.tool_calls)) for p in pieces]
    assert got == [("call_a", "Read", '{"file_path":"/proj/README.md"}', 1),
                   ("call_b", "Bash", '{"command":"git status --short"}', 1)]
    assert all(json.loads(p.choices[0].delta.tool_calls[0].function.arguments) for p in pieces)
    assert all(p.id == "chatcmpl-x" and p.choices[0].finish_reason is None for p in pieces)


def test_split_keeps_role_on_the_first_piece_and_usage_on_the_last_only():
    src = _ninfer_two_calls(usage={"completion_tokens": 9})
    src.choices[0].delta.role = "assistant"
    pieces = W.split_tool_call_chunk(src, _delta, clear_usage=_clear_usage)
    assert [p.choices[0].delta.role for p in pieces] == ["assistant", None]
    assert [p.usage for p in pieces] == [None, {"completion_tokens": 9}]
    assert src.usage == {"completion_tokens": 9} and len(src.choices[0].delta.tool_calls) == 2  # source untouched


def test_split_three_reads_like_pilot_attempt_1():
    src = _chunk([_tc(i, "Read", json.dumps({"file_path": f"/p/{i}"}), f"c{i}") for i in range(3)])
    pieces = W.split_tool_call_chunk(src, _delta)
    assert [p.choices[0].delta.tool_calls[0].index for p in pieces] == [0, 1, 2]


@pytest.mark.parametrize("chunk", [
    _chunk([_tc(0, "Read", '{"file_path":"/a"}', "c0")]),                              # one call: the common case
    _chunk([_tc(0, None, '"/a"}'), _tc(1, None, '{"x":1}')]),                           # continuations only
    _chunk([_tc(0, "Read", "", "c0"), _tc(0, None, '{"file_path":"/a"}')]),             # one call, head + args
    _chunk([_tc(0, "Read", "{}", "c0"), _tc(1, "Bash", "{}", "c1")], content="hi"),    # text beside: not ours
    _chunk([_tc(0, "Read", "{}", "c0"), _tc(1, "Bash", "{}", "c1")], finish="tool_calls"),
    _chunk([_tc(0, "Read", "{}", "c0"), _tc(1, "Bash", "{}", "c1")], n_choices=2),      # multi-choice
    _chunk(None),
    _chunk([]),
    NS(choices=[]),
    NS(),
])
def test_split_leaves_every_other_chunk_as_the_same_object(chunk):
    assert W.split_tool_call_chunk(chunk, _delta) == [chunk] and W.split_tool_call_chunk(chunk, _delta)[0] is chunk


def test_split_on_the_captured_ninfer_bytes_gives_one_parsable_call_per_piece():
    """The real bytes from box1:8000 (capture_bl42.py): every multi-call chunk splits into pieces that each carry
    exactly one call, whose arguments parse, in the backend's order."""
    files = sorted(BL42_CAPTURE.glob("*_stream.sse.bin"))
    assert files, BL42_CAPTURE
    for f in files:
        sent, got = [], []
        for ev in f.read_bytes().split(b"\n\n"):
            s = ev.strip()
            if not s.startswith(b"data:") or s == b"data: [DONE]":
                continue
            obj = json.loads(s[5:])
            ch = obj["choices"][0] if obj.get("choices") else None
            tcs = (ch or {}).get("delta", {}).get("tool_calls")
            if not tcs:
                continue
            sent += [t["function"]["name"] for t in tcs]
            chunk = _chunk([_tc(t["index"], t["function"]["name"], t["function"]["arguments"], t["id"]) for t in tcs])
            for p in W.split_tool_call_chunk(chunk, _delta):
                (tc,) = p.choices[0].delta.tool_calls
                json.loads(tc.function.arguments)
                got.append(tc.function.name)
        assert len(sent) >= 2 and got == sent, f.name


def _fake_splitter():
    class FakeSplitter:
        @staticmethod
        def _split_by_payload_kind(chunk):
            return (chunk,)

        @staticmethod
        def _clear_usage(chunk):
            chunk.usage = None

    return FakeSplitter


def test_install_wraps_the_adapter_splitter_and_is_idempotent(monkeypatch):
    monkeypatch.delenv(W.SPLIT_ENV, raising=False)
    cls = _fake_splitter()
    assert W.install_stream_tool_call_split(cls, _delta) == "installed"
    assert W.install_stream_tool_call_split(cls, _delta) == "already"
    out = cls()._split_by_payload_kind(_ninfer_two_calls(usage={"t": 1}))  # called on an instance, as the adapter does
    assert isinstance(out, tuple) and [p.choices[0].delta.tool_calls[0].function.name for p in out] == ["Read", "Bash"]
    assert [p.usage for p in out] == [None, {"t": 1}]
    one = _chunk([_tc(0, "Read", "{}", "c0")])
    assert cls._split_by_payload_kind(one) == (one,)


@pytest.mark.parametrize("value", ["0", "false", "OFF", "no"])
def test_install_kill_switch(monkeypatch, value):
    monkeypatch.setenv(W.SPLIT_ENV, value)
    cls = _fake_splitter()
    original = cls.__dict__["_split_by_payload_kind"]
    assert W.install_stream_tool_call_split(cls, _delta) == "disabled"
    assert cls.__dict__["_split_by_payload_kind"] is original


def test_install_fails_open_on_an_unexpected_adapter_layout(monkeypatch):
    monkeypatch.delenv(W.SPLIT_ENV, raising=False)

    class Other:
        pass

    assert W.install_stream_tool_call_split(Other, _delta) == "failed"
    assert not hasattr(Other, "_split_by_payload_kind")


def test_a_split_error_leaves_the_chunk_as_the_adapter_made_it(monkeypatch):
    monkeypatch.delenv(W.SPLIT_ENV, raising=False)
    cls = _fake_splitter()
    assert W.install_stream_tool_call_split(cls, _delta) == "installed"

    def boom(*a, **k):
        raise RuntimeError("simulated")

    monkeypatch.setattr(W, "split_tool_call_chunk", boom)
    src = _ninfer_two_calls()
    assert cls._split_by_payload_kind(src) == (src,)


def test_loading_the_module_off_the_gateway_image_patches_nothing():
    # the host has no litellm: the install reports it and the pre-call hook is unaffected
    assert W.STREAM_TOOL_CALL_SPLIT in ("unavailable", "installed", "already", "disabled")
    if importlib.util.find_spec("litellm") is None:
        assert W.STREAM_TOOL_CALL_SPLIT == "unavailable"



OUT_FIELD = {"acompletion": "max_tokens", "anthropic_messages": "max_tokens", "aresponses": "max_output_tokens"}


def _cap_body(call, model, **fields):
    body = {"acompletion": {"messages": [{"role": "user", "content": "plan"}], "stream": True},
            "anthropic_messages": {"messages": [{"role": "user", "content": "plan"}], "stream": True},
            "aresponses": {"input": "plan", "stream": True, "store": False}}[call]
    return dict(copy.deepcopy(body), model=model, **fields)


def test_the_300b_output_clamp_and_the_planner_fallback_are_gone():
    for name in ("clamp_output_tokens", "output_cap", "OUTPUT_CAP_ENV", "OUTPUT_CAP_DEFAULT", "OUTPUT_CAP_MODELS",
                 "OUTPUT_CAP_FILL", "install_planner_outage_fallback", "planner_fallback_authorized",
                 "PLANNER_OUTAGE_FALLBACK"):
        assert not hasattr(W, name), name
    text = HOOK_FILE.read_text(encoding="utf-8")
    assert "W5_PLANNER_OUTPUT_CAP" not in text and "async_function_with_fallbacks_common_utils" not in text


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("model", ("feiwa-plan", "feiwa-300b", "feiwa-exec", "feiwa-judge", "feiwa-plan-q",
                                   "feiwa-fast", "primary", "feiwa", "feiwa-judge-b3"))
def test_no_name_has_its_output_field_changed(call, model, monkeypatch):
    monkeypatch.setenv("W5_PLANNER_OUTPUT_CAP", "4096")  # the retired switch, set: inert
    for fields in ({OUT_FIELD[call]: 16384}, {OUT_FIELD[call]: 32000}, {}):
        body = _cap_body(call, model, **fields)
        before = json.dumps(body)
        assert W.normalize_report(body, call) == []
        assert json.dumps(body) == before


# ---------------------------------- a tool call written as text (class tool-call-emitted-as-text-ends-the-subagent)

A7_HITS = json.loads((BOX2_DIR.parent / "box2" / "tests" / "fixtures" / "w5" / "text-tool-call" /
                      "a7_text_tool_calls.json").read_text(encoding="utf-8"))["hits"]
REVIEWER_TOOLS = [{"name": n, "input_schema": s} for n, s in A7_HITS[0]["schemas"].items()]
EDIT_SCHEMA = {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"},
                                                "new_string": {"type": "string"},
                                                "replace_all": {"type": "boolean", "default": False}},
               "required": ["file_path", "old_string", "new_string"]}
BASH_CALL = ("<tool_call>\n<function=Bash>\n<parameter=command>\npython -m pytest -q\n</parameter>\n"
             "<parameter=timeout>\n120000\n</parameter>\n</function>\n</tool_call>")
BASH_SCHEMA = {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}
A7_PROJ_PREFIX = "C:" + "\\" + "\\".join(["work", "invoicing", "night-01"]) + "\\"


def test_the_fixture_is_the_four_a7_hits_and_none_was_cut():
    assert [(h["run"], h["line"]) for h in A7_HITS] == [("invoicing-P-1", 191), ("invoicing-P-1", 201),
                                                         ("invoicing-Q-1", 161), ("invoicing-Q-1", 177)]
    for h in A7_HITS:
        assert h["model"] == "feiwa-judge" and h["stop_reason"] == "end_turn" and h["output_tokens"] < 4096
        assert h["offered"] == ["Read", "Grep", "Glob", "Bash"] and "<tool_call>" in h["text"]


@pytest.mark.parametrize("hit", A7_HITS, ids=lambda h: "%s-%s" % (h["run"][-3:], h["line"]))
def test_every_a7_hit_parses_to_its_one_call_in_mode_all_and_none_in_mode_offered(hit):
    text = hit["text"]
    at = text.find("<tool_call>")
    (call,) = W.parse_text_tool_calls(text[at:], REVIEWER_TOOLS, "all")
    assert call["name"] in ("Write", "Edit")
    args = json.loads(call["arguments"])
    assert args["file_path"].startswith(A7_PROJ_PREFIX)
    assert all(isinstance(v, str) for v in args.values())  # an un-offered tool: values stay strings
    assert W.parse_text_tool_calls(text[at:], REVIEWER_TOOLS, "offered") is None


def test_the_edit_call_reads_value_for_value():
    text = A7_HITS[1]["text"]
    (call,) = W.parse_text_tool_calls(text, REVIEWER_TOOLS, "all")
    args = json.loads(call["arguments"])
    assert list(args) == ["replace_all", "file_path", "old_string", "new_string"]
    assert args["replace_all"] == "false"
    assert args["old_string"] == "import datetime as dt\nfrom decimal import Decimal"
    assert args["new_string"] == ("import datetime as dt\nimport sys\nfrom pathlib import Path\n\n"
                                  "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\nfrom decimal import "
                                  "Decimal")
    # offered with its schema, the boolean is typed
    (typed,) = W.parse_text_tool_calls(text, [{"name": "Edit", "input_schema": EDIT_SCHEMA}], "offered")
    assert json.loads(typed["arguments"])["replace_all"] is False


def test_an_offered_tool_is_typed_by_its_schema_in_both_tool_shapes():
    for tools in ([{"name": "Bash", "input_schema": BASH_SCHEMA}],
                  [{"type": "function", "function": {"name": "Bash", "parameters": BASH_SCHEMA}}]):
        (call,) = W.parse_text_tool_calls(BASH_CALL, tools, "offered")
        assert call["name"] == "Bash" and json.loads(call["arguments"]) == {"command": "python -m pytest -q",
                                                                             "timeout": 120000}


def test_two_calls_and_a_call_without_parameters():
    calls = W.parse_text_tool_calls(BASH_CALL + "\n\n" + "<tool_call>\n<function=Glob>\n</function>\n</tool_call>\n",
                                    REVIEWER_TOOLS, "all")
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [
        ("Bash", {"command": "python -m pytest -q", "timeout": 120000}), ("Glob", {})]  # Bash offered: typed


@pytest.mark.parametrize("text", [
    BASH_CALL + "\nDone, the tests pass.",                                       # prose after the call: not ours
    BASH_CALL.replace("</tool_call>", ""),                                       # not closed
    BASH_CALL.replace("\n</parameter>\n<parameter=timeout>", "\n<parameter=timeout>"),  # a parameter left open
    BASH_CALL.replace("timeout", "command"),                                     # the same parameter twice
    BASH_CALL.replace("<function=Bash>", "<function=Ba sh>"),                    # not a tool name
    BASH_CALL.replace("<function=Bash>", "<function=>"),
    BASH_CALL.replace("pytest -q", "pytest -q\n</parameter>\nstray"),           # a value holding the closing tag
    BASH_CALL.replace("<parameter=command>", "stray <parameter=command>"),      # text between the tags
    "Let me run it.\n" + BASH_CALL,                                              # must start at the call (caller cuts)
    '{"name": "Bash", "arguments": {"command": "ls"}}',                          # JSON, not the template's format
    "", None, 42,
])
def test_anything_but_complete_calls_parses_to_none(text):
    assert W.parse_text_tool_calls(text, REVIEWER_TOOLS, "all") is None


@pytest.mark.parametrize("raw,prop,want", [
    ("12", {"type": "integer"}, 12), ("1.5", {"type": "integer"}, "1.5"), ("1.5", {"type": "number"}, 1.5),
    ("7", {"type": "number"}, 7), ("x", {"type": "number"}, "x"), ("True", {"type": "boolean"}, True),
    ("yes", {"type": "boolean"}, "yes"), ('{"a": 1}', {"type": "object"}, {"a": 1}), ("[1]", {"type": "object"}, "[1]"),
    ("[1, 2]", {"type": "array"}, [1, 2]), ("12", {"type": "string"}, "12"), ("12", {"type": ["integer", "null"]}, 12),
    ("  keep  ", None, "  keep  "), ("12", {}, "12"),
])
def test_values_are_typed_only_when_they_are_exactly_that_type(raw, prop, want):
    assert W._typed(raw, prop) == want


# ---- the stream wrap (stand-in chunks, the shape LiteLLM's ModelResponseStream has)


def _cchunk(content=None, finish=None, reasoning=None, tool_calls=None, role=None, usage=None):
    return NS(id="chatcmpl-t", usage=usage, choices=[NS(index=0, finish_reason=finish, delta=NS(
        role=role, content=content, reasoning_content=reasoning, thinking_blocks=None, function_call=None,
        tool_calls=tool_calls))])


def _mk_delta(**kw):
    return NS(**dict(dict(role=None, content=None, reasoning_content=None, thinking_blocks=None, function_call=None,
                          tool_calls=None), **kw))


def _pieces(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


def _run_stream(chunks, tools=REVIEWER_TOOLS, mode="all"):
    ids = iter("call_%02d" % i for i in range(100))
    s = W.TextToolCallStream(iter(chunks), tools, mode, _mk_delta, make_id=lambda: next(ids))
    return list(s), s


def _read(out):
    text = "".join(c.choices[0].delta.content or "" for c in out if c.choices)
    calls = [(tc["function"]["name"], tc["function"]["arguments"], tc["id"]) for c in out if c.choices
             for tc in (c.choices[0].delta.tool_calls or []) if isinstance(tc, dict)]
    finishes = [c.choices[0].finish_reason for c in out if c.choices and c.choices[0].finish_reason]
    return text, calls, finishes


@pytest.mark.parametrize("size", (1, 3, 7, 64, 100000))
@pytest.mark.parametrize("hit", A7_HITS, ids=lambda h: "%s-%s" % (h["run"][-3:], h["line"]))
def test_a_streamed_a7_hit_reaches_the_adapter_as_its_tool_call(hit, size):
    text = hit["text"]
    at = text.find("<tool_call>")
    chunks = ([_cchunk(role="assistant", reasoning="I'll write the probe file.")]
              + [_cchunk(content=p) for p in _pieces(text, size)]
              + [_cchunk(finish="stop", usage={"completion_tokens": hit["output_tokens"]})])
    out, s = _run_stream(chunks)
    got_text, calls, finishes = _read(out)
    assert got_text == text[:at]  # the prose before the call stays text, byte for byte; the others have none
    assert "<tool_" not in got_text and len(calls) == 1 and calls[0][0] in ("Write", "Edit")
    assert calls[0][1] == W.parse_text_tool_calls(text[at:], REVIEWER_TOOLS, "all")[0]["arguments"]
    assert finishes == ["tool_calls"] and out[-1].usage == {"completion_tokens": hit["output_tokens"]}
    assert all(c.usage is None for c in out[1:-1])
    assert out[0] is chunks[0]  # reasoning passes as the very same chunk
    assert s.recovered and s.recovered[0]["name"] == calls[0][0]


def test_an_offered_streamed_call_comes_out_typed_with_a_fresh_id():
    out, _ = _run_stream([_cchunk(content=p) for p in _pieces(BASH_CALL, 5)] + [_cchunk(finish="stop")],
                         tools=[{"name": "Bash", "input_schema": BASH_SCHEMA}], mode="offered")
    _, calls, finishes = _read(out)
    assert calls == [("Bash", json.dumps({"command": "python -m pytest -q", "timeout": 120000}), "call_00")]
    assert finishes == ["tool_calls"]


@pytest.mark.parametrize("finish", ("length", "content_filter"))
def test_a_call_that_did_not_finish_stop_is_released_as_the_text_it_was(finish):
    text = "Running it.\n" + BASH_CALL
    chunks = [_cchunk(content=p) for p in _pieces(text, 4)] + [_cchunk(finish=finish)]
    out, s = _run_stream(chunks)
    got_text, calls, finishes = _read(out)
    assert got_text == text and calls == [] and finishes == [finish] and not s.recovered


@pytest.mark.parametrize("text", [
    "Plain answer, no markup.", "a < b and b <tool but not a call", "ends in a partial <tool_",
    "x " + BASH_CALL + " and then prose", "Quoting the format: <tool_call> is how calls look.",
    BASH_CALL.replace("</tool_call>", ""),
])
@pytest.mark.parametrize("size", (1, 4, 1000))
def test_every_other_text_reaches_the_adapter_unchanged(text, size):
    chunks = [_cchunk(content=p) for p in _pieces(text, size)] + [_cchunk(finish="stop")]
    out, s = _run_stream(chunks)
    got_text, calls, finishes = _read(out)
    assert got_text == text and calls == [] and finishes == ["stop"] and not s.recovered


def test_text_with_no_possible_call_start_passes_as_the_same_chunk_objects():
    chunks = [_cchunk(content="Hello "), _cchunk(content="world."), _cchunk(finish="stop")]
    out, _ = _run_stream(chunks)
    assert out[0] is chunks[0] and out[1] is chunks[1] and len(out) == 3


def test_a_structured_call_in_the_same_answer_means_no_recovery():
    tc = [_tc(0, "Read", '{"file_path":"/a"}', "c0")]
    chunks = ([_cchunk(content=p) for p in _pieces(BASH_CALL, 6)] + [_cchunk(tool_calls=tc)]
              + [_cchunk(finish="tool_calls")])
    out, s = _run_stream(chunks)
    got_text, _, finishes = _read(out)
    assert got_text == BASH_CALL and finishes == ["tool_calls"] and not s.recovered
    assert any(c is chunks[-2] for c in out)  # the structured call passes as it came


def test_mode_offered_with_no_tools_converts_nothing():
    out, s = _run_stream([_cchunk(content=BASH_CALL), _cchunk(finish="stop")], tools=None, mode="offered")
    assert _read(out)[0] == BASH_CALL and not s.recovered


def test_a_stream_that_ends_without_a_finish_chunk_releases_what_it_held():
    out, _ = _run_stream([_cchunk(content="Hi <tool_"), _cchunk(content="call>\n<function=Bash>")])
    assert _read(out)[0] == "Hi <tool_call>\n<function=Bash>"


def test_the_finish_chunk_may_carry_the_last_text():
    text = A7_HITS[1]["text"]
    out, _ = _run_stream([_cchunk(content=text[:50]), _cchunk(content=text[50:], finish="stop")])
    _, calls, finishes = _read(out)
    assert [c[0] for c in calls] == ["Edit"] and finishes == ["tool_calls"]


def test_the_async_iteration_gives_the_same_pieces():
    text = A7_HITS[3]["text"]

    async def agen():
        for c in [_cchunk(content=p) for p in _pieces(text, 9)] + [_cchunk(finish="stop")]:
            yield c

    async def collect():
        s = W.TextToolCallStream(agen(), REVIEWER_TOOLS, "all", _mk_delta, make_id=lambda: "call_x")
        return [c async for c in s]

    got_text, calls, finishes = _read(asyncio.run(collect()))
    assert got_text.startswith("The scratch file wasn't actually persisted.") and [c[0] for c in calls] == ["Write"]
    assert finishes == ["tool_calls"]


def test_a_recovery_error_passes_the_rest_of_the_stream_through(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated")

    monkeypatch.setattr(W, "parse_text_tool_calls", boom)
    text = "Run.\n" + BASH_CALL
    out, _ = _run_stream([_cchunk(content=p) for p in _pieces(text, 8)] + [_cchunk(finish="stop")])
    got_text, calls, finishes = _read(out)
    assert got_text == text and calls == [] and finishes == ["stop"]


# ---- the non-streamed form


def _response(content, finish="stop", tool_calls=None):
    return NS(choices=[NS(index=0, finish_reason=finish, message=NS(role="assistant", content=content,
                                                                    tool_calls=tool_calls))])


def _mk_call(call_id, name, arguments):
    return NS(id=call_id, type="function", function=NS(name=name, arguments=arguments))


def test_a_non_streamed_hit_becomes_tool_calls_with_its_prose_kept():
    hit = A7_HITS[3]
    resp = _response(hit["text"])
    calls = W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "all", _mk_call, make_id=lambda: "call_n")
    ch = resp.choices[0]
    assert [c["name"] for c in calls] == ["Write"] and ch.finish_reason == "tool_calls"
    assert ch.message.content == hit["text"][:hit["text"].find("<tool_call>")]
    assert ch.message.tool_calls[0].function.name == "Write" and ch.message.tool_calls[0].id == "call_n"
    bare = _response(A7_HITS[1]["text"])
    W.recover_text_tool_calls_response(bare, REVIEWER_TOOLS, "all", _mk_call)
    assert bare.choices[0].message.content is None and bare.choices[0].message.tool_calls[0].function.name == "Edit"


@pytest.mark.parametrize("resp", [
    _response(BASH_CALL, finish="length"), _response("no call here"), _response(None),
    _response(BASH_CALL, tool_calls=[_mk_call("c", "Read", "{}")]), _response(BASH_CALL + " trailing"),
    NS(choices=[]), NS(),
])
def test_a_non_streamed_answer_that_is_not_one_is_untouched(resp):
    before = repr(resp)
    assert W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "all", _mk_call) == []
    assert repr(resp) == before


def test_mode_offered_leaves_an_unoffered_non_streamed_call_alone():
    resp = _response(A7_HITS[0]["text"])
    assert W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "offered", _mk_call) == []



MEDIA_DESCRIBE = "mcp__feiwa_media__feiwa_media-media_describe"           # 42 chars, a legal call name
MEDIA_PROPS = {"data_b64": {"type": "string"}, "mime": {"type": "string"},
               "fleet_url": {"type": "string"}, "question": {"type": "string"}}
MEDIA_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["question"], "properties": MEDIA_PROPS}
MEDIA_TOOLS = [{"name": MEDIA_DESCRIBE, "input_schema": MEDIA_SCHEMA}]
# assets/fixture.png is 1111 bytes; base64 of 1111 bytes is exactly 1484 chars, one line, [A-Za-z0-9+/=] (no '<' or '>')
FIXTURE_B64 = base64.b64encode(bytes((i * 7) % 256 for i in range(1111))).decode("ascii")
MEDIA_CALL = ("<tool_call>\n<function=%s>\n<parameter=question>\nWhat text or code is visible in this image?\n"
              "</parameter>\n<parameter=data_b64>\n%s\n</parameter>\n<parameter=mime>\nimage/png\n</parameter>\n"
              "</function>\n</tool_call>") % (MEDIA_DESCRIBE, FIXTURE_B64)


def test_the_media_describe_written_as_text_with_a_large_data_b64_is_recovered_non_streamed():
    assert len(FIXTURE_B64) == 1484 and "\n" not in FIXTURE_B64
    assert W._TOOL_NAME_RE.match(MEDIA_DESCRIBE)
    resp = _response("Alt text below.\n" + MEDIA_CALL)        # prose before the call, then the complete call
    calls = W.recover_text_tool_calls_response(resp, MEDIA_TOOLS, "all", _mk_call, make_id=lambda: "call_media")
    ch = resp.choices[0]
    assert [c["name"] for c in calls] == [MEDIA_DESCRIBE] and ch.finish_reason == "tool_calls"
    assert ch.message.content == "Alt text below.\n"
    args = json.loads(ch.message.tool_calls[0].function.arguments)
    assert args["data_b64"] == FIXTURE_B64 and args["mime"] == "image/png"   # the base64 survives byte for byte
    assert args["question"] == "What text or code is visible in this image?"


@pytest.mark.parametrize("size", (1, 3, 64, 100000))
def test_the_media_describe_streamed_with_a_large_data_b64_reaches_the_adapter_as_a_tool_call(size):
    chunks = [_cchunk(content=p) for p in _pieces(MEDIA_CALL, size)] + [_cchunk(finish="stop",
                                                                               usage={"completion_tokens": 512})]
    out, s = _run_stream(chunks, tools=MEDIA_TOOLS, mode="all")
    got_text, calls, finishes = _read(out)
    assert got_text == "" and len(calls) == 1 and calls[0][0] == MEDIA_DESCRIBE
    assert json.loads(calls[0][1])["data_b64"] == FIXTURE_B64 and json.loads(calls[0][1])["mime"] == "image/png"
    assert finishes == ["tool_calls"] and out[-1].usage == {"completion_tokens": 512}
    assert s.recovered and s.recovered[0]["name"] == MEDIA_DESCRIBE


@pytest.mark.parametrize("finish", ("length", "content_filter"))
def test_the_media_describe_that_hit_the_output_cap_stays_the_text_it_was(finish):
    """The recorded failure: the large base64 is the model's own output, so an output-cap `length` finish (not
    `stop`) leaves the call as text. The recovery is stop-only; changing that would break the A7 / NInfer pins, which
    is why the scenario keeps the planted image small rather than widening the hook."""
    resp = _response(MEDIA_CALL, finish=finish)
    before = repr(resp)
    assert W.recover_text_tool_calls_response(resp, MEDIA_TOOLS, "all", _mk_call) == [] and repr(resp) == before
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(MEDIA_CALL, 8)] + [_cchunk(finish=finish)],
                         tools=MEDIA_TOOLS, mode="all")
    assert _read(out) == (MEDIA_CALL, [], [finish]) and not s.recovered


def test_the_media_describe_truncated_before_its_closing_tags_stays_text():
    cut = MEDIA_CALL[: MEDIA_CALL.find(FIXTURE_B64) + len(FIXTURE_B64) // 2]   # cut inside the base64, no closing tags
    resp = _response(cut, finish="length")
    assert W.recover_text_tool_calls_response(resp, MEDIA_TOOLS, "all", _mk_call) == []
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(cut, 8)] + [_cchunk(finish="length")],
                         tools=MEDIA_TOOLS, mode="all")
    assert _read(out) == (cut, [], ["length"]) and not s.recovered



GREP_CALL = ("<tool_call>\n<function=Grep>\n<parameter=pattern>\ndef total\n</parameter>\n<parameter=-n>\ntrue\n"
             "</parameter>\n</function>\n</tool_call>")
WRITE_CALL = ("<tool_call>\n<function=Write>\n<parameter=file_path>\n/tmp/probe.py\n</parameter>\n"
              "<parameter=content>\nprint(1)\n</parameter>\n</function>\n</tool_call>")
# shape (1): offered Bash, un-offered Write, offered Grep, prose before the first block (NInfer keeps that prose)
MIXED_TEXT = "Checking both.\n" + BASH_CALL + "\n" + WRITE_CALL + "\n\n" + GREP_CALL + "\n"
MIXED_WANT = [("Bash", {"command": "python -m pytest -q", "timeout": 120000}),           # offered: typed
              ("Write", {"file_path": "/tmp/probe.py", "content": "print(1)"}),           # un-offered: strings
              ("Grep", {"pattern": "def total", "-n": True})]                             # offered: typed
# shape (2): complete blocks, then prose (TrailingContent)
TRAILING_TEXTS = [BASH_CALL + "\n" + WRITE_CALL + "\nI will wait for the results.",
                  BASH_CALL + "\n<tool_response>\n3 passed\n</tool_response>"]
# shape (3): a cut block (no closing tags) and malformed blocks (MalformedStructure)
CUT_TEXT = "Checking.\n" + BASH_CALL + "\n" + WRITE_CALL[:WRITE_CALL.find("print(1)") + 5]   # cut inside a value
MALFORMED_TEXTS = [BASH_CALL + "\n" + WRITE_CALL.replace("/tmp/probe.py\n</parameter>", "/tmp/probe.py"),  # </parameter>
                   BASH_CALL + "\n" + WRITE_CALL.replace("</function>\n", ""),                             # </function>
                   BASH_CALL + "\n" + WRITE_CALL.replace("\n</tool_call>", ""),                            # </tool_call>
                   '<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>']          # JSON body


def _names_args(calls):
    return [(name, json.loads(args)) for name, args, _id in calls]


@pytest.mark.parametrize("size", (1, 5, 100000))
def test_shape1_several_mixed_blocks_streamed_become_one_tool_use_each_in_mode_all(size):
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(MIXED_TEXT, size)] + [_cchunk(finish="stop")])
    got_text, calls, finishes = _read(out)
    assert got_text == "Checking both.\n" and finishes == ["tool_calls"]
    assert _names_args(calls) == MIXED_WANT and [c[2] for c in calls] == ["call_00", "call_01", "call_02"]
    idx = [tc["index"] for c in out if c.choices for tc in (c.choices[0].delta.tool_calls or [])]
    assert idx == [0, 1, 2] and [c["name"] for c in s.recovered] == ["Bash", "Write", "Grep"]


def test_shape1_several_mixed_blocks_non_streamed_become_tool_calls_in_mode_all():
    resp = _response(MIXED_TEXT)
    ids = iter(["c0", "c1", "c2"])
    calls = W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "all", _mk_call, make_id=lambda: next(ids))
    ch = resp.choices[0]
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == MIXED_WANT
    assert ch.finish_reason == "tool_calls" and ch.message.content == "Checking both.\n"
    assert [(t.id, t.function.name) for t in ch.message.tool_calls] == [("c0", "Bash"), ("c1", "Write"), ("c2", "Grep")]


def test_shape1_mode_offered_leaves_the_whole_mixed_answer_as_text_offered_calls_included():
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(MIXED_TEXT, 6)] + [_cchunk(finish="stop")],
                         mode="offered")
    assert _read(out) == (MIXED_TEXT, [], ["stop"]) and not s.recovered
    resp = _response(MIXED_TEXT)
    assert W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "offered", _mk_call) == []
    assert resp.choices[0].message.content == MIXED_TEXT and resp.choices[0].finish_reason == "stop"


@pytest.mark.parametrize("text", TRAILING_TEXTS, ids=("prose", "invented-tool-response"))
@pytest.mark.parametrize("size", (1, 7, 100000))
def test_shape2_blocks_then_trailing_prose_stream_through_as_text(text, size):
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(text, size)] + [_cchunk(finish="stop")])
    assert _read(out) == (text, [], ["stop"]) and not s.recovered


@pytest.mark.parametrize("text", TRAILING_TEXTS, ids=("prose", "invented-tool-response"))
def test_shape2_blocks_then_trailing_prose_non_streamed_is_untouched(text):
    resp = _response(text)
    before = repr(resp)
    assert W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "all", _mk_call) == [] and repr(resp) == before


@pytest.mark.parametrize("finish", ("length", "stop"))
@pytest.mark.parametrize("size", (1, 9, 100000))
def test_shape3_a_cut_last_block_streams_through_as_text_with_its_finish(finish, size):
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(CUT_TEXT, size)] + [_cchunk(finish=finish)])
    assert _read(out) == (CUT_TEXT, [], [finish]) and not s.recovered


def test_shape3_a_cut_stream_with_no_finish_chunk_releases_the_text():
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(CUT_TEXT, 11)])
    assert _read(out) == (CUT_TEXT, [], []) and not s.recovered


@pytest.mark.parametrize("finish", ("length", "stop"))
def test_shape3_a_cut_last_block_non_streamed_is_untouched(finish):
    resp = _response(CUT_TEXT, finish=finish)
    before = repr(resp)
    assert W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "all", _mk_call) == [] and repr(resp) == before


@pytest.mark.parametrize("text", MALFORMED_TEXTS, ids=("no-parameter-close", "no-function-close",
                                                       "no-tool-call-close", "json-body"))
def test_shape3_a_malformed_block_leaves_the_whole_answer_as_text_both_forms(text):
    out, s = _run_stream([_cchunk(content=p) for p in _pieces(text, 4)] + [_cchunk(finish="stop")])
    assert _read(out) == (text, [], ["stop"]) and not s.recovered
    resp = _response(text)
    before = repr(resp)
    assert W.recover_text_tool_calls_response(resp, REVIEWER_TOOLS, "all", _mk_call) == [] and repr(resp) == before




def _fake_adapter_classes():
    seen = {}

    class Adapter:
        def translate_completion_output_params_streaming(self, completion_stream, model=None, **kw):
            seen["stream"] = completion_stream
            return completion_stream

        def translate_completion_output_params(self, response, **kw):
            seen["response"] = response
            return response

    adapter = Adapter()

    class Handler:
        @staticmethod
        async def async_anthropic_messages_handler(max_tokens=None, messages=None, model=None, stream=False,
                                                   tools=None, **kw):
            if stream:
                return adapter.translate_completion_output_params_streaming(iter(kw["chunks"]), model=model)
            return adapter.translate_completion_output_params(kw["response"])

    return Adapter, Handler, seen


def test_install_wraps_the_adapter_and_hands_it_the_requests_tools(monkeypatch):
    monkeypatch.delenv(W.TEXT_CALLS_ENV, raising=False)
    Adapter, Handler, seen = _fake_adapter_classes()
    assert W.install_text_tool_call_recovery(Adapter, Handler, _mk_delta, _mk_call) == "installed"
    assert W.install_text_tool_call_recovery(Adapter, Handler, _mk_delta, _mk_call) == "already"
    chunks = [_cchunk(content=A7_HITS[1]["text"]), _cchunk(finish="stop")]
    stream = asyncio.run(Handler.async_anthropic_messages_handler(model="m", stream=True, tools=REVIEWER_TOOLS,
                                                                  chunks=chunks))
    assert isinstance(seen["stream"], W.TextToolCallStream) and seen["stream"].tools is REVIEWER_TOOLS
    assert [c[0] for c in _read(list(stream))[1]] == ["Edit"]
    resp = _response(A7_HITS[0]["text"])
    asyncio.run(Handler.async_anthropic_messages_handler(model="m", stream=False, tools=REVIEWER_TOOLS, response=resp))
    assert resp.choices[0].finish_reason == "tool_calls"
    assert W._OFFERED_TOOLS.get() is None  # reset after the call


@pytest.mark.parametrize("tools", (None, []))
def test_install_leaves_a_request_without_tools_alone(tools, monkeypatch):
    monkeypatch.delenv(W.TEXT_CALLS_ENV, raising=False)
    Adapter, Handler, seen = _fake_adapter_classes()
    W.install_text_tool_call_recovery(Adapter, Handler, _mk_delta, _mk_call)
    chunks = [_cchunk(content=BASH_CALL), _cchunk(finish="stop")]
    stream = asyncio.run(Handler.async_anthropic_messages_handler(model="m", stream=True, tools=tools, chunks=chunks))
    assert not isinstance(seen["stream"], W.TextToolCallStream) and list(stream) == chunks
    resp = _response(BASH_CALL)
    asyncio.run(Handler.async_anthropic_messages_handler(model="m", stream=False, tools=tools, response=resp))
    assert resp.choices[0].finish_reason == "stop"


@pytest.mark.parametrize("value", ["0", "false", "OFF", "no"])
def test_install_kill_switch_and_the_narrow_mode(value, monkeypatch):
    monkeypatch.setenv(W.TEXT_CALLS_ENV, value)
    Adapter, Handler, _ = _fake_adapter_classes()
    original = Adapter.__dict__["translate_completion_output_params_streaming"]
    assert W.install_text_tool_call_recovery(Adapter, Handler, _mk_delta, _mk_call) == "disabled"
    assert Adapter.__dict__["translate_completion_output_params_streaming"] is original
    monkeypatch.setenv(W.TEXT_CALLS_ENV, "offered")
    assert W.text_calls_mode() == "offered"
    monkeypatch.setenv(W.TEXT_CALLS_ENV, "anything else")
    assert W.text_calls_mode() == "all"


def test_install_fails_open_on_an_unexpected_adapter_layout(monkeypatch):
    monkeypatch.delenv(W.TEXT_CALLS_ENV, raising=False)

    class Other:
        pass

    _, Handler, _ = _fake_adapter_classes()
    assert W.install_text_tool_call_recovery(Other, Handler, _mk_delta, _mk_call) == "failed"
    assert not hasattr(Other, "translate_completion_output_params")


def test_loading_the_module_off_the_gateway_image_installs_no_recovery():
    assert W.TEXT_TOOL_CALL_RECOVERY in ("unavailable", "installed", "already", "disabled")
    if importlib.util.find_spec("litellm") is None:
        assert W.TEXT_TOOL_CALL_RECOVERY == "unavailable"


MEASURED = [  # (stem, chars, cl100k, true)
    ("judge-t2-00", 29633, 7951, 8341), ("judge-t2-01", 43054, 12424, 12913), ("judge-t2-02", 87310, 27655, 31305),
    ("judge-t2-03", 110499, 34664, 38494), ("judge-t2-04", 116114, 36345, 40260), ("judge-t2-05", 120738, 37938, 42014),
    ("judge-t2-06", 131729, 41176, 45298), ("judge-t2-07", 141029, 44131, 48222), ("judge-t2-08", 144450, 45130, 49233),
    ("judge-t2-09", 146700, 45865, 49998), ("planner-t2-00", 27850, 7486, 7906), ("planner-t2-01", 128138, 37123, 39580),
    ("planner-t2-02", 132659, 38430, 40866),
]
B3 = "feiwa-judge-b3"


def _big_body(call, model, chars):
    text = "x " * (chars // 2)
    return {"acompletion": {"model": model, "messages": [{"role": "user", "content": text}], "stream": True},
            "anthropic_messages": {"model": model, "messages": [{"role": "user", "content": text}], "stream": True},
            "aresponses": {"model": model, "input": text, "stream": True}}[call]


def test_the_input_cap_names_only_the_b3_seat_and_matches_the_config():
    assert W.INPUT_CAP_MODELS == {B3} and W.INPUT_CAP_MODELS <= W.ROLE_NAMES
    assert W.INPUT_CAP_ENV == "W5_B3_INPUT_CAP" and W.INPUT_CAP_DEFAULT == 45056
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    entry = [m for m in cfg["model_list"] if m["model_name"] == B3]
    assert len(entry) == 1 and entry[0]["model_info"]["max_input_tokens"] == W.INPUT_CAP_DEFAULT
    assert W.INPUT_CAP_DEFAULT + 4096 <= 49152


@pytest.mark.parametrize("stem,chars,cl100k,true", MEASURED)
def test_the_estimate_never_undercounts_a_measured_body(stem, chars, cl100k, true):
    by_cl100k = -(-cl100k * 100 // W.CL100K_PER_TRUE_FLOOR_PCT)
    by_chars = -(-chars * 100 // W.CHARS_PER_TRUE_FLOOR_PCT)
    assert by_cl100k >= true and by_chars >= true, (stem, by_cl100k, by_chars, true)
    assert by_cl100k <= true * 1.10, (stem, by_cl100k, true)  # and not far above it (a false refusal costs a seat)


class _CountChars:  # a stand-in encoder: one token per character (the host has no LiteLLM-bundled cl100k file)
    @staticmethod
    def encode(text, disallowed_special=()):
        return list(text)


@pytest.mark.parametrize("call", CALLS)
def test_over_the_cap_is_refused_with_a_400_before_any_backend(call, monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)   # the character estimate: chars * 100 // 278
    monkeypatch.delenv("W5_B3_INPUT_CAP", raising=False)
    body = _big_body(call, B3, 140000)               # ~50,400 estimated tokens
    with pytest.raises(W.InputCapExceeded) as e:
        _hook(body, call)
    assert e.value.status_code == 400 and str(e.value).startswith("prompt is too long: about ")
    assert "45056 maximum for feiwa-judge-b3" in str(e.value) and "feiwa-judge (Box 1" in str(e.value)


@pytest.mark.parametrize("call", CALLS)
def test_under_the_cap_passes_and_reports_the_estimate(call, monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)
    monkeypatch.delenv("W5_B3_INPUT_CAP", raising=False)
    body = _big_body(call, B3, 100000)               # ~36,000 estimated tokens
    assert 30000 < W.check_input_cap(copy.deepcopy(body), call) < 45056
    assert _hook(body, call) is body


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("model", ("feiwa-judge", "feiwa-exec", "feiwa-plan-q", "feiwa-fast", "primary", "feiwa"))
def test_no_other_name_is_input_capped(call, model, monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)
    body = _big_body(call, model, 400000)
    assert W.check_input_cap(body, call) is None
    _hook(body, call)                                # no raise


def test_the_estimate_reads_system_messages_and_tools_with_an_encoder():
    body = {"model": B3, "system": "s" * 880, "messages": [{"role": "user", "content": "m" * 880}],
            "tools": [{"name": "Read", "description": "d" * 880}]}
    est = W.estimate_prompt_tokens(body, "anthropic", _CountChars())
    assert est == -(-len(json.dumps([body["system"], body["messages"], body["tools"]], ensure_ascii=False)) * 100 // 88)
    resp = {"model": B3, "instructions": "i" * 500, "input": "q", "tools": []}
    assert W.estimate_prompt_tokens(resp, "responses", None) == -(-len(json.dumps(["i" * 500, "q", []])) * 100 // 278)


@pytest.mark.parametrize("value,refused", (("0", False), ("off", False), ("60000", False), ("1000", True),
                                          ("abc", True), ("", True)))
def test_the_switch(value, refused, monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)
    monkeypatch.setenv("W5_B3_INPUT_CAP", value)
    body = _big_body("anthropic_messages", B3, 140000)   # ~50,400 estimated: above 45056 and 1000, below 60000
    if refused:
        with pytest.raises(W.InputCapExceeded):
            W.check_input_cap(body, "anthropic_messages")
    else:
        W.check_input_cap(body, "anthropic_messages")


def test_the_estimator_fails_open(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no estimate")
    monkeypatch.setattr(W, "estimate_prompt_tokens", boom)
    body = _big_body("anthropic_messages", B3, 400000)
    assert W.check_input_cap(body, "anthropic_messages") is None
    assert _hook(body, "anthropic_messages") is body


def test_other_call_types_and_odd_data_are_not_capped(monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)
    big = _big_body("anthropic_messages", B3, 400000)
    for call in ("count_tokens", "aembedding", "call_mcp_tool", _CallType("aimage_generation")):
        assert W.check_input_cap(copy.deepcopy(big), call) is None
    assert W.check_input_cap(None, "anthropic_messages") is None and W.check_input_cap([], "acompletion") is None


def test_the_b3_seat_gets_the_system_message_fix_and_no_tool_rewrite():
    # box3:8003 answers 500 "System message must be at the beginning." on a late system message (measured)
    chat = {"model": B3, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                                      {"role": "system", "content": "late"}],
            "tools": [{"type": "function", "function": {"name": "Read", "parameters": {}}}],
            "tool_choice": "required", "parallel_tool_calls": False}
    assert W.normalize_report(chat, "acompletion") == ["system messages"]
    assert [m["role"] for m in chat["messages"]] == ["system", "user", "user"]
    assert chat["tool_choice"] == "required" and chat["parallel_tool_calls"] is False and len(chat["tools"]) == 1


PNG_500KB_B64 = base64.b64encode(b"\x89PNG" + b"a" * 499995).decode("ascii")   # 500,000 bytes of PNG -> 666,668 base64 chars


def _image_body(kind, data, text="q"):
    """A minimal request for the three API kinds carrying one image part (and the placeholder variant when
    `data` is the estimator's placeholder string)."""
    if kind == "chat":
        return {"model": B3, "messages": [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data}}]}]}
    if kind == "anthropic":
        return {"model": B3, "messages": [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]}]}
    return {"model": B3, "instructions": "i", "input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": text},
            {"type": "input_image", "image_url": data}]}]}


def _g1_text_est(body, kind):
    """The estimator's text part of a body whose image data is already folded: the dump formula this file pins
    the text-only controls with (the _CountChars route: ceil(chars x 100 / 88)). The formula is
    estimate = this + n_images x IMAGE_TOKENS_EST - the placeholder copy still carries the image part's shape,
    so the text part is the dump, not a second estimator call (that one would count the placeholder again)."""
    if kind == "responses":
        parts = [body.get("instructions"), body.get("input"), body.get("tools")]
    else:
        parts = [body.get("system"), body.get("messages"), body.get("tools")]
    return -(-len(json.dumps(parts, ensure_ascii=False, default=str)) * 100 // W.CL100K_PER_TRUE_FLOOR_PCT)


@pytest.mark.parametrize("kind", ("chat", "anthropic", "responses"))
def test_one_500kb_png_counts_as_one_image_not_its_base64(kind):
    # the image-estimator row (red before: ~758K estimated tokens, the base64 counted as text): the estimate is the text
    # estimate of the placeholder copy + IMAGE_TOKENS_EST - never above it.
    est = W.estimate_prompt_tokens(_image_body(kind, "data:image/png;base64," + PNG_500KB_B64), kind, _CountChars())
    text_est = _g1_text_est(_image_body(kind, W.IMAGE_PLACEHOLDER), kind)
    assert est <= text_est + W.IMAGE_TOKENS_EST
    assert est == text_est + W.IMAGE_TOKENS_EST
    assert est < 3000


def test_three_images_count_three_image_tokens_est():
    real = [{"type": "text", "text": "q"}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_500KB_B64}} for _ in range(3)]
    placeholder = [{"type": "text", "text": "q"}] + [
        {"type": "image_url", "image_url": {"url": W.IMAGE_PLACEHOLDER}} for _ in range(3)]
    est = W.estimate_prompt_tokens({"model": B3, "messages": [{"role": "user", "content": real}]}, "chat", _CountChars())
    text_est = _g1_text_est({"model": B3, "messages": [{"role": "user", "content": placeholder}]}, "chat")
    assert est == text_est + 3 * W.IMAGE_TOKENS_EST


@pytest.mark.parametrize("kind,body,want_countchars,want_chars", [
    ("chat", {"model": B3, "messages": [{"role": "user", "content": "z" * 10000}]}, 11418, 3615),
    ("anthropic", {"model": B3, "system": "s" * 500, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "z" * 10000}]}]}, 12015, 3804),
    ("responses", {"model": B3, "instructions": "i" * 500, "input": [
        {"type": "message", "role": "user", "content": "q" * 500}]}, 1210, 383),
])
def test_control_text_only_estimates_are_exactly_todays_numbers(kind, body, want_countchars, want_chars):
    # green at BASE: the image fold must not move a text-only request's estimate (these are BASE's numbers)
    assert W.estimate_prompt_tokens(body, kind, _CountChars()) == want_countchars
    assert W.estimate_prompt_tokens(body, kind, None) == want_chars


@pytest.mark.parametrize("call", CALLS)
def test_control_two_hundred_k_chars_of_text_only_still_raise(call, monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)
    monkeypatch.delenv("W5_B3_INPUT_CAP", raising=False)
    body = _big_body(call, B3, 200000)
    with pytest.raises(W.InputCapExceeded):
        W.check_input_cap(body, call)


def test_control_an_image_request_whose_text_alone_is_over_the_cap_still_raises(monkeypatch):
    monkeypatch.setattr(W, "_cl100k", lambda: None)
    monkeypatch.delenv("W5_B3_INPUT_CAP", raising=False)
    body = {"model": B3, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "x " * 100000},    # 200,000 chars of text alone are over the 45,056 cap
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_500KB_B64}}]}]}
    with pytest.raises(W.InputCapExceeded) as e:
        W.check_input_cap(body, "acompletion")
    assert "45056" in str(e.value)


def test_control_the_estimate_never_mutates_the_request(monkeypatch):
    # green at BASE: the cap raised high, so the estimate runs on the 500 KB body and must leave the request
    # untouched (the fold works on a copy, never on `data`)
    monkeypatch.setenv("W5_B3_INPUT_CAP", "1000000")
    body = {"model": B3, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "q"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_500KB_B64}}]}],
        "tools": [{"name": "Read", "input_schema": {"type": "object"}}]}
    before = copy.deepcopy(body)
    W.estimate_prompt_tokens(body, "chat", _CountChars())
    W.check_input_cap(body, "acompletion")
    assert body == before
    assert body["messages"][0]["content"][1]["image_url"]["url"] == "data:image/png;base64," + PNG_500KB_B64


def test_control_an_image_request_on_an_uncapped_model_is_none_and_untouched():
    body = {"model": "feiwa-judge", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_500KB_B64}}]}]}
    before = copy.deepcopy(body)
    assert W.check_input_cap(body, "acompletion") is None
    assert _hook(body, "acompletion") is body and body == before


# ---- the image estimator's sibling cases (decided one by one)

def test_sibling_an_image_part_with_no_data_still_counts_as_one_image():
    # decision: the part's shape declares an image, so it counts even with no data (upper-side: a declared image
    # costs at least the encoder's minimum); the estimator never fails closed on missing data
    # the fold's own copy, per the _fold_image_parts contract (a declared image gets the placeholder url even
    # when it carried none - so variants 1-2 fold to a DIFFERENT structure than the request)
    for part, folded_part in (
            ({"type": "image_url", "image_url": {}},
             {"type": "image_url", "image_url": {"url": W.IMAGE_PLACEHOLDER}}),
            ({"type": "image_url", "image_url": {"url": None}},
             {"type": "image_url", "image_url": {"url": W.IMAGE_PLACEHOLDER}}),
            ({"type": "image_url"}, {"type": "image_url"}),
            ({"type": "image"}, {"type": "image"}),
            ({"type": "image", "source": {}}, {"type": "image", "source": {}})):
        body = {"model": B3, "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, part]}]}
        folded = {"model": B3, "messages": [{"role": "user", "content": [{"type": "text", "text": "q"},
                                                                          folded_part]}]}
        assert W.estimate_prompt_tokens(body, "chat", _CountChars()) == _g1_text_est(folded, "chat") \
            + W.IMAGE_TOKENS_EST, part


def test_sibling_a_malformed_data_url_still_counts_as_one_image():
    for url in ("data:image/png;garbage", "data:image/png", "data:", "data:image/png;base64,!!!"):
        part = {"type": "image_url", "image_url": {"url": url}}
        ph = copy.deepcopy(part)
        ph["image_url"]["url"] = W.IMAGE_PLACEHOLDER
        est = W.estimate_prompt_tokens(
            {"model": B3, "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, part]}]},
            "chat", _CountChars())
        text_est = _g1_text_est(
            {"model": B3, "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, ph]}]}, "chat")
        assert est == text_est + W.IMAGE_TOKENS_EST, url


def test_sibling_an_http_url_image_counts_as_one_image_too():
    # a URL image (http..., not data:) counts as IMAGE_TOKENS_EST too
    part = {"type": "image_url", "image_url": {"url": "https://example.com/screenshots/001.png"}}
    ph = {"type": "image_url", "image_url": {"url": W.IMAGE_PLACEHOLDER}}
    est = W.estimate_prompt_tokens(
        {"model": B3, "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, part]}]}, "chat",
        _CountChars())
    text_est = _g1_text_est(
        {"model": B3, "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, ph]}]}, "chat")
    assert est == text_est + W.IMAGE_TOKENS_EST


def test_sibling_an_image_nested_in_a_tool_result_content_list_is_counted():
    def build(data):
        return {"model": B3, "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1",
                 "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                          "data": data}}]},
                {"type": "text", "text": "q"}]}]}
    est = W.estimate_prompt_tokens(build(PNG_500KB_B64), "anthropic", _CountChars())
    text_est = _g1_text_est(build(W.IMAGE_PLACEHOLDER), "anthropic")
    assert est == text_est + W.IMAGE_TOKENS_EST


def test_sibling_a_string_content_counts_its_base64_as_text_not_as_an_image():
    # decision: a string content cannot carry an image part - even base64-looking text stays the text estimate
    # (the backend treats it as text too; the estimator agrees with it)
    body = {"model": B3, "messages": [{"role": "user", "content": "data:image/png;base64," + PNG_500KB_B64}]}
    parts = [body.get("system"), body.get("messages"), body.get("tools")]
    want = -(-len(json.dumps(parts, ensure_ascii=False, default=str)) * 100 // W.CL100K_PER_TRUE_FLOOR_PCT)
    assert W.estimate_prompt_tokens(body, "chat", _CountChars()) == want


def test_sibling_twenty_images_in_one_request_count_twenty():
    real = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_500KB_B64}} for _ in range(20)]
    ph = [{"type": "image_url", "image_url": {"url": W.IMAGE_PLACEHOLDER}} for _ in range(20)]
    est = W.estimate_prompt_tokens({"model": B3, "messages": [{"role": "user", "content": real}]}, "chat",
                                   _CountChars())
    text_est = _g1_text_est({"model": B3, "messages": [{"role": "user", "content": ph}]}, "chat")
    assert est == text_est + 20 * W.IMAGE_TOKENS_EST



XHIGH_27B = ("primary", "primary-box3", "feiwa-exec", "feiwa-judge", "feiwa-plan-q", "feiwa-judge-b3")
XHIGH_NOT = ("fallback", "extraction", "feiwa-fast", "kb", "embed", "omni", "image", "image-sdxl-fast",
            "image-logo", "image-icons", "video")
XHIGH_CALLS = ("acompletion", "anthropic_messages")
EFFORTS = (None, "none", "minimal", "low", "medium", "high", "max", "xhigh", {"effort": "low"})
XHIGH_VARIANTS = {
    **{f"effort={e!r}": ({} if e is None else {"reasoning_effort": e}) for e in EFFORTS},
    "enable_thinking false (top)": {"enable_thinking": False},
    "enable_thinking true (top)": {"enable_thinking": True},
    "chat_template_kwargs enable_thinking false": {"chat_template_kwargs": {"enable_thinking": False}},
    "ctk false + other ctk key kept": {"chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True}},
    "none + enable_thinking false both places (the router small call)": {
        "reasoning_effort": "none", "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}},
    "extra_body enable_thinking false": {"extra_body": {"enable_thinking": False, "top_k": 20}},
    "extra_body ctk false": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    "anthropic thinking disabled": {"thinking": {"type": "disabled"}},
    "anthropic thinking enabled budget 1024": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    "anthropic thinking enabled budget 31999": {"thinking": {"type": "enabled", "budget_tokens": 31999}},
    "anthropic adaptive + output_config.effort low": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
    "output_config effort + format kept": {"output_config": {"effort": "low", "format": {"type": "json_schema"}}},
    "responses reasoning dict": {"reasoning": {"effort": "minimal", "summary": "auto"}},
}
THINKING_OFF_FIELDS = ("enable_thinking", "thinking", "reasoning")


def _deployments():
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    return {m["model_name"]: dict(m["litellm_params"]) for m in cfg["model_list"]}


def _deploy_hook(kwargs, call_type):
    return asyncio.run(W.handler.async_pre_call_deployment_hook(kwargs, call_type))


def _call_kwargs(name, extra):
    """What the router hands litellm.acompletion: {**litellm_params, ..., **request kwargs} (router.py :3358-3364)."""
    lp = _deployments()[name]
    return {**lp, "messages": [{"role": "user", "content": "q"}], "max_tokens": 64,
            "metadata": {"model_group": name}, **copy.deepcopy(extra)}


def _thinking_off_left(out):
    bad = [k for k in THINKING_OFF_FIELDS if k in out]
    for box in ("chat_template_kwargs", "extra_body"):
        inner = out.get(box) or {}
        bad += [f"{box}.{k}" for k in ("enable_thinking", "reasoning_effort", "thinking", "reasoning") if k in inner]
        if "enable_thinking" in (inner.get("chat_template_kwargs") or {}):
            bad.append(f"{box}.chat_template_kwargs.enable_thinking")
    if "effort" in (out.get("output_config") or {}):
        bad.append("output_config.effort")
    return bad


def test_xhigh_the_27b_set_comes_from_api_base_and_is_pinned():
    deps = _deployments()
    picked = sorted(n for n, lp in deps.items() if W.xhigh_backend(lp.get("api_base")))
    assert picked == sorted(XHIGH_27B), picked
    for name in XHIGH_NOT:
        assert name in deps, f"{name} left config.yaml - update the effort-override pins"
        assert W.xhigh_backend(deps[name].get("api_base")) is None, name
    assert set(deps) == set(XHIGH_27B) | set(XHIGH_NOT), sorted(set(deps) - set(XHIGH_27B) - set(XHIGH_NOT))


@pytest.mark.parametrize("api_base,want", (
    ("http://box1:8000/v1", "box1:8000"), ("http://BOX1:8000/v1/", "box1:8000"),
    ("http://192.0.2.206:8000/v1", "192.0.2.206:8000"), ("http://box3:8003/v1", "box3:8003"),
    ("http://192.0.2.133:8003", "192.0.2.133:8003"), ("box3:8003/v1", "box3:8003"),
    ("http://127.0.0.1:8100/v1", None), ("http://box3:8001/v1", None), ("http://box1:8001/v1", None),
    ("http://box4:8189/v1", None), ("http://box1/v1", None), ("", None), (None, None), ("not a url:x", None)))
def test_xhigh_backend_match(api_base, want):
    assert W.xhigh_backend(api_base) == want


@pytest.mark.parametrize("call", XHIGH_CALLS)
@pytest.mark.parametrize("variant", sorted(XHIGH_VARIANTS))
@pytest.mark.parametrize("name", XHIGH_27B)
def test_xhigh_every_caller_variant_on_every_27b_comes_out_xhigh_with_thinking_on(name, variant, call):
    kwargs = _call_kwargs(name, XHIGH_VARIANTS[variant])
    before = copy.deepcopy(kwargs)
    out = _deploy_hook(kwargs, _CallType(call))
    assert out["reasoning_effort"] == "xhigh", (name, variant, out.get("reasoning_effort"))
    assert not _thinking_off_left(out), _thinking_off_left(out)
    assert kwargs == before, "the hook must not mutate the kwargs it was handed (nor any nested dict of them)"
    # everything that is not an effort / thinking field is carried as it was
    keep = {k: v for k, v in before.items() if k not in ("reasoning_effort", "max_tokens") + THINKING_OFF_FIELDS
            + ("chat_template_kwargs", "extra_body", "output_config")}
    assert {k: out[k] for k in keep} == keep
    # the reasoning allowance lands once, on the call that reaches the backend (acompletion), never on the outer
    # anthropic_messages call (its max_tokens is translated into the inner acompletion, which adds it)
    assert out["max_tokens"] == (64 + 8192 if call == "acompletion" else 64)
    if variant == "ctk false + other ctk key kept":
        assert out["chat_template_kwargs"] == {"preserve_thinking": True}
    if variant == "extra_body enable_thinking false":
        assert out["extra_body"] == {"top_k": 20}
    if variant == "output_config effort + format kept":
        assert out["output_config"] == {"format": {"type": "json_schema"}}


@pytest.mark.parametrize("variant", sorted(XHIGH_VARIANTS))
@pytest.mark.parametrize("name", XHIGH_27B)
def test_xhigh_responses_outer_call_loses_the_caller_effort_and_sets_nothing(name, variant):
    """/v1/responses (Codex): the outer `aresponses` call only loses the caller's fields; the bridged inner
    acompletion (the rows above) is where xhigh is set."""
    out = _deploy_hook(_call_kwargs(name, XHIGH_VARIANTS[variant]), _CallType("aresponses"))
    assert not _thinking_off_left(out) and "reasoning_effort" not in out


@pytest.mark.parametrize("call", XHIGH_CALLS + ("aresponses",))
@pytest.mark.parametrize("variant", sorted(XHIGH_VARIANTS))
@pytest.mark.parametrize("name", XHIGH_NOT)
def test_xhigh_every_other_backend_is_untouched(name, variant, call):
    kwargs = _call_kwargs(name, XHIGH_VARIANTS[variant])
    before = copy.deepcopy(kwargs)
    out = _deploy_hook(kwargs, _CallType(call))
    assert out is kwargs and out == before


def test_xhigh_a_primary_call_that_falls_back_to_8100_reaches_it_with_the_callers_own_fields():
    """Per deployment: the same request kwargs, first on `primary` (forced), then on `fallback` (the 4B) - the
    second sees the caller's effort and thinking switch, because the first call changed a copy only."""
    request = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    deps = _deployments()
    first = _deploy_hook({**deps["primary"], **request}, _CallType("acompletion"))
    second = _deploy_hook({**deps["fallback"], **request}, _CallType("acompletion"))
    assert first["reasoning_effort"] == "xhigh" and "chat_template_kwargs" not in first
    assert second["reasoning_effort"] == "none" and second["chat_template_kwargs"] == {"enable_thinking": False}
    assert request == {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize("value", ["0", "off", "false", "No"])
def test_xhigh_kill_switch(value, monkeypatch):
    monkeypatch.setenv("XHIGH_27B", value)
    kwargs = _call_kwargs("feiwa-exec", {"reasoning_effort": "low", "enable_thinking": False})
    before = copy.deepcopy(kwargs)
    assert _deploy_hook(kwargs, _CallType("acompletion")) == before


def test_xhigh_fails_open_unchanged(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(W, "force_xhigh", boom)
    kwargs = _call_kwargs("feiwa-exec", {"reasoning_effort": "low"})
    assert _deploy_hook(kwargs, _CallType("acompletion")) is kwargs


@pytest.mark.parametrize("odd", (None, [], "x", {}, {"api_base": 5},
                                 {"litellm_params": {"api_base": "http://box1:8000/v1"}}))
def test_xhigh_odd_kwargs(odd):
    out = _deploy_hook(copy.deepcopy(odd), _CallType("acompletion"))
    if isinstance(odd, dict) and "litellm_params" in odd:
        assert out["reasoning_effort"] == "xhigh"
    else:
        assert out == odd


def test_xhigh_role_defaults_in_config_say_xhigh_too():
    """The deployments' own defaults state the decision (what XHIGH_27B=0 leaves in force); the 4B has none."""
    deps = _deployments()
    for name in ("feiwa-exec", "feiwa-judge", "feiwa-plan-q", "feiwa-judge-b3"):
        assert deps[name]["reasoning_effort"] == "xhigh", name
    for name in ("fallback", "extraction", "feiwa-fast"):
        assert "reasoning_effort" not in deps[name], name


def test_xhigh_the_pre_routing_hook_leaves_effort_alone():
    for name in ("primary", "feiwa-exec", "feiwa-fast"):
        data = {"model": name, "messages": [{"role": "user", "content": "q"}], "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False}}
        out, _original = _fix(data, _CallType("acompletion"))
        assert out["reasoning_effort"] == "none" and out["chat_template_kwargs"] == {"enable_thinking": False}


NINFER_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")  # box1/README.md :166


def _ninfer_would_refuse(out):
    eff = out.get("reasoning_effort")
    why = []
    if eff is not None and eff not in NINFER_EFFORTS:
        why.append(f"(c) unknown effort {eff!r}")
    for where in (out, out.get("chat_template_kwargs") or {}, out.get("extra_body") or {},
                  (out.get("extra_body") or {}).get("chat_template_kwargs") or {}):
        et = where.get("enable_thinking") if isinstance(where, dict) else None
        if isinstance(et, bool) and eff is not None and et != (eff != "none"):
            why.append(f"({'a' if et is False else 'b'}) effort {eff!r} beside enable_thinking {et}")
    return why


@pytest.mark.parametrize("call", XHIGH_CALLS)
@pytest.mark.parametrize("request_fields", (
    {"reasoning_effort": "low", "enable_thinking": False},                                   # (a) top level
    {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}},        # (a) in ctk
    {"reasoning_effort": "xhigh", "extra_body": {"enable_thinking": False}},                 # (a) in extra_body
    {"enable_thinking": False},                                                              # (a) with the role default
    {"reasoning_effort": "none", "enable_thinking": True},                                   # (b) top level
    {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}},         # (b) in ctk
    {"reasoning_effort": "ultra"}, {"reasoning_effort": "XHIGH"}, {"reasoning_effort": ""},  # (c)
    {"reasoning_effort": 5}, {"reasoning_effort": {"effort": "low", "summary": "auto"}},     # (c) non-strings
), ids=("a-top", "a-ctk", "a-extra_body", "a-role-default", "b-top", "b-ctk", "c-ultra", "c-upper", "c-empty",
        "c-int", "c-dict"))
@pytest.mark.parametrize("name", ("primary", "feiwa-exec", "feiwa-judge", "feiwa-plan-q"))
def test_xhigh_no_shape_box1_refuses_reaches_box1(name, request_fields, call):
    request = {**_call_kwargs(name, {}), **copy.deepcopy(request_fields)}
    if "reasoning_effort" not in request_fields and name == "primary":
        request.pop("reasoning_effort", None)
    out = _deploy_hook(request, _CallType(call))
    assert out["reasoning_effort"] == "xhigh" and not _ninfer_would_refuse(out), _ninfer_would_refuse(out)
    assert "enable_thinking" not in json.dumps({k: v for k, v in out.items() if k != "messages"})


def test_xhigh_the_extra_backends_seam(monkeypatch):
    """XHIGH_EXTRA_BACKENDS (empty in production) names more 27B backends without a code change - the offline proof
    re-points every api_base at a fake and uses it; unset, a loopback port is never a 27B."""
    kwargs = {"api_base": "http://127.0.0.1:18000/v1", "reasoning_effort": "low", "enable_thinking": False}
    assert _deploy_hook(dict(kwargs), _CallType("acompletion")) == kwargs
    monkeypatch.setenv("XHIGH_EXTRA_BACKENDS", "127.0.0.1:18000, 127.0.0.1:18003")
    out = _deploy_hook(dict(kwargs), _CallType("acompletion"))
    assert out == {"api_base": "http://127.0.0.1:18000/v1", "reasoning_effort": "xhigh"}
    assert W.xhigh_backend("http://127.0.0.1:8100/v1") is None




@pytest.mark.parametrize("name", XHIGH_27B)
@pytest.mark.parametrize("caps,want", (
    ({"max_tokens": 256}, {"max_tokens": 256 + 8192}),
    ({"max_tokens": 160}, {"max_tokens": 160 + 8192}),
    ({"max_completion_tokens": 300}, {"max_completion_tokens": 300 + 8192, "max_tokens": 300 + 8192}),
    ({"max_completion_tokens": 300, "max_tokens": 50}, {"max_completion_tokens": 300 + 8192, "max_tokens": 300 + 8192}),
    ({}, {}),
    ({"max_tokens": None}, {"max_tokens": None}),
    ({"max_tokens": 0}, {"max_tokens": 0}),
    ({"max_tokens": "256"}, {"max_tokens": "256"}),
    ({"max_tokens": True}, {"max_tokens": True}),
), ids=("256", "160", "mct-only", "both", "no-cap", "none", "zero", "string", "bool"))
def test_xhigh_allowance_raises_the_callers_cap_on_every_27b(name, caps, want):
    kwargs = {**_call_kwargs(name, {"reasoning_effort": "none"}), **caps}
    kwargs.pop("max_tokens", None) if "max_tokens" not in caps else None
    out = _deploy_hook(kwargs, _CallType("acompletion"))
    got = {k: out[k] for k in ("max_tokens", "max_completion_tokens") if k in out}
    assert got == want, got


@pytest.mark.parametrize("call", ("anthropic_messages", "aresponses", "responses"))
def test_xhigh_allowance_is_not_added_on_the_outer_call(call):
    """/v1/messages and /v1/responses: the cap is raised on the inner acompletion only (else it would count twice)."""
    out = _deploy_hook({**_call_kwargs("feiwa-exec", {}), "max_tokens": 256, "max_output_tokens": 256},
                       _CallType(call))
    assert out["max_tokens"] == 256 and out["max_output_tokens"] == 256


@pytest.mark.parametrize("name", XHIGH_NOT)
def test_xhigh_allowance_never_touches_another_backend(name):
    kwargs = {**_call_kwargs(name, {}), "max_tokens": 256, "max_completion_tokens": 300}
    assert _deploy_hook(kwargs, _CallType("acompletion")) == {**_call_kwargs(name, {}), "max_tokens": 256,
                                                              "max_completion_tokens": 300}


def test_xhigh_allowance_on_the_fallback_walk():
    request = {"max_tokens": 256, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    deps = _deployments()
    first = _deploy_hook({**deps["primary"], **request}, _CallType("acompletion"))
    second = _deploy_hook({**deps["fallback"], **request}, _CallType("acompletion"))
    assert first["max_tokens"] == 256 + 8192 and second["max_tokens"] == 256 and request["max_tokens"] == 256


@pytest.mark.parametrize("value,want", (("0", 256), ("off", 256), ("4096", 256 + 4096), ("junk", 256 + 8192),
                                        ("-5", 256), ("8192", 256 + 8192)))
def test_xhigh_allowance_switch(value, want, monkeypatch):
    monkeypatch.setenv("XHIGH_REASONING_ALLOWANCE", value)
    out = _deploy_hook({**_call_kwargs("primary", {}), "max_tokens": 256}, _CallType("acompletion"))
    assert out["max_tokens"] == want and out["reasoning_effort"] == "xhigh"

