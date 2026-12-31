"""The agent bench reference agent's wiring, without a provider or a phone line.

What is worth testing offline is everything that decides whether a call is
scored fairly: the sample rate handed to each provider, the tools the model is
shown, the answers it gets back, and the greeting it is told to say. The parts
that need a network -- that the model connects, speaks and calls tools -- are
verified by running it, not by mocking it.

Skipped automatically unless Pipecat is installed, so the service bench test run stays
dependency-free.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pipecat", reason="reference agent needs pipecat-ai")

AGENT_DIR = Path(__file__).resolve().parent.parent / "reference-agents" / "pipecat-s2s"
sys.path.insert(0, str(AGENT_DIR))

import bot  # noqa: E402


def asked(**overrides) -> bot.Settings:
    """The session body a call arrives with.

    Configuration reaches this agent from the session that starts it, so the
    tests configure it the way the platform does rather than by setting the
    environment the deployment happens to have.
    """
    return bot.Settings({"agent_dir": "appointments", **overrides})


class StubLLM:
    """As much of an ``LLMService`` as ``register_tools`` binds to."""

    def __init__(self):
        self.registered = {}

    def register_function(self, name, handler, **_kwargs):
        self.registered[name] = handler

    def event_handler(self, _name):
        return lambda fn: fn


def a_call(**overrides):
    """One tool call, shaped the way the framework hands it to a handler.

    Answers land on ``.answers`` so a test can read what the handler replied.
    """
    answers = []

    class Params:
        tool_call_id = "call-1"
        function_name = "lookup_patient"
        arguments = {}

        async def result_callback(self, result):
            answers.append(result)

    for name, value in overrides.items():
        setattr(Params, name, value)
    call = Params()
    call.answers = answers
    return call


def gemini_service(service_class, **attributes):
    """The Gemini service the row builds, with the network cut.

    Takes the model from the provider table so a model pin cannot leave the
    tests exercising a name the harness no longer runs.
    """
    service = service_class(
        api_key="k",
        settings=service_class.Settings(
            model=bot.PROVIDERS["gemini-live"].default_model, system_instruction="p"
        ),
    )

    async def quiet(*_args, **_kwargs):
        return None

    service._connect = quiet
    service._disconnect = quiet
    service._process_completed_function_calls = quiet
    service._create_initial_response = quiet
    for name, value in attributes.items():
        setattr(service, name, value)
    return service


def make_frame(cls, **fields):
    """A frame carrying only the fields this version of the framework declares.

    Frame signatures move between releases; a test that names a field the
    installed version dropped fails for the wrong reason.
    """
    import dataclasses

    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in fields.items() if k in names})


def spy_on_pushes(assistant) -> list:
    """Record the direction of every context frame the assistant pushes, while
    still letting the real push run so its bookkeeping happens."""
    from pipecat.processors.frame_processor import FrameDirection

    pushed: list = []
    real = assistant.push_context_frame

    async def record(direction=FrameDirection.DOWNSTREAM):
        pushed.append(direction)
        await real(direction)

    assistant.push_context_frame = record
    return pushed


async def narrate_a_tool_call(assistant, *, cancel_on_interruption=True):
    """The frames a narrated tool call produces, in the pipeline's own order.

    The agent narrates while the tool runs, so the result frame reaches the
    aggregator behind the narration's audio, with the agent still speaking.
    This is the shared prefix: what follows it -- a barge-in, or the agent
    simply finishing -- is what each test is about. One copy, because the
    sequence *is* the fixture, and two copies drift apart silently.
    """
    from pipecat.frames.frames import (
        BotStartedSpeakingFrame,
        FunctionCallFromLLM,
        FunctionCallInProgressFrame,
        FunctionCallResultFrame,
        FunctionCallsStartedFrame,
        LLMTextFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection

    call = {"function_name": "lookup", "tool_call_id": "call-1", "arguments": {"id": 1}}
    # What the response-start frame records; that frame needs a running
    # pipeline's task manager, which a unit test does not have.
    assistant._assistant_turn_start_timestamp = "t0"
    for frame in [
        BotStartedSpeakingFrame(),
        make_frame(LLMTextFrame, text="Let me look that up for you."),
        make_frame(FunctionCallsStartedFrame,
                   function_calls=[make_frame(FunctionCallFromLLM, **call, context=None)]),
        make_frame(FunctionCallInProgressFrame, **call, cancel_on_interruption=cancel_on_interruption),
        make_frame(FunctionCallResultFrame, **call, result={"found": True},
                   run_llm=None, properties=None),
    ]:
        await assistant.process_frame(frame, FrameDirection.DOWNSTREAM)


def record_for(provider_key, **overrides):
    """The published record for a row, built the way ``run_bot`` builds it."""
    provider = bot.PROVIDERS[provider_key]
    settings = asked(**overrides)
    return bot.build_record(
        provider_key, provider, provider.default_model, provider.default_voice,
        bot.load_agent(settings), settings,
    )


class TestProviderTable:
    def test_openai_realtime_runs_the_pipeline_at_24k(self):
        """This service does not resample and accepts 24 kHz only.

        At any other rate it hears the caller at the wrong speed, transcribes
        badly, and the run looks like a model failure rather than a wiring one.
        """
        assert bot.PROVIDERS["openai-realtime"].input_rate == 24000

    def test_a_service_that_only_speaks_marks_its_agent_text_a_transcription(self):
        """Scoring reads the agent's own words as what the model captured.

        A service that produces only audio logs a transcription of it instead,
        which is one more reading of the call, not the model's words; the
        record has to say which, or a transcriber's slip would score as the
        model's.
        """
        gemini_live = {"gemini-live", "gemini-live-standard", "gemini-flash-live"}
        for name, provider in bot.PROVIDERS.items():
            assert provider.agent_text == ("transcription" if name in gemini_live else "model"), name

    def test_every_provider_declares_a_rate_a_model_and_a_credential(self):
        for name, provider in bot.PROVIDERS.items():
            assert provider.input_rate in (8000, 16000, 24000), name
            assert provider.default_model and provider.default_voice, name
            assert provider.credential_env, name

    def test_every_credential_variable_is_documented(self):
        """An operator can only set a variable they can find.

        The names are the vendors' own rather than a house style -- Bedrock's
        API key carries no ``_API_KEY`` suffix -- so nothing about the spelling
        can be asserted. What can be asserted is that each one is written down
        where someone looking for it will look.
        """
        readme = (bot.REPO_ROOT / "reference-agents" / "pipecat-s2s" / "README.md").read_text()
        for name, provider in bot.PROVIDERS.items():
            for variable in provider.credential_env:
                assert variable in readme, f"{name}: {variable} is not in the README"

    def test_every_provider_names_an_importable_module(self):
        """The pre-import is only worth having if the module names are right.

        A typo here costs nothing visible: the warm-up logs and moves on, and the
        SDK loads later instead -- inside the window being measured, which is the
        one place the cost does not show up as itself.
        """
        import importlib.util

        for name, provider in bot.PROVIDERS.items():
            assert importlib.util.find_spec(provider.module), f"{name}: {provider.module}"


class TestOpeningTurn:
    def test_the_greeting_is_quoted_verbatim(self):
        messages = bot.opening_messages("Thanks for calling Acme.")
        assert messages[0]["role"] == "user"
        assert "exactly" in messages[0]["content"]
        assert '"Thanks for calling Acme."' in messages[0]["content"]

    def test_inner_double_quotes_are_folded(self):
        """They would close the quoted span the instruction opens."""
        content = bot.opening_messages('Hello, this is "Acme" calling.')[0]["content"]
        assert "'Acme'" in content
        assert content.count('"') == 2, content

    @pytest.mark.parametrize("empty", ["", "   ", None])
    def test_no_greeting_falls_back_to_an_improvised_one(self, empty):
        content = bot.opening_messages(empty)[0]["content"]
        assert "exactly" not in content and "Greet" in content


class TestTools:
    def test_the_model_is_shown_every_published_tool(self):
        server = bot.load_agent(asked())
        schema = bot.build_tools(server)
        shown = {t.name for t in schema.standard_tools}
        assert set(server.tool_names) <= shown
        assert all(t.description for t in schema.standard_tools)

    def test_the_model_can_also_end_and_hand_over_the_call(self):
        """Two things the agent must do rather than look up.

        Neither returns a record, so neither is in the published tables. But a
        scored call is judged on whether it terminated appropriately, and an
        agent with no way to hang up fails that for a reason having nothing to
        do with the model.
        """
        shown = {t.name for t in bot.build_tools(bot.load_agent(asked())).standard_tools}
        assert {"end_call", "transfer_call"} <= shown

    def test_call_control_is_not_confused_with_the_contract(self):
        """The published tables answer lookups; these two are not lookups."""
        server = bot.load_agent(asked())
        assert not (set(bot.CALL_CONTROL) & set(server.tool_names))

    async def test_a_registered_handler_answers_from_the_contract(self):
        server = bot.load_agent(asked())
        llm = StubLLM()
        trace = bot.ToolTrace()
        bot.register_tools(llm, server, trace, lambda _reason: None)
        assert set(llm.registered) == set(server.tool_names) | set(bot.CALL_CONTROL)

        call = a_call(arguments={"phone": "2025550188"})
        await llm.registered["lookup_patient"](call)
        assert call.answers and call.answers[0]["patient_id"] == "p_1002"

    async def test_an_unknown_record_is_reported_as_a_miss(self):
        server = bot.load_agent(asked())
        llm = StubLLM()
        trace = bot.ToolTrace()
        bot.register_tools(llm, server, trace, lambda _reason: None)

        call = a_call(arguments={"phone": "4045550000"})
        await llm.registered["lookup_patient"](call)
        # A number nothing in the table resembles is answered by the contract's
        # own "no patient found" row, not by an invented patient.
        answers = call.answers
        assert "patient_id" not in answers[0]
        assert answers[0]["match"] is False
        assert server.calls[-1].matched is False
        assert trace.as_metadata()["tool_calls_matched"] == 0, "only an exact call counts as a hit"

    @pytest.mark.asyncio
    async def test_every_tool_call_is_recorded_for_the_run(self):
        """Tool evidence has to be the same shape whoever answered the call.

        The framework traces tool calls unevenly across providers, so a board
        comparing tool use cannot read it from there. This side
        of the call is ours, so it is recorded here instead.
        """
        server = bot.MockToolServer(suite="appointments")
        llm = StubLLM()
        trace = bot.ToolTrace()
        bot.register_tools(llm, server, trace, lambda _reason: None)
        await llm.registered["lookup_patient"](a_call(arguments={"phone": "2025550188"}, llm=None))
        metadata = trace.as_metadata()
        assert metadata["tool_call_count"] == 1
        assert metadata["tool_calls_matched"] == 1
        call = metadata["tool_calls"][0]
        assert call["name"] == "lookup_patient"
        assert call["arguments"] == {"phone": "2025550188"}
        assert call["output"], "the answer is the evidence; a name alone proves nothing"
        assert call["answered_ms"] >= call["requested_ms"], "a call cannot be answered before it is made"


class TestBuildRecord:
    """A phone call cannot be replayed, so the build that answered it must be recorded."""

    def test_it_names_the_configuration_a_call_cannot_be_re_run_without(self):
        server = bot.load_agent(asked())
        record = bot.build_record(
            "openai-realtime", bot.PROVIDERS["openai-realtime"], "gpt-realtime-2.1", "marin", server, asked()
        )
        # The rate is the one that silently ruins a call: these services do not
        # resample, so a wrong rate reads as a bad model rather than bad wiring.
        assert record["pipeline_sample_rate"] == bot.PROVIDERS["openai-realtime"].input_rate
        assert record["pipecat_version"] != "unknown", "the framework version is part of the agent"
        assert record["system_prompt_sha256"] and record["first_message_sha256"]
        assert "lookup_patient" in record["tools"]

    def test_a_changed_prompt_changes_the_record(self):
        server = bot.load_agent(asked())
        provider = bot.PROVIDERS["openai-realtime"]
        before = bot.build_record("openai-realtime", provider, "m", "v", server, asked())
        server.system_prompt = server.system_prompt + " Answer briefly."
        after = bot.build_record("openai-realtime", provider, "m", "v", server, asked())
        assert before["system_prompt_sha256"] != after["system_prompt_sha256"]

    def test_every_declared_disclosure_reaches_the_record(self):
        """A provider that declares an extra must actually put it on the record.

        One loop rather than a test per provider: the failure this guards against
        is a new provider added with a disclosure that never lands, which a test
        naming today's providers could not catch.
        """
        server = bot.load_agent(asked())
        for name, provider in bot.PROVIDERS.items():
            record = bot.build_record(
                name, provider, provider.default_model, provider.default_voice, server, asked()
            )
            for field in provider.discloses(asked()):
                assert record.get(field), f"{name} declares {field} but the record has no value"

    def test_a_provider_with_nothing_to_disclose_carries_no_empty_field(self):
        """Absent rather than empty.

        A provider that reasons for itself has no backend model. An empty string
        would read as a field that went unrecorded, which is a different claim.
        """
        server = bot.load_agent(asked())
        plain = bot.build_record(
            "openai-realtime", bot.PROVIDERS["openai-realtime"], "gpt-realtime-2.1", "marin", server, asked()
        )
        assert "s2s_backend_model" not in plain
        assert "aws_region" not in plain


class TestConfiguredByTheSession:
    """One image answers for every row, so the session decides what is measured."""

    def test_the_session_decides_the_provider_and_the_model(self):
        settings = bot.Settings({"s2s_provider": "gemini-live", "s2s_model": "models/x"})
        assert settings.get("s2s_provider") == "gemini-live"
        assert settings.get("s2s_model") == "models/x"

    def test_the_environment_is_the_fallback(self, monkeypatch):
        """A deployment may carry a default, and a laptop has nothing else."""
        monkeypatch.setenv("S2S_PROVIDER", "grok-realtime")
        assert bot.Settings({}).get("s2s_provider") == "grok-realtime"
        assert bot.Settings({"s2s_provider": "gemini-live"}).get("s2s_provider") == "gemini-live"

    def test_a_credential_is_never_taken_from_the_session(self, monkeypatch):
        """Credentials stay in the environment.

        A key sent with the request is copied into every log, trace and session
        record that quotes the body, so this agent reads keys from one place
        only -- and a session that supplies one must not be able to change that.
        """
        monkeypatch.setenv("OPENAI_API_KEY", "from-the-environment")
        settings = bot.Settings({"openai_api_key": "from-the-session"})
        assert settings.get("openai_api_key") != "from-the-session"
        assert bot._credential(("OPENAI_API_KEY",), "openai-realtime") == "from-the-environment"

    def test_a_scenario_variable_cannot_change_what_was_measured(self):
        """The platform flattens a scenario's own variables into the same body.

        An unfiltered read would let a fixture field decide the provider or the
        agent definition -- a scored run against the wrong contract, with
        nothing in the record saying so.
        """
        settings = bot.Settings({"agent_dir": "medicare", "s2s_voice": "ash", "caller_name": "x"})
        assert settings.get("caller_name") is None
        assert settings.get("agent_dir") == "medicare" and settings.get("s2s_voice") == "ash"

    def test_an_unset_agent_definition_is_refused(self, monkeypatch):
        monkeypatch.delenv("AGENT_DIR", raising=False)
        with pytest.raises(ValueError, match="agent_dir"):
            bot.load_agent(bot.Settings({}))

    def test_the_record_says_which_side_configured_the_call(self, monkeypatch):
        """Two rows configured differently are not obviously two rows otherwise."""
        monkeypatch.setenv("S2S_PROVIDER", "openai-realtime")
        provider = bot.PROVIDERS["openai-realtime"]
        from_session = bot.build_record(
            "openai-realtime", provider, "m", "v", bot.load_agent(asked()),
            asked(s2s_provider="openai-realtime"),
        )
        from_image = bot.build_record(
            "openai-realtime", provider, "m", "v", bot.load_agent(asked()), asked()
        )
        assert from_session["config_source"] == "session"
        assert from_image["config_source"] == "environment"

    def test_every_provider_sdk_is_loaded_before_a_call_arrives(self):
        """The provider is unknown until the session names it.

        So every SDK is imported at start-up, not the one this process will
        use -- otherwise the import lands inside the window a first response is
        timed in, and a container start reads as a slow model.
        """
        needed = {e.module for e in bot.PROVIDERS.values()} | {e.module for e in bot.TEXT_MODELS.values()}
        missing = needed - set(sys.modules)
        assert not missing, f"not pre-imported: {sorted(missing)}"

    def test_the_tracer_is_loaded_before_a_call_arrives_too(self):
        """It is imported by ``create_task``, which runs per call.

        Left to load itself it is a tenth of a second of import inside the first
        call on every worker, and several times that on a container whose page
        cache is cold -- charged to the first response of a scored call.
        """
        assert "cekura.pipecat" in sys.modules

    def test_a_record_says_which_worker_answered_and_how_many_it_had(self):
        """A worker serves many calls, and the first one is not like the rest."""
        record = bot.build_record(
            "openai-realtime", bot.PROVIDERS["openai-realtime"], "m", "v",
            bot.load_agent(asked()), asked(),
        )
        assert record["worker_instance"] == bot.INSTANCE
        assert isinstance(record["worker_call"], int)


class TestCredentialForms:
    """Bedrock's two credential forms, only one of which can reach this model."""

    def test_an_access_key_pair_signs_with_sigv4(self, monkeypatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secretpart")
        built = bot._nova_sonic("AKIAEXAMPLE", "amazon.nova-2-sonic-v1:0", "matthew", "hi", asked())
        assert built.__class__.__name__ == "AWSNovaSonicLLMService"

    def test_an_api_key_is_not_a_credential_for_this_model(self):
        """AWS excludes the bidirectional stream from bearer authentication.

        A key that opens no session must not be listed as one that does: it
        would satisfy every start-up check and fail on the first call.
        """
        assert "AWS_BEARER_TOKEN_BEDROCK" not in bot.PROVIDERS["nova-sonic"].credential_env

    def test_the_default_region_is_one_the_model_is_served_in(self):
        """Four regions serve it; a default outside them fails as a denial."""
        served = {"us-east-1", "us-west-2", "eu-north-1", "ap-northeast-1"}
        assert bot.aws_region(asked()) in served


class TestQwenRealtime:
    """The one provider whose protocol we speak ourselves."""

    def _service(self, **overrides):
        from qwen_realtime import QwenRealtimeLLMService

        return QwenRealtimeLLMService(
            api_key="k", workspace_id="ws-1", instructions="hi", **overrides
        )

    def test_the_endpoint_names_the_region_and_the_workspace(self):
        """A key authenticates against one region, so the two must agree."""
        assert "ap-southeast-1" in self._service()._url
        assert "ws-1" in self._service()._url
        assert "cn-beijing" in self._service(region="beijing")._url

    def test_an_unknown_region_is_refused(self):
        with pytest.raises(ValueError):
            self._service(region="mars")

    def test_tools_are_sent_in_the_nested_form(self):
        """Qwen takes chat-completions' shape, not the realtime protocols' flat one.

        A tool in the wrong shape is ignored rather than rejected, so the model
        would fail a scenario for having no tools rather than for anything
        about the model.
        """
        server = bot.MockToolServer(suite="appointments")
        service = self._service(tools=bot.build_tools(server))
        encoded = service._encoded_tools()
        assert encoded, "the published contract produced no tools"
        for tool in encoded:
            assert tool["type"] == "function"
            assert "name" in tool["function"], "name must sit under function"
            assert "name" not in tool, "the flat realtime shape is not accepted here"

    def test_the_two_sample_rates_differ(self):
        """It listens at 16 kHz and speaks at 24 kHz.

        One rate for both plays the model's voice at the wrong speed, which
        reads as a bad model rather than as bad wiring.
        """
        import qwen_realtime

        assert qwen_realtime.INPUT_SAMPLE_RATE == bot.PROVIDERS["qwen-realtime"].input_rate
        assert qwen_realtime.OUTPUT_SAMPLE_RATE != qwen_realtime.INPUT_SAMPLE_RATE

    def test_a_missing_workspace_is_refused(self):
        """No default: a guessed workspace fails as a DNS error, not a setting."""
        with pytest.raises(ValueError):
            bot.qwen_workspace(asked())

    def _recording(self):
        service = self._service()
        seen = {"sent": [], "pushed": []}

        async def send(event):
            seen["sent"].append(event)

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        service._send = send
        service.push_frame = push
        return service, seen

    async def test_a_tool_result_reaches_the_model_once_and_asks_for_the_reply(self):
        """The result arrives in a later context; without it the model waits forever.

        Each result is sent once, however many contexts carry it, and one reply
        is asked for after the results a context brought.
        """
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._recording()
        await service._handle_context(LLMContext([]))
        assert [e["type"] for e in seen["sent"]] == ["response.create"]
        seen["sent"].clear()

        context = LLMContext([
            {"role": "tool", "tool_call_id": "t1", "content": '{"patient_id": "p_1"}'},
            {"role": "tool", "tool_call_id": "t2", "content": "IN_PROGRESS"},
        ])
        await service._handle_context(context)
        await service._handle_context(context)
        [item, reply] = seen["sent"]
        assert item["type"] == "conversation.item.create"
        assert item["item"]["type"] == "function_call_output"
        assert (item["item"]["call_id"], item["item"]["output"]) == ("t1", '{"patient_id": "p_1"}')
        assert reply["type"] == "response.create"

    async def test_a_result_already_in_the_opening_context_is_not_sent_again(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._recording()
        context = LLMContext([{"role": "tool", "tool_call_id": "t0", "content": "{}"}])
        await service._handle_context(context)
        await service._handle_context(context)
        assert [e["type"] for e in seen["sent"]] == ["response.create"]

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        """The user context aggregator sits before this service, so downstream never reaches it."""
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._recording()
        await service._dispatch({
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "I need to reschedule.",
        })
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule."


class TestPhonicRealtime:
    """The second provider whose protocol we speak ourselves."""

    @staticmethod
    def _service(**overrides):
        from phonic_realtime import PhonicRealtimeLLMService

        provider = bot.PROVIDERS["phonic"]
        service = provider.build("k", provider.default_model, provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "interruptions": 0}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def interrupt():
            seen["interruptions"] += 1

        async def send(message):
            seen["sent"].append(message)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service.broadcast_interruption = interrupt
        service._send = send
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, PhonicRealtimeLLMService)
        return service, seen

    @staticmethod
    def _audio(text="", silent=False):
        import base64

        return {"type": "audio_chunk", "text": text,
                "audio": base64.b64encode((b"\0\0" if silent else b"\1\0") * 320).decode()}

    def test_the_configuration_names_every_setting_the_row_depends_on(self):
        """Left unnamed, the model falls back to an older one without saying so."""
        service, _ = self._service()
        config = service.config()
        assert config["phonic_model"] == "phonic_v1"
        assert config["intelligence_level"] == bot.PHONIC_INTELLIGENCE
        assert config["input_format"] == config["output_format"] == "pcm_16000"
        for key, value in bot.PHONIC_TURNS.items():
            assert config[key] == value, key

    def test_the_frameworks_settings_are_complete_and_left_in_place(self):
        """The framework keeps its own settings object on the service and checks it at start.

        Replacing it fails the first frame; leaving fields unset logs an error on every call.
        """
        from dataclasses import fields

        from pipecat.services.settings import LLMSettings
        from pipecat.utils.types import is_given

        service, _ = self._service()
        assert isinstance(service._settings, LLMSettings)
        assert service._settings.model == "phonic_v1"
        unset = [f.name for f in fields(service._settings) if f.name != "extra"
                 and not is_given(getattr(service._settings, f.name))]
        assert not unset

    async def test_only_a_close_from_the_far_end_is_an_error(self):
        errors = []

        class Closed:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        for closing, expected in ((True, 0), (False, 1)):
            service, _ = self._service()

            async def push_error(error_msg, **_kwargs):
                errors.append(error_msg)

            service.push_error = push_error
            service._websocket, service._closing = Closed(), closing
            before = len(errors)
            await service._receive()
            assert len(errors) - before == expected, closing

    def test_one_rate_each_way_matches_the_pipeline(self):
        import phonic_realtime

        assert phonic_realtime.SAMPLE_RATE == bot.PROVIDERS["phonic"].input_rate

    def test_tools_are_strict_and_optional_fields_stay_optional(self):
        """Every field required and every object closed; the optional ones accept null."""
        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        encoded = {t["tool_schema"]["function"]["name"]: t for t in service._encoded_tools()}
        specs = {spec.name: spec.parameters for spec in server.tool_specs()}
        assert set(specs) <= set(encoded)
        for name, published in specs.items():
            function = encoded[name]["tool_schema"]["function"]
            parameters = function["parameters"]
            assert function["strict"] is True
            assert parameters["additionalProperties"] is False
            assert set(parameters["required"]) == set(published["properties"])
            for field, prop in parameters["properties"].items():
                optional = field not in published.get("required", [])
                assert ("null" in prop["type"]) == optional, (name, field)
                if "enum" in prop:
                    assert (None in prop["enum"]) == optional, (name, field)

    def test_the_tool_text_says_what_omitting_means_under_strict(self):
        """The shared tool text says to omit optional fields and never send null.

        A strict model must send every field, so read literally it fills the
        field it was told to omit. Here null is how a field is left out.
        """
        import phonic_realtime

        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        specs = {spec.name: spec for spec in server.tool_specs()}
        for tool in service._encoded_tools():
            function = tool["tool_schema"]["function"]
            assert phonic_realtime._NEVER_NULL not in function["description"], function["name"]
            assert function["description"].endswith(phonic_realtime.NULL_MEANS_OMITTED)
            spec = specs.get(function["name"])
            if spec is None:
                continue  # the agent's own hang-up tools, which take no optional fields
            required = set(spec.parameters.get("required", []))
            for field, prop in function["parameters"]["properties"].items():
                assert ("send null to leave it out" in prop.get("description", "")) == (field not in required), field
        # The shared definitions every other row reads are untouched.
        assert any(phonic_realtime._NEVER_NULL in spec.description for spec in specs.values())

    def test_the_prompt_says_what_omitting_means_under_strict(self):
        # The Medicare prompt forbids null and calls a null key invalid. Under
        # strict tools, where every field must be sent, that leaves a real value
        # as the only option, so an optional field got filled.
        import phonic_realtime

        medicare = bot.MockToolServer(suite="medicare").system_prompt
        for pattern, _ in phonic_realtime.PROMPT_RULES:
            assert pattern.search(medicare), pattern.pattern
        provider = bot.PROVIDERS["phonic"]
        service = provider.build("k", provider.default_model, provider.default_voice, medicare, asked())
        sent = service.config()["system_prompt"]
        assert "Never send null" not in sent and "A key set to null is invalid" not in sent
        assert "send null: every argument must be sent, and null leaves it out." in sent
        assert "Never send None, an empty placeholder, or an invented ID as a tool argument." in sent
        # Only the rule changes, and a prompt without it goes out as written.
        assert len(sent) < len(medicare) and sent.split("# ")[1] == medicare.split("# ")[1]
        appointments = bot.MockToolServer(suite="appointments").system_prompt
        assert phonic_realtime.strict_instructions(appointments) == appointments
        assert "prompt_null_rule" in record_for("phonic")

    async def test_the_nulls_a_strict_model_sends_are_not_arguments(self):
        service, _ = self._service()
        calls = []

        async def run(function_calls):
            calls.extend(function_calls)

        service.run_function_calls = run
        await service._dispatch({"type": "tool_call", "tool_call_id": "t1", "tool_name": "route_medicare_call",
                                 "parameters": {"route_reason": "shopping", "lead_id": None}})
        assert [(c.function_name, c.arguments) for c in calls] == [("route_medicare_call", {"route_reason": "shopping"})]

    async def test_the_string_null_on_an_optional_field_is_a_field_left_out(self):
        """The service writes a strict null as the string "null", never as JSON null.

        Passed on, it reaches the tools as a value -- a ZIP code of "null" -- and
        a scorer reads it as a wrong one. On a required field it is kept: that is
        what the model said.
        """
        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        service._encoded_tools()
        route = next(spec.parameters for spec in server.tool_specs() if spec.name == "route_medicare_call")
        required = set(route["required"])
        optional = sorted(set(route["properties"]) - required)
        assert optional, "route_medicare_call has optional fields to test with"
        calls = []

        async def run(function_calls):
            calls.extend(function_calls)

        service.run_function_calls = run
        field_required = sorted(required)[0]
        await service._dispatch({"type": "tool_call", "tool_call_id": "t1", "tool_name": "route_medicare_call",
                                 "parameters": {field_required: "null", optional[0]: "null", optional[-1]: None}})
        [call] = calls
        assert call.arguments == {field_required: "null"}

    async def test_the_silence_between_replies_is_not_played(self):
        """The stream never stops; only what lies inside a reply is the agent speaking."""
        service, seen = self._service()
        await service._dispatch(self._audio(silent=True))
        assert seen["pushed"] == []
        await service._dispatch({"type": "assistant_started_speaking"})
        await service._dispatch(self._audio("Hello "))
        await service._dispatch(self._audio(silent=True))
        await service._dispatch({"type": "assistant_finished_speaking"})
        await service._dispatch(self._audio(silent=True))
        names = [name for name, _, _ in seen["pushed"]]
        assert names.count("TTSAudioRawFrame") == 2, "a pause inside a reply is part of it"
        assert names[:2] == ["LLMFullResponseStartFrame", "TTSStartedFrame"]
        assert names[-2:] == ["TTSStoppedFrame", "LLMFullResponseEndFrame"]

    async def test_speech_that_arrives_before_its_start_event_opens_the_reply(self):
        service, seen = self._service()
        await service._dispatch(self._audio("Thanks "))
        names = [name for name, _, _ in seen["pushed"]]
        assert names[:3] == ["LLMFullResponseStartFrame", "TTSStartedFrame", "TTSAudioRawFrame"]

    async def test_being_talked_over_is_the_services_call(self):
        """The caller starting to speak proposes a turn; only the service's word interrupts."""
        service, seen = self._service()
        await service._dispatch({"type": "assistant_started_speaking"})
        await service._dispatch({"type": "user_started_speaking"})
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame"] and seen["interruptions"] == 0
        await service._dispatch({"type": "interrupted_response", "text": "I can"})
        assert seen["interruptions"] == 1
        assert [name for name, _, _ in seen["pushed"]][-2:] == ["TTSStoppedFrame", "LLMFullResponseEndFrame"]
        assert not bot.PROVIDERS["phonic"].interruptions

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "input_text", "language": "en", "text": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule."

    async def test_the_opening_instruction_is_not_the_callers_speech(self):
        """The service echoes the opening user message back as caller transcription.

        Forwarded, it becomes a caller turn the caller never said, at the start of
        every call, overlapping the greeting it asked for.
        """
        service, seen = self._service()
        service._ready.set()
        opening = 'Open the call by saying exactly this, word for word, and nothing else: "Hello."'
        await service._open(opening)
        assert seen["sent"][-1] == {"type": "generate_reply", "user_message": opening}
        await service._dispatch({"type": "input_text", "language": "en", "text": opening + " "})
        assert seen["pushed"] == []
        # Only the echo is dropped: the caller saying anything, even those words, is speech.
        for text in ("I need to reschedule.", opening):
            await service._dispatch({"type": "input_text", "language": "en", "text": text})
        assert [frame.text for name, _, frame in seen["pushed"] if name == "TranscriptionFrame"] == [
            "I need to reschedule.", opening]

    async def test_a_tool_result_is_sent_once_and_never_for_a_withdrawn_call(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        context = LLMContext([
            {"role": "tool", "tool_call_id": "t1", "content": '{"patient_id": "p_1"}'},
            {"role": "tool", "tool_call_id": "t2", "content": "IN_PROGRESS"},
            {"role": "tool", "tool_call_id": "t3", "content": '{"ok": true}'},
        ])
        await service._dispatch({"type": "tool_call_interrupted", "tool_call_id": "t3", "tool_name": "x"})
        await service._handle_context(context)
        await service._handle_context(context)
        assert seen["sent"] == [{"type": "tool_call_output", "tool_call_id": "t1", "output": {"patient_id": "p_1"}}]

    async def test_the_call_opens_on_the_instruction_every_row_is_given(self):
        """Configured first, then asked to reply to the same opening turn as the other rows."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._ready.set()
        opening = bot.opening_messages("Thank you for calling.")
        await service._open(service._opening(LLMContext(opening)))
        assert seen["sent"][0]["type"] == "config"
        assert seen["sent"][1] == {"type": "generate_reply", "user_message": opening[0]["content"]}

    async def test_audio_before_the_configuration_is_accepted_is_dropped(self):
        from pipecat.frames.frames import InputAudioRawFrame

        service, seen = self._service()
        frame = InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        await service._send_audio(frame)
        service._ready.set()
        await service._send_audio(frame)
        assert [m["type"] for m in seen["sent"]] == ["audio_chunk"]


class TestDeepgramVoiceAgent:
    """Deepgram's managed pipeline, spoken directly, with its text model on our own account."""

    @staticmethod
    def _service(**overrides):
        from deepgram_voice_agent import DeepgramVoiceAgentLLMService

        provider = bot.PROVIDERS["deepgram-voice-agent"]
        service = DeepgramVoiceAgentLLMService(
            api_key="dg", think_api_key="sk-own", model=provider.default_model, voice=provider.default_voice,
            instructions="prompt",
        )
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "ran": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def send(message):
            seen["sent"].append(message)

        async def run(calls):
            seen["ran"].extend(calls)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service._send = send
        service.run_function_calls = run
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        return service, seen

    def test_the_row_builds_from_the_session_with_both_keys_from_the_environment(self, monkeypatch):
        from deepgram_voice_agent import DeepgramVoiceAgentLLMService

        monkeypatch.setenv("OPENAI_API_KEY", "sk-own")
        provider = bot.PROVIDERS["deepgram-voice-agent"]
        service = provider.build("dg", provider.default_model, provider.default_voice, "prompt", asked())
        assert isinstance(service, DeepgramVoiceAgentLLMService)
        assert service._think_api_key == "sk-own"
        monkeypatch.delenv("OPENAI_API_KEY")
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            provider.build("dg", provider.default_model, provider.default_voice, "prompt", asked())

    def test_the_settings_run_the_text_model_on_our_own_endpoint(self):
        """Deepgram's hosted copy cuts a prompt past 25,000 characters; the medicare prompt is longer."""
        medicare = bot.MockToolServer(suite="medicare").system_prompt
        assert len(medicare) > 25000
        service, _ = self._service(_instructions=medicare)
        think = service.settings()["agent"]["think"]
        assert think["provider"] == {"type": "open_ai", "model": "gpt-4.1"}
        assert think["endpoint"] == {"url": "https://api.openai.com/v1/chat/completions",
                                     "headers": {"authorization": "Bearer sk-own"}}
        assert think["prompt"] == medicare

    def test_the_settings_name_the_pipeline_and_its_rates(self):
        import deepgram_voice_agent

        service, _ = self._service()
        settings = service.settings()
        assert settings["audio"]["input"] == {"encoding": "linear16", "sample_rate": 16000}
        assert settings["audio"]["output"]["sample_rate"] == 24000
        assert settings["agent"]["listen"]["provider"]["model"] == "flux-general-en"
        assert settings["agent"]["speak"]["provider"]["model"] == "aura-2-thalia-en"
        assert deepgram_voice_agent.INPUT_RATE == bot.PROVIDERS["deepgram-voice-agent"].input_rate

    def test_tools_are_declared_without_an_endpoint_so_every_call_is_run_here(self):
        server = bot.MockToolServer(suite="appointments")
        service, _ = self._service(_tools=bot.build_tools(server))
        functions = {f["name"]: f for f in service.settings()["agent"]["think"]["functions"]}
        assert {spec.name for spec in server.tool_specs()} <= set(functions)
        assert all("endpoint" not in f for f in functions.values())

    def test_a_text_model_with_no_wired_endpoint_is_refused(self):
        from deepgram_voice_agent import split_model

        assert split_model("open_ai/gpt-4.1") == ("open_ai", "gpt-4.1")
        for bad in ("gpt-4.1", "anthropic/claude-sonnet-5"):
            with pytest.raises(ValueError):
                split_model(bad)

    async def test_the_call_opens_on_the_instruction_every_row_is_given_and_its_echo_is_not_the_caller(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service(_websocket=object())  # an open socket; sends are captured
        service._ready.set()
        service.create_task = lambda coro: coro.close()  # no keep-alive loop in a unit test
        opening = bot.opening_messages("Thank you for calling.")
        await service._open(service._opening(LLMContext(opening)))
        assert seen["sent"][0]["type"] == "Settings"
        assert seen["sent"][1] == {"type": "InjectUserMessage", "content": opening[0]["content"]}
        await service._dispatch({"type": "ConversationText", "role": "user", "content": opening[0]["content"]})
        assert seen["pushed"] == []
        await service._dispatch({"type": "ConversationText", "role": "user", "content": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        from pipecat.processors.frame_processor import FrameDirection

        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule."

    async def test_a_reply_runs_from_its_first_sound_to_audio_done(self):
        service, seen = self._service()
        await service._handle_audio(b"\1\0" * 480)
        await service._dispatch({"type": "ConversationText", "role": "assistant", "content": "Sure."})
        await service._dispatch({"type": "AgentAudioDone"})
        names = [name for name, _, _ in seen["pushed"]]
        assert names[:3] == ["LLMFullResponseStartFrame", "TTSStartedFrame", "TTSAudioRawFrame"]
        assert "TTSTextFrame" in names and names[-2:] == ["TTSStoppedFrame", "LLMFullResponseEndFrame"]
        audio = next(frame for name, _, frame in seen["pushed"] if name == "TTSAudioRawFrame")
        assert audio.sample_rate == 24000

    async def test_audio_for_a_reply_the_caller_cut_in_on_is_dropped(self):
        """The service stops on the caller's first sound; what is still in flight must not play."""
        service, seen = self._service()
        await service._dispatch({"type": "AgentStartedSpeaking"})
        await service._handle_audio(b"\1\0" * 480)
        await service._dispatch({"type": "UserStartedSpeaking"})
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame"]
        before = len(seen["pushed"])
        await service._handle_audio(b"\1\0" * 480)
        await service._dispatch({"type": "ConversationText", "role": "assistant", "content": "as I was"})
        assert len(seen["pushed"]) == before
        await service._dispatch({"type": "AgentAudioDone"})
        await service._handle_audio(b"\1\0" * 480)  # the next reply plays
        assert [name for name, _, _ in seen["pushed"]][-1] == "TTSAudioRawFrame"
        assert bot.PROVIDERS["deepgram-voice-agent"].interruptions

    async def test_a_function_call_is_run_here_and_its_result_sent_once(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service(_context=LLMContext([]))
        await service._dispatch({"type": "FunctionCallRequest", "functions": [
            {"id": "f1", "name": "lookup_patient", "arguments": '{"phone": "2025550188"}', "client_side": True},
        ]})
        [call] = seen["ran"]
        assert (call.tool_call_id, call.function_name, call.arguments) == ("f1", "lookup_patient", {"phone": "2025550188"})
        context = LLMContext([
            {"role": "tool", "tool_call_id": "f1", "content": '{"patient_id": "p_1"}'},
            {"role": "tool", "tool_call_id": "f2", "content": "IN_PROGRESS"},
        ])
        await service._handle_context(context)
        await service._handle_context(context)
        assert seen["sent"] == [{"type": "FunctionCallResponse", "id": "f1", "name": "lookup_patient",
                                 "content": '{"patient_id": "p_1"}'}]

    async def test_a_withdrawn_call_gets_no_result_and_is_reported_cancelled(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service(_context=LLMContext([]))
        reported = []

        async def cancel_tasks(predicate, reason):
            return []

        async def settle(item, run_llm=None):
            return item.tool_call_id

        async def event(name, items):
            reported.append((name, items))

        service._cancel_function_call_tasks = cancel_tasks
        service._broadcast_function_call_cancelled = settle
        service._call_event_handler = event
        await service._dispatch({"type": "FunctionCallRequest", "functions": [
            {"id": "f1", "name": "book_appointment", "arguments": "{}", "client_side": True},
        ]})
        await service._dispatch({"type": "FunctionCallCancelled", "functions": [{"id": "f1", "name": "book_appointment"}]})
        assert reported == [("on_function_calls_cancelled", ["f1"])]
        await service._handle_context(LLMContext([{"role": "tool", "tool_call_id": "f1", "content": '{"ok": true}'}]))
        assert seen["sent"] == []

    async def test_audio_before_the_settings_are_applied_is_dropped(self):
        from pipecat.frames.frames import InputAudioRawFrame

        sent = []

        class Socket:
            async def send(self, message):
                sent.append(message)

        service, _ = self._service(_websocket=Socket())
        frame = InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        await service._send_audio(frame)
        service._ready.set()
        await service._send_audio(frame)
        assert sent == [frame.audio]

    def test_the_record_says_where_the_text_model_runs(self):
        record = record_for("deepgram-voice-agent")
        assert "own OpenAI account" in record["deepgram_think"]
        assert "flux-general-en" in record["deepgram_listen"]

    @staticmethod
    def _errors(service):
        errors = []

        async def push_error(error_msg="", **_kwargs):
            errors.append(error_msg)

        service.push_error = push_error
        return errors

    async def test_a_failed_connect_is_reported_once_not_again_as_a_settings_timeout(self):
        service, seen = self._service()
        errors = self._errors(service)
        await service._open("Say the greeting.")
        assert seen["sent"] == [] and errors == []

    async def test_keepalive_ends_quietly_when_the_far_end_closed(self, monkeypatch):
        import deepgram_voice_agent
        from websockets.exceptions import ConnectionClosed

        monkeypatch.setattr(deepgram_voice_agent, "KEEPALIVE_S", 0)
        service, _ = self._service()

        async def closed(_message):
            raise ConnectionClosed(None, None)

        service._send = closed
        await service._keep_alive()  # returns rather than raising into the task

    async def test_an_abnormal_close_is_reported_with_its_code(self):
        from websockets.exceptions import ConnectionClosedError

        class Socket:
            close_code, close_reason = 1011, "internal error"

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise ConnectionClosedError(None, None)

        service, _ = self._service(_websocket=Socket())
        errors = self._errors(service)
        await service._receive()
        assert len(errors) == 1 and "code 1011" in errors[0]


class TestDeepslateRealtime:
    """The third provider whose protocol we speak ourselves, in protobuf this time."""

    @pytest.fixture(autouse=True)
    def _account(self, monkeypatch):
        monkeypatch.setenv("DEEPSLATE_VENDOR_ID", "vendor")
        monkeypatch.setenv("DEEPSLATE_ORGANIZATION_ID", "org")
        monkeypatch.setenv("ELEVENLABS_API_KEY", "el-key")

    @staticmethod
    def _service(settings=None, **overrides):
        from deepslate_realtime import DeepslateRealtimeLLMService

        provider = bot.PROVIDERS["deepslate"]
        settings = settings or asked()
        voice = settings.get("s2s_voice", provider.default_voice)
        service = provider.build("k", provider.default_model, voice, "prompt", settings)
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "interruptions": 0, "calls": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def interrupt():
            seen["interruptions"] += 1

        async def send(message):
            seen["sent"].append(message)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service.broadcast_interruption = interrupt
        service._send = send
        service.run_function_calls = run
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, DeepslateRealtimeLLMService)
        return service, seen

    @staticmethod
    def _message(**payload):
        from deepslate.core.proto import realtime_pb2 as proto

        return proto.ClientBoundMessage(**payload)

    @staticmethod
    def _vad(before, after):
        from deepslate.core.proto import realtime_pb2 as proto

        return TestDeepslateRealtime._message(vad_state_event=proto.VadStateEvent(
            from_state=proto.VadState.Value(before), to_state=proto.VadState.Value(after)))

    def test_the_session_names_every_setting_the_row_depends_on(self):
        """The protocol has no server defaults to fall back on, and the record must name each one."""
        from deepslate.core.proto import realtime_pb2 as proto

        service, _ = self._service()
        request = service.initialize_request()
        for line in (request.input_audio_line, request.output_audio_line):
            assert line.sample_rate == bot.PROVIDERS["deepslate"].input_rate
            assert line.channel_count == 1 and line.sample_format == proto.SampleFormat.SIGNED_16_BIT
        vad = request.vad_configuration
        assert vad.confidence_threshold == pytest.approx(bot.DEEPSLATE_VAD["confidence_threshold"])
        assert vad.stop_duration.nanos == bot.DEEPSLATE_VAD["stop_duration_ms"] * 1_000_000
        assert vad.backbuffer_duration.seconds == 1
        assert request.inference_configuration.temperature == pytest.approx(bot.DEEPSLATE_TEMPERATURE)
        assert request.inference_configuration.system_prompt == "prompt"
        assert not request.supports_playback_reporting
        record = record_for("deepslate")
        for key in ("deepslate_model", "deepslate_tts", "deepslate_vad", "deepslate_temperature",
                    "deepslate_playback_reporting"):
            assert record[key], key

    def test_the_default_voicing_is_the_cascade_voice(self):
        """The voicing step is part of the row, so it is one the board already measures."""
        service, _ = self._service()
        tts = service.initialize_request().tts_configuration
        assert tts.WhichOneof("provider") == "eleven_labs"
        assert tts.eleven_labs.voice_id == bot.CASCADE_TTS_VOICE == bot.PROVIDERS["deepslate"].default_voice
        assert tts.eleven_labs.model_id == bot.CASCADE_TTS_MODEL
        assert tts.eleven_labs.api_key == "el-key"

    def test_a_hosted_voice_must_be_named(self):
        """The default voice id is an ElevenLabs one, not one Deepslate hosts."""
        with pytest.raises(ValueError, match="s2s_voice"):
            self._service(asked(deepslate_tts="hosted"))
        service, _ = self._service(asked(deepslate_tts="hosted", s2s_voice="cloned-voice"))
        tts = service.initialize_request().tts_configuration
        assert tts.WhichOneof("provider") == "hosted"
        assert tts.hosted.voice_ref.voice_id == "cloned-voice"
        assert "hosted" in record_for("deepslate", deepslate_tts="hosted")["deepslate_tts"]

    def test_the_account_is_read_from_the_environment(self, monkeypatch):
        monkeypatch.delenv("DEEPSLATE_VENDOR_ID")
        with pytest.raises(ValueError, match="DEEPSLATE_VENDOR_ID"):
            self._service()

    def test_the_frameworks_settings_are_complete_and_left_in_place(self):
        from dataclasses import fields

        from pipecat.services.settings import LLMSettings
        from pipecat.utils.types import is_given

        service, _ = self._service()
        assert isinstance(service._settings, LLMSettings)
        assert service._settings.model == "opal"
        unset = [f.name for f in fields(service._settings) if f.name != "extra"
                 and not is_given(getattr(service._settings, f.name))]
        assert not unset

    def test_one_rate_each_way_matches_the_pipeline(self):
        import deepslate_realtime

        assert deepslate_realtime.SAMPLE_RATE == bot.PROVIDERS["deepslate"].input_rate

    def test_every_tool_is_declared_with_its_published_schema(self):
        from google.protobuf import json_format

        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        declared = {d.name: d for d in service.tool_definitions().tool_definitions}
        specs = {spec.name: spec for spec in server.tool_specs()}
        assert set(specs) | {"end_call", "transfer_call"} == set(declared)
        for name, spec in specs.items():
            assert declared[name].description == spec.description
            parameters = json_format.MessageToDict(declared[name].parameters)
            assert parameters["properties"] == spec.parameters["properties"], name
            assert set(parameters.get("required", [])) == set(spec.parameters.get("required", [])), name

    async def test_the_call_opens_configured_with_tools_then_speaks_first(self):
        """Configuration, then tools before any audio, then the opening every row is given."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._ready.set()
        opening = bot.opening_messages("Thank you for calling.")
        await service._open(service._opening(LLMContext(opening)))
        kinds = [m.WhichOneof("payload") for m in seen["sent"]]
        assert kinds == ["initialize_session_request", "update_tool_definitions_request", "trigger_inference"]
        assert seen["sent"][2].trigger_inference.extra_instructions == opening[0]["content"]

    async def test_audio_before_the_session_is_ready_is_dropped(self):
        from pipecat.frames.frames import InputAudioRawFrame

        service, seen = self._service()
        frame = InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        await service._send_audio(frame)
        service._ready.set()
        await service._send_audio(frame)
        await service._send_audio(frame)
        inputs = [m.user_input for m in seen["sent"]]
        assert [i.packet_id for i in inputs] == [1, 2]
        assert inputs[0].audio_data.data == frame.audio

    async def test_a_tool_call_reaches_the_pipeline_with_whole_numbers_whole(self):
        """Through the framework, so the context and the record see it; Struct floats undone."""
        from deepslate.core.proto import realtime_pb2 as proto
        from google.protobuf.struct_pb2 import Struct

        service, seen = self._service()
        parameters = Struct()
        parameters.update({"zip": 90210, "name": "Sam", "rate": 2.5, "nested": [{"n": 3}]})
        await service._dispatch(self._message(tool_call_request=proto.ToolCallRequest(
            id="t1", name="check_availability", parameters=parameters)))
        [call] = seen["calls"]
        assert (call.tool_call_id, call.function_name) == ("t1", "check_availability")
        assert call.arguments == {"zip": 90210, "name": "Sam", "rate": 2.5, "nested": [{"n": 3}]}
        assert isinstance(call.arguments["zip"], int)

    async def test_a_tool_result_is_sent_once_as_a_string(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        context = LLMContext([
            {"role": "tool", "tool_call_id": "t1", "content": '{"patient_id": "p_1"}'},
            {"role": "tool", "tool_call_id": "t2", "content": "IN_PROGRESS"},
        ])
        await service._handle_context(context)
        await service._handle_context(context)
        [message] = seen["sent"]
        assert message.tool_call_response.id == "t1"
        assert message.tool_call_response.result == '{"patient_id": "p_1"}'

    async def test_the_services_detector_decides_the_callers_turn(self):
        service, seen = self._service()
        await service._dispatch(self._vad("SILENCE", "SPEECH_STARTING"))
        await service._dispatch(self._vad("SPEECH_STARTING", "SILENCE"))
        assert seen["broadcast"] == [], "a false start is not a turn"
        await service._dispatch(self._vad("SPEECH_STARTING", "SPEECH"))
        await service._dispatch(self._vad("SPEECH", "SPEECH_ENDING"))
        await service._dispatch(self._vad("SPEECH_ENDING", "SPEECH"))
        await service._dispatch(self._vad("SPEECH", "SPEECH_ENDING"))
        await service._dispatch(self._vad("SPEECH_ENDING", "SILENCE"))
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]
        assert bot.PROVIDERS["deepslate"].turns == "provider"

    async def test_being_talked_over_is_the_services_call_and_only_mid_reply(self):
        """The service clears playback whenever the caller starts; only a live reply is interrupted."""
        from deepslate.core.proto import realtime_pb2 as proto

        service, seen = self._service()
        await service._dispatch(self._message(playback_clear_buffer=proto.PlaybackClearBuffer()))
        assert seen["interruptions"] == 0
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=0)))
        await service._dispatch(self._message(playback_clear_buffer=proto.PlaybackClearBuffer()))
        assert seen["interruptions"] == 1
        assert [name for name, _, _ in seen["pushed"]][-2:] == ["TTSStoppedFrame", "LLMFullResponseEndFrame"]
        assert not bot.PROVIDERS["deepslate"].interruptions

    async def test_a_reply_still_playing_after_response_end_can_be_talked_over(self):
        """response_end is the end of generation; most of the reply has yet to play when it arrives."""
        from deepslate.core.proto import realtime_pb2 as proto
        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=0)))
        await service._dispatch(self._message(model_audio_chunk=proto.ModelAudioChunk(
            audio=proto.AudioData(data=b"\1\0" * 160), turn_id=0)))
        await service.process_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await service._dispatch(self._message(response_end=proto.ResponseEnd(turn_id=0)))
        # Generated, still playing: the caller's barge-in clears it.
        await service._dispatch(self._message(playback_clear_buffer=proto.PlaybackClearBuffer()))
        assert seen["interruptions"] == 1
        # Played out: the service's clear-buffer for the caller's next turn cuts nothing.
        await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await service._dispatch(self._message(playback_clear_buffer=proto.PlaybackClearBuffer()))
        assert seen["interruptions"] == 1
        assert "generated or still playing" in record_for("deepslate")["deepslate_barge_in"]

    async def test_audio_still_in_flight_for_a_cut_reply_does_not_reopen_it(self):
        from deepslate.core.proto import realtime_pb2 as proto

        def chunk(**turn):
            return self._message(model_audio_chunk=proto.ModelAudioChunk(audio=proto.AudioData(data=b"\1\0"), **turn))

        service, seen = self._service()
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=0)))
        await service._dispatch(self._message(playback_clear_buffer=proto.PlaybackClearBuffer()))
        before = len(seen["pushed"])
        await service._dispatch(chunk(turn_id=0))
        await service._dispatch(chunk())
        assert len(seen["pushed"]) == before
        # The next reply plays as usual.
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=1)))
        await service._dispatch(chunk())
        assert [name for name, _, _ in seen["pushed"][before:]] == [
            "LLMFullResponseStartFrame", "TTSStartedFrame", "TTSAudioRawFrame"]

    async def test_a_reply_is_bracketed_and_carries_its_words_and_audio(self):
        from deepslate.core.proto import realtime_pb2 as proto

        service, seen = self._service()
        await service._dispatch(self._message(model_text_fragment=proto.ModelTextFragment(text="Hello ")))
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=0)))
        await service._dispatch(self._message(model_audio_chunk=proto.ModelAudioChunk(
            audio=proto.AudioData(data=b"\1\0" * 160))))
        await service._dispatch(self._message(response_end=proto.ResponseEnd(turn_id=0)))
        names = [name for name, _, _ in seen["pushed"]]
        assert names == ["LLMFullResponseStartFrame", "TTSStartedFrame", "TTSTextFrame", "TTSAudioRawFrame",
                         "TTSStoppedFrame", "LLMFullResponseEndFrame"]
        audio = next(frame for name, _, frame in seen["pushed"] if name == "TTSAudioRawFrame")
        assert audio.sample_rate == bot.PROVIDERS["deepslate"].input_rate

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        from deepslate.core.proto import realtime_pb2 as proto
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch(self._message(user_transcription_result=proto.UserTranscriptionResult(
            turn_id=1, text="I need to reschedule.", language="en")))
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule."

    async def test_words_reach_the_record_only_once_their_reply_makes_a_sound(self):
        """The text leads the voice; a reply hung up on or talked over before its audio leaves no words."""
        from deepslate.core.proto import realtime_pb2 as proto

        def text(words, **turn):
            return self._message(model_text_fragment=proto.ModelTextFragment(text=words, **turn))

        def chunk(**turn):
            return self._message(model_audio_chunk=proto.ModelAudioChunk(audio=proto.AudioData(data=b"\1\0"), **turn))

        def words():
            return [f.text for name, _, f in seen["pushed"] if name == "TTSTextFrame"]

        service, seen = self._service()
        # Talked over before its first sound: its words are dropped with it.
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=0)))
        await service._dispatch(text("Let me check."))
        await service._dispatch(self._message(playback_clear_buffer=proto.PlaybackClearBuffer()))
        await service._dispatch(chunk(turn_id=0))
        assert words() == []
        # A reply whose audio never comes -- hung up on after a goodbye tool -- has no words.
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=1)))
        await service._dispatch(text("Thank you, "))
        await service._dispatch(text("goodbye."))
        await service._dispatch(self._message(response_end=proto.ResponseEnd(turn_id=1)))
        assert words() == []
        # The next reply's held words come out just ahead of its first audio; the
        # silent reply 1's words are not carried into it.
        await service._dispatch(self._message(response_begin=proto.ResponseBegin(turn_id=2)))
        await service._dispatch(text("Sure, "))
        before = len(seen["pushed"])
        await service._dispatch(chunk())
        await service._dispatch(text("one moment."))
        assert [name for name, _, _ in seen["pushed"][before:]] == ["TTSTextFrame", "TTSAudioRawFrame", "TTSTextFrame"]
        assert words() == ["Sure, ", "one moment."]

    async def test_a_close_from_the_far_end_is_an_error_and_not_retried(self):
        errors = []

        class Closed:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        for closing, expected in ((True, 0), (False, 1)):
            service, _ = self._service()

            async def push_error(error_msg, **_kwargs):
                errors.append(error_msg)

            service.push_error = push_error
            service._websocket, service._closing = Closed(), closing
            before = len(errors)
            await service._receive()
            assert len(errors) - before == expected, closing

    async def test_a_reply_begun_after_teardown_never_reaches_the_record(self):
        """A reply the service starts during the close handshake was never heard."""
        from deepslate.core.proto import realtime_pb2 as proto

        late = [self._message(response_begin=proto.ResponseBegin(turn_id=9)).SerializeToString(),
                self._message(model_text_fragment=proto.ModelTextFragment(text="Goodbye")).SerializeToString()]

        class Closing:
            def __aiter__(self):
                return self

            async def __anext__(self):
                if not late:
                    raise StopAsyncIteration
                return late.pop(0)

        service, seen = self._service()
        service._websocket, service._closing = Closing(), True
        await service._receive()
        assert seen["pushed"] == []


class TestAzureRealtime:
    """The fourth provider whose protocol we speak ourselves: Voice Live's flat realtime shape."""

    @pytest.fixture(autouse=True)
    def _resource(self, monkeypatch):
        monkeypatch.setenv("AZURE_VOICE_ENDPOINT", "https://resource.services.ai.azure.com/")

    @staticmethod
    def _service(**overrides):
        from azure_realtime import AzureRealtimeLLMService

        provider = bot.PROVIDERS["azure-realtime"]
        service = provider.build("k", provider.default_model, provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "calls": [], "usage": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def send(event):
            seen["sent"].append(event)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def usage(tokens):
            seen["usage"].append(tokens)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service._send = send
        service.run_function_calls = run
        service.start_llm_usage_metrics = usage
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                     "stop_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, AzureRealtimeLLMService)
        return service, seen

    @staticmethod
    def _audio(response="r1", item="i1", size=4800):
        import base64

        return {"type": "response.audio.delta", "response_id": response, "item_id": item, "content_index": 0,
                "delta": base64.b64encode(b"\1\0" * (size // 2)).decode()}

    @staticmethod
    def _words(seen):
        return [frame.text for name, _, frame in seen["pushed"] if name == "TTSTextFrame"]

    def test_the_session_names_every_setting_the_row_depends_on(self):
        import azure_realtime

        service, _ = self._service()
        session = service.session()
        assert session["voice"] == {"type": "azure-realtime-native", "name": "ava"}
        assert session["input_audio_format"] == session["output_audio_format"] == "pcm16"
        assert session["input_audio_sampling_rate"] == bot.PROVIDERS["azure-realtime"].input_rate
        assert azure_realtime.SAMPLE_RATE == bot.PROVIDERS["azure-realtime"].input_rate
        assert session["turn_detection"] == bot.AZURE_TURN_DETECTION
        assert session["turn_detection"]["type"] == "azure_semantic_vad"
        assert session["input_audio_transcription"] == bot.AZURE_TRANSCRIPTION
        assert session["instructions"] == "prompt"
        record = record_for("azure-realtime")
        for key in ("azure_api_version", "azure_turn_detection", "azure_caller_transcription",
                    "azure_noise_suppression", "azure_echo_cancellation"):
            assert record[key], key
        assert record["azure_api_version"] == azure_realtime.API_VERSION

    def test_the_session_url_is_the_resources_at_the_pinned_version(self):
        import azure_realtime

        service, _ = self._service()
        assert service._url == (
            f"wss://resource.services.ai.azure.com/voice-live/realtime"
            f"?api-version={azure_realtime.API_VERSION}&model=azure-realtime"
        )
        assert azure_realtime.realtime_url("wss://r.example/", "m") == azure_realtime.realtime_url("https://r.example", "m")

    def test_the_resource_is_read_from_the_environment(self, monkeypatch):
        monkeypatch.delenv("AZURE_VOICE_ENDPOINT")
        with pytest.raises(ValueError, match="AZURE_VOICE_ENDPOINT"):
            self._service()

    def test_every_tool_is_declared_flat_with_its_published_schema(self):
        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        declared = {tool["name"]: tool for tool in service.session()["tools"]}
        specs = {spec.name: spec for spec in server.tool_specs()}
        assert set(specs) | {"end_call", "transfer_call"} == set(declared)
        for name, spec in specs.items():
            assert declared[name]["type"] == "function" and "function" not in declared[name]
            assert declared[name]["description"] == spec.description
            assert declared[name]["parameters"]["properties"] == spec.parameters["properties"], name

    async def test_the_call_opens_configured_with_tools_then_speaks_first(self):
        """The opening reply is asked for only once the session has accepted the tools."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        server = bot.MockToolServer(suite="appointments")
        service, seen = self._service()
        service.create_task = asyncio.ensure_future
        opening = bot.opening_messages("Thank you for calling.")
        await service._handle_context(LLMContext(opening, tools=bot.build_tools(server)))
        await asyncio.sleep(0)
        assert [event["type"] for event in seen["sent"]] == ["session.update"]
        assert seen["sent"][0]["session"]["tools"]
        await service._dispatch({"type": "session.updated", "session": {}})
        await service._open_task
        assert [event["type"] for event in seen["sent"]] == [
            "session.update", "conversation.item.create", "response.create"]
        item = seen["sent"][1]["item"]
        assert item["role"] == "user" and item["content"][0]["text"] == opening[0]["content"]

    async def test_audio_before_the_session_has_its_tools_is_dropped(self):
        from pipecat.frames.frames import InputAudioRawFrame

        service, seen = self._service()
        frame = InputAudioRawFrame(audio=b"\0\0" * 240, sample_rate=24000, num_channels=1)
        await service._send_audio(frame)
        assert seen["sent"] == []
        service._open_task = asyncio.get_running_loop().create_future()
        service._open_task.set_result(None)
        await service._send_audio(frame)
        assert [event["type"] for event in seen["sent"]] == ["input_audio_buffer.append"]

    async def test_a_tool_call_reaches_the_pipeline_and_its_result_resumes_the_reply_once(self):
        """Two calls in one response: one reply, asked for after both results and the response's close."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        for call_id, name in (("c1", "lookup_patient"), ("c2", "check_availability")):
            await service._dispatch({"type": "response.output_item.added", "response_id": "r1",
                                     "item": {"type": "function_call", "call_id": call_id, "name": name}})
        for call_id, name in (("c1", "lookup_patient"), ("c2", "check_availability")):
            await service._dispatch({"type": "response.function_call_arguments.done", "call_id": call_id,
                                     "name": name, "arguments": '{"patient_id": "p_1"}'})
        assert [(c.tool_call_id, c.function_name, c.arguments) for c in seen["calls"]] == [
            ("c1", "lookup_patient", {"patient_id": "p_1"}), ("c2", "check_availability", {"patient_id": "p_1"})]

        one = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                          {"role": "tool", "tool_call_id": "c2", "content": "IN_PROGRESS"}])
        await service._handle_context(one)
        await service._handle_context(one)
        both = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                           {"role": "tool", "tool_call_id": "c2", "content": '{"slots": []}'}])
        await service._handle_context(both)
        kinds = [event["type"] for event in seen["sent"]]
        assert kinds == ["conversation.item.create", "conversation.item.create"], "the response is still open"
        assert [event["item"]["call_id"] for event in seen["sent"]] == ["c1", "c2"]
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [event["type"] for event in seen["sent"]][-1] == "response.create"
        assert [event["type"] for event in seen["sent"]].count("response.create") == 1

    async def test_the_services_detector_decides_the_callers_turn(self):
        service, seen = self._service()
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service._dispatch({"type": "input_audio_buffer.speech_stopped"})
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]
        provider = bot.PROVIDERS["azure-realtime"]
        assert provider.turns == "provider" and provider.interruptions

    async def test_a_cut_reply_is_truncated_at_what_was_delivered(self):
        """The service is told how much was heard, and audio still in flight does not reopen the reply."""
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio(size=4800))  # 100 ms at 24 kHz
        service._audio_started_ms -= 5000  # long since started: delivery is the bound
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        [truncate] = [event for event in seen["sent"] if event["type"] == "conversation.item.truncate"]
        assert (truncate["item_id"], truncate["content_index"], truncate["audio_end_ms"]) == ("i1", 0, 100)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        before = len(seen["pushed"])
        await service._dispatch(self._audio())
        await service._dispatch({"type": "response.audio_transcript.delta", "response_id": "r1", "delta": "late"})
        assert [name for name, _, _ in seen["pushed"][before:]] == []
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
        # The next reply plays as usual.
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch(self._audio(response="r2", item="i2"))
        assert [name for name, _, _ in seen["pushed"]][-3:] == [
            "LLMFullResponseStartFrame", "TTSStartedFrame", "TTSAudioRawFrame"]

    async def test_a_reply_heard_to_the_end_is_not_truncated_later(self):
        from pipecat.frames.frames import BotStoppedSpeakingFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch(self._audio())
        await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        assert not [event for event in seen["sent"] if event["type"] == "conversation.item.truncate"]

    async def test_words_reach_the_record_only_once_their_reply_makes_a_sound(self):
        """The text leads the voice; a reply that never makes a sound leaves no words."""
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.audio_transcript.delta", "response_id": "r1", "delta": "Goodbye."})
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert self._words(seen) == []
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch({"type": "response.audio_transcript.delta", "response_id": "r2", "delta": "Sure, "})
        before = len(seen["pushed"])
        await service._dispatch(self._audio(response="r2"))
        await service._dispatch({"type": "response.audio_transcript.delta", "response_id": "r2", "delta": "one moment."})
        assert [name for name, _, _ in seen["pushed"][before:]] == [
            "TTSStartedFrame", "TTSTextFrame", "TTSAudioRawFrame", "TTSTextFrame"]
        assert self._words(seen) == ["Sure, ", "one moment."]
        audio = next(frame for name, _, frame in seen["pushed"] if name == "TTSAudioRawFrame")
        assert audio.sample_rate == bot.PROVIDERS["azure-realtime"].input_rate

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "conversation.item.input_audio_transcription.completed",
                                 "item_id": "u1", "transcript": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule."
        assert bot.PROVIDERS["azure-realtime"].caller_transcription == "asked"

    async def test_each_replys_usage_is_reported_in_the_frameworks_names(self):
        """Gross of the cache, audio apart from text, as the price table reads it."""
        service, seen = self._service()
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed", "usage": {
            "total_tokens": 600, "input_tokens": 456, "output_tokens": 144,
            "input_token_details": {"cached_tokens": 320, "text_tokens": 400, "audio_tokens": 56,
                                    "cached_tokens_details": {"text_tokens": 300, "audio_tokens": 20}},
            "output_token_details": {"text_tokens": 24, "audio_tokens": 120}}}})
        [tokens] = seen["usage"]
        assert (tokens.prompt_tokens, tokens.completion_tokens, tokens.total_tokens) == (456, 144, 600)
        assert (tokens.cache_read_input_tokens, tokens.input_audio_tokens) == (320, 56)
        assert (tokens.output_audio_tokens, tokens.cache_read_input_audio_tokens) == (120, 20)

    async def test_a_close_from_the_far_end_is_an_error_and_not_retried(self):
        errors = []

        class Closed:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        for closing, expected in ((True, 0), (False, 1)):
            service, _ = self._service()

            async def push_error(error_msg, **_kwargs):
                errors.append(error_msg)

            service.push_error = push_error
            service._websocket, service._closing = Closed(), closing
            before = len(errors)
            await service._receive()
            assert len(errors) - before == expected, closing

    async def test_a_reply_begun_after_teardown_never_reaches_the_record(self):
        import json

        late = [json.dumps({"type": "response.created", "response": {"id": "r9"}}), json.dumps(self._audio("r9"))]

        class Closing:
            def __aiter__(self):
                return self

            async def __anext__(self):
                if not late:
                    raise StopAsyncIteration
                return late.pop(0)

        service, seen = self._service()
        service._websocket, service._closing = Closing(), True
        await service._receive()
        assert seen["pushed"] == []


class TestFishRealtime:
    """Realtime1-Mini: OpenAI's GA realtime shape, with a server that resumes its own reply after a tool."""

    @staticmethod
    def _service(voice=None, **overrides):
        from fish_realtime import FishRealtimeLLMService

        provider = bot.PROVIDERS["fish-realtime"]
        service = provider.build("k", provider.default_model, voice or provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "calls": [], "errors": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def send(event):
            seen["sent"].append(event)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def push_error(error_msg, **_kwargs):
            seen["errors"].append(error_msg)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service._send = send
        service.run_function_calls = run
        service.push_error = push_error
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                     "stop_processing_metrics", "stop_all_metrics", "start_llm_usage_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, FishRealtimeLLMService)
        return service, seen

    @staticmethod
    def _audio(response="r1", size=4800):
        import base64

        return {"type": "response.output_audio.delta", "response_id": response, "item_id": "i1", "content_index": 0,
                "delta": base64.b64encode(b"\1\0" * (size // 2)).decode()}

    @staticmethod
    def _words(delta, response="r1"):
        return {"type": "response.output_audio_transcript.delta", "response_id": response, "delta": delta}

    def test_the_session_names_every_setting_the_row_depends_on(self):
        import fish_realtime

        provider = bot.PROVIDERS["fish-realtime"]
        service, _ = self._service()
        assert service._url == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
        session = service.session()
        assert session["type"] == "realtime" and session["instructions"] == "prompt"
        audio = session["audio"]
        assert audio["input"]["format"] == audio["output"]["format"] == {"type": "audio/pcm", "rate": provider.input_rate}
        assert fish_realtime.SAMPLE_RATE == provider.input_rate == 24000
        assert audio["input"]["turn_detection"] == fish_realtime.TURN_DETECTION
        assert audio["input"]["transcription"] == {} and provider.caller_transcription == "asked"
        assert session["fish"] == {"clock": "wall", "language": "auto"}
        record = record_for("fish-realtime")
        for key in ("fish_endpoint", "fish_turn_detection", "fish_settings", "fish_caller_transcription",
                    "fish_tool_results"):
            assert record[key], key
        assert provider.turns == "provider" and provider.interruptions and provider.results == "immediate"

    def test_only_a_fish_voice_id_is_sent_as_the_voice(self):
        """The service ignores any other value, so sending one would put a voice on the record nobody heard."""
        for voice, sent in (("default", None), ("alloy", None), ("0" * 32, "0" * 32)):
            service, _ = self._service(voice=voice)
            assert service.session()["audio"]["output"].get("voice") == sent

    def test_every_tool_is_declared_flat_with_its_published_schema(self):
        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        declared = {tool["name"]: tool for tool in service.session()["tools"]}
        specs = {spec.name: spec for spec in server.tool_specs()}
        assert set(specs) | {"end_call", "transfer_call"} == set(declared)
        for name, spec in specs.items():
            assert declared[name]["type"] == "function" and "function" not in declared[name]
            assert declared[name]["parameters"]["properties"] == spec.parameters["properties"], name

    async def test_the_call_opens_after_the_servers_hello_then_speaks_first(self):
        """Nothing is sent before ``session.created``, and the opening reply waits for the tools to be accepted."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        server = bot.MockToolServer(suite="appointments")
        service, seen = self._service(runtime_record={})
        service.create_task = asyncio.ensure_future
        opening = bot.opening_messages("Thank you for calling.")
        await service._handle_context(LLMContext(opening, tools=bot.build_tools(server)))
        await asyncio.sleep(0)
        assert seen["sent"] == []
        await service._dispatch({"type": "session.created", "session": {"id": "sess_1"}})
        assert service.runtime_record == {"fish_session_id": "sess_1"}
        await asyncio.sleep(0.01)
        assert [event["type"] for event in seen["sent"]] == ["session.update"]
        assert seen["sent"][0]["session"]["tools"]
        await service._dispatch({"type": "session.updated", "session": {}})
        await service._open_task
        assert [event["type"] for event in seen["sent"]] == [
            "session.update", "conversation.item.create", "response.create"]
        item = seen["sent"][1]["item"]
        assert item["role"] == "user" and item["content"][0]["text"] == opening[0]["content"]

    async def test_audio_before_the_session_has_its_tools_is_dropped(self):
        from pipecat.frames.frames import InputAudioRawFrame

        service, seen = self._service()
        frame = InputAudioRawFrame(audio=b"\0\0" * 240, sample_rate=24000, num_channels=1)
        await service._send_audio(frame)
        assert seen["sent"] == []
        service._open_task = asyncio.get_running_loop().create_future()
        service._open_task.set_result(None)
        await service._send_audio(frame)
        assert [event["type"] for event in seen["sent"]] == ["input_audio_buffer.append"]

    async def test_a_tool_result_is_sent_once_and_asks_for_no_reply(self):
        """The service continues by itself, so a ``response.create`` here would be a second request."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        for call_id, name in (("c1", "lookup_patient"), ("c2", "check_availability")):
            await service._dispatch({"type": "response.output_item.added", "response_id": "r1",
                                     "item": {"type": "function_call", "call_id": call_id, "name": name}})
            await service._dispatch({"type": "response.function_call_arguments.done", "call_id": call_id,
                                     "name": name, "arguments": '{"patient_id": "p_1"}'})
        assert [(c.tool_call_id, c.function_name, c.arguments) for c in seen["calls"]] == [
            ("c1", "lookup_patient", {"patient_id": "p_1"}), ("c2", "check_availability", {"patient_id": "p_1"})]
        one = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                          {"role": "tool", "tool_call_id": "c2", "content": "IN_PROGRESS"}])
        await service._handle_context(one)
        await service._handle_context(one)
        both = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                           {"role": "tool", "tool_call_id": "c2", "content": {"slots": []}}])
        await service._handle_context(both)
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"] * 2
        assert [event["item"] for event in seen["sent"]] == [
            {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'},
            {"type": "function_call_output", "call_id": "c2", "output": '{"slots": []}'}]

    async def test_the_services_detector_decides_the_callers_turn(self):
        service, seen = self._service()
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service._dispatch({"type": "input_audio_buffer.speech_stopped"})
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]

    async def test_a_cut_reply_stays_cut_and_the_next_one_plays(self):
        """The server trims its own history, so nothing is sent back about what was heard."""
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio())
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        before = len(seen["pushed"])
        await service._dispatch(self._audio())
        await service._dispatch(self._words("late"))
        assert seen["pushed"][before:] == [] and seen["sent"] == []
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch(self._audio("r2"))
        assert [name for name, _, _ in seen["pushed"]][-3:] == [
            "LLMFullResponseStartFrame", "TTSStartedFrame", "TTSAudioRawFrame"]

    async def test_words_reach_the_record_only_once_their_reply_makes_a_sound(self):
        service, seen = self._service()
        await service._dispatch(self._words("Goodbye."))
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch(self._words("Sure, ", "r2"))
        assert not [name for name, _, _ in seen["pushed"] if name == "TTSTextFrame"]
        await service._dispatch(self._audio("r2"))
        await service._dispatch(self._words("one moment.", "r2"))
        assert [frame.text for name, _, frame in seen["pushed"] if name == "TTSTextFrame"] == ["Sure, ", "one moment."]

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "conversation.item.input_audio_transcription.failed",
                                 "item_id": "u0", "error": {"code": "transcription_failed"}})
        await service._dispatch({"type": "conversation.item.input_audio_transcription.completed",
                                 "item_id": "u1", "transcript": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule." and seen["errors"] == []

    async def test_service_failures_are_errors(self):
        service, seen = self._service()
        await service._dispatch({"type": "error", "error": {"code": "no_free_session"}})
        await service._dispatch({"type": "response.done", "response": {
            "id": "r1", "status": "failed", "status_details": {"error": {"code": "response_failed"}}}})
        assert ["no_free_session" in seen["errors"][0], "response_failed" in seen["errors"][1]] == [True, True]

        class Closed:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        for closing, expected in ((True, 0), (False, 1)):
            service, seen = self._service(_websocket=Closed(), _closing=closing)
            await service._receive()
            assert len(seen["errors"]) == expected, closing


class TestPolyAIRealtime:
    """Dialog-RSN-1: OpenAI's GA realtime shape, speaking in the vendor's own server-side voice."""

    @staticmethod
    def _service(**overrides):
        from polyai_realtime import PolyAIRealtimeLLMService

        provider = bot.PROVIDERS["polyai-dialog"]
        service = provider.build("k", provider.default_model, provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "calls": [], "usage": [], "interruptions": 0}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def interrupt():
            seen["interruptions"] += 1

        async def send(event):
            seen["sent"].append(event)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def usage(tokens):
            seen["usage"].append(tokens)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service.broadcast_interruption = interrupt
        service._send = send
        service.run_function_calls = run
        service.start_llm_usage_metrics = usage
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                     "stop_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, PolyAIRealtimeLLMService)
        return service, seen

    @staticmethod
    def _text(seen):
        return [frame.text for name, _, frame in seen["pushed"] if name == "TTSTextFrame"]

    @staticmethod
    def _sent(seen, kind):
        return [event for event in seen["sent"] if event["type"] == kind]

    @staticmethod
    def _audio(response_id, ms):
        """An audio delta carrying ``ms`` of 24 kHz 16-bit silence."""
        import base64

        import polyai_realtime

        audio = bytes(int(polyai_realtime.OUTPUT_SAMPLE_RATE * ms / 1000) * 2)
        return {"type": "response.output_audio.delta", "response_id": response_id,
                "delta": base64.b64encode(audio).decode()}

    @staticmethod
    def _words(response_id, text):
        return {"type": "response.output_audio_transcript.delta", "response_id": response_id, "delta": text}

    def test_the_session_sends_only_fields_the_service_accepts(self):
        """A field outside the service's schema makes it refuse the whole update."""
        import polyai_realtime

        service, _ = self._service()
        session = service.session()
        assert set(session) == {"type", "model", "output_modalities", "instructions", "audio"}
        assert session["output_modalities"] == ["audio"]
        assert session["audio"] == {"input": {
            "format": {"type": "audio/pcm", "rate": bot.PROVIDERS["polyai-dialog"].input_rate},
            "turn_detection": {"type": "server_vad", "create_response": True},
        }}
        assert polyai_realtime.SAMPLE_RATE == bot.PROVIDERS["polyai-dialog"].input_rate

    def test_the_prompt_is_the_one_every_row_gets(self):
        import polyai_realtime

        service, _ = self._service()
        assert service.session()["instructions"] == "prompt"
        record = record_for("polyai-dialog")
        assert "prompt_addendum" not in record and "prompt_addendum_sha256" not in record
        for key in ("polyai_endpoint", "polyai_turn_detection", "tts", "tool_schema", "polyai_playback_reporting"):
            assert record[key], key
        assert record["polyai_endpoint"] == polyai_realtime.DEFAULT_URL

    def test_the_endpoint_can_be_moved_by_the_environment_only(self, monkeypatch):
        import polyai_realtime

        assert bot.polyai_url(asked(polyai_realtime_url="wss://elsewhere")) == polyai_realtime.DEFAULT_URL
        monkeypatch.setenv("POLYAI_REALTIME_URL", "wss://api.us.poly.ai/v1/realtime")
        service, _ = self._service()
        assert service._url == "wss://api.us.poly.ai/v1/realtime"

    def test_the_voice_is_the_vendors_own(self):
        provider = bot.PROVIDERS["polyai-dialog"]
        record = record_for("polyai-dialog")
        assert record["s2s_voice"] == provider.default_voice == "service default"
        assert "ElevenLabs" not in record["tts"]
        assert {key for key, p in bot.PROVIDERS.items() if p.reports_playback} == {"polyai-dialog", "rime-prism"}

    def test_every_tool_is_sent_as_published(self):
        """No spoken argument and no ``poly_speech``: whether to speak while a tool runs is the model's call."""
        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        declared = {tool["name"]: tool for tool in service.session()["tools"]}
        specs = {spec.name: spec for spec in server.tool_specs()}
        assert set(specs) | {"end_call", "transfer_call"} == set(declared)
        for name, tool in declared.items():
            assert set(tool) == {"type", "name", "description", "parameters"}, name
            if name in specs:
                assert tool["parameters"]["properties"] == specs[name].parameters["properties"], name
                assert tool["parameters"].get("required", []) == list(specs[name].parameters.get("required", [])), name

    async def test_the_call_opens_configured_with_tools_then_speaks_first(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        server = bot.MockToolServer(suite="appointments")
        service, seen = self._service()
        service.create_task = asyncio.ensure_future
        opening = bot.opening_messages("Thank you for calling.")
        await service._handle_context(LLMContext(opening, tools=bot.build_tools(server)))
        await asyncio.sleep(0)
        assert [event["type"] for event in seen["sent"]] == ["session.update"]
        assert seen["sent"][0]["session"]["tools"]
        await service._dispatch({"type": "session.updated", "session": {}})
        await service._open_task
        assert [event["type"] for event in seen["sent"]] == [
            "session.update", "conversation.item.create", "response.create"]
        item = seen["sent"][1]["item"]
        assert item["role"] == "user" and item["content"][0]["text"] == opening[0]["content"]

    async def test_the_reply_is_the_services_audio_with_its_words_alongside(self):
        """Words that arrive before the reply's first sound wait for it."""
        import polyai_realtime

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._words("r1", "Sure, "))
        assert not self._text(seen), "held until the reply makes a sound"
        await service._dispatch(self._audio("r1", 100))
        await service._dispatch(self._words("r1", "one moment."))
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [name for name, _, _ in seen["pushed"]] == [
            "LLMFullResponseStartFrame", "TTSStartedFrame", "TTSTextFrame", "TTSAudioRawFrame", "TTSTextFrame",
            "TTSStoppedFrame", "LLMFullResponseEndFrame"]
        assert self._text(seen) == ["Sure, ", "one moment."]
        [audio] = [frame for name, _, frame in seen["pushed"] if name == "TTSAudioRawFrame"]
        assert audio.sample_rate == polyai_realtime.OUTPUT_SAMPLE_RATE == 24000

    async def test_words_of_a_reply_that_never_made_a_sound_never_reach_the_record(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._words("r1", "Never heard."))
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
        assert not self._text(seen)

    async def test_a_line_said_while_a_tool_runs_is_the_responses_own_speech(self):
        """One response carries the call and the line; the tool sees only its arguments."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.output_item.added", "response_id": "r1",
                                 "item": {"type": "function_call", "call_id": "c1", "name": "lookup_patient"}})
        await service._dispatch(self._words("r1", "Let me check that."))
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                 "call_id": "c1", "name": "lookup_patient", "arguments": '{"patient_id": "p_1"}'})
        await service._dispatch(self._audio("r1", 100))
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        [call] = seen["calls"]
        assert (call.function_name, call.arguments) == ("lookup_patient", {"patient_id": "p_1"})
        assert self._text(seen) == ["Let me check that."]

    async def test_a_line_the_service_did_not_voice_is_not_invented(self):
        """The voice is the vendor's: words it left silent stay silent, and the tool still runs."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._words("r1", "Thanks for calling, goodbye."))
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                 "call_id": "c1", "name": "end_call", "arguments": "{}"})
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert not self._text(seen)
        assert seen["calls"][0].arguments == {}

    async def test_a_result_is_answered_once_the_response_that_asked_closes(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.output_item.added", "response_id": "r1",
                                 "item": {"type": "function_call", "call_id": "c1", "name": "lookup_patient"}})
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                 "call_id": "c1", "name": "lookup_patient", "arguments": "{}"})
        result = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'}])
        await service._handle_context(result)
        await service._handle_context(result)
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"], "the response is still open"
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create", "response.create"]

    async def test_a_closing_tool_asks_for_no_reply_and_closes_on_its_own_response(self):
        """The goodbye is said in the response that calls it: a reply to its result would say it again."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                 "call_id": "c1", "name": "end_call", "arguments": "{}"})
        await service._handle_context(LLMContext([{"role": "tool", "tool_call_id": "c1", "content": "{}"}]))
        assert not service.closing_reply_done.is_set(), "the goodbye is still playing"
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert service.closing_reply_done.is_set() and service.closing_reply_status == "completed"
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"], "result sent, no reply asked"
        assert 'hangup.closing_reply = getattr(llm, "closing_reply_done", None)' in (AGENT_DIR / "bot.py").read_text()
        assert record_for("polyai-dialog")["polyai_hangup"]

    async def test_a_result_landing_mid_turn_is_left_to_the_turns_own_reply(self):
        """Asking for a reply while the caller talks would answer over them."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.function_call_arguments.done", "call_id": "c1",
                                 "name": "lookup_patient", "arguments": "{}"})
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service._handle_context(LLMContext([{"role": "tool", "tool_call_id": "c1", "content": "{}"}]))
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"]
        await service._dispatch({"type": "input_audio_buffer.speech_stopped"})
        assert not self._sent(seen, "response.create")

    async def test_the_services_detector_decides_the_callers_turn(self):
        service, seen = self._service()
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service._dispatch({"type": "input_audio_buffer.speech_stopped"})
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]
        provider = bot.PROVIDERS["polyai-dialog"]
        # The service decides barge-in too, so a turn start interrupts nothing here.
        assert provider.turns == "provider" and not provider.interruptions
        assert record_for("polyai-dialog")["divergences"]["interruptions"] == "model"

    async def test_the_service_hears_each_reply_played_to_the_end(self):
        """Started when audible, stopped with all it delivered, one report pair per reply."""
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio("r1", 800))
        await service._dispatch(self._words("r1", "One moment."))
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        await service.playback_started()
        # The next reply is delivered while the first is still being said.
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch(self._audio("r2", 1200))
        await service._dispatch(self._words("r2", " You're booked."))
        for piece in ("One moment.", " You're booked."):
            service.playback_heard(piece)
        await service.playback_stopped(finished=True)
        started = self._sent(seen, "poly.output_audio.started")
        stopped = self._sent(seen, "poly.output_audio.stopped")
        assert [event["response_id"] for event in started] == ["r1", "r2"]
        assert [(e["response_id"], e["spoken_text"], e["audio_ms"], e["dropped_ms"]) for e in stopped] == [
            ("r1", "One moment.", 800, 0), ("r2", " You're booked.", 1200, 0)]

    async def test_a_reply_the_service_cancels_stops_here_and_reports_only_what_was_heard(self, monkeypatch):
        """The service's barge-in: its own speech start, then the reply's cancelled close."""
        import polyai_realtime

        clock = [100.0]
        monkeypatch.setattr(polyai_realtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio("r1", 3000))
        await service._dispatch(self._words("r1", "Your appointment is on Monday at noon."))
        await service.playback_started()
        clock[0] += 1.2
        service.playback_heard("Your appointment is")
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        assert seen["interruptions"] == 0, "a speech start alone is the service's to judge"
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
        assert seen["interruptions"] == 1
        [stopped] = self._sent(seen, "poly.output_audio.stopped")
        assert (stopped["response_id"], stopped["spoken_text"]) == ("r1", "Your appointment is")
        assert (stopped["audio_ms"], stopped["dropped_ms"]) == (1200, 1800)
        # The reply is already closed: a cancel now would only be refused.
        assert not self._sent(seen, "response.cancel")
        # Audio still arriving for the cut reply is never played.
        before = len(seen["pushed"])
        await service._dispatch(self._audio("r1", 100))
        await service._dispatch(self._words("r1", " late"))
        assert len(seen["pushed"]) == before
        # The output transport's own stop after the cut reports nothing twice.
        await service.playback_stopped(finished=True)
        assert len(self._sent(seen, "poly.output_audio.stopped")) == 1

    async def test_a_reply_opened_for_the_callers_turn_survives_that_turns_speech_events(self):
        """The service may announce the caller's speech just after opening the reply to it."""
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        proposed = service.broadcast_frame

        async def as_the_pipeline_does(frame_cls, **kwargs):
            # The turn strategy answers a speech-start proposal with an
            # interruption whenever the row declares interruptions its own.
            await proposed(frame_cls, **kwargs)
            if frame_cls.__name__ == "ProposedUserStartedSpeakingFrame" and bot.PROVIDERS["polyai-dialog"].interruptions:
                await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        service.broadcast_frame = as_the_pipeline_does
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service._dispatch({"type": "input_audio_buffer.speech_stopped"})
        await service._dispatch(self._audio("r2", 400))
        await service._dispatch(self._words("r2", "Sure, let me check."))
        assert not self._sent(seen, "response.cancel")
        assert seen["interruptions"] == 0
        assert [name for name, _, _ in seen["pushed"]].count("TTSAudioRawFrame") == 1
        assert self._text(seen) == ["Sure, let me check."]

    async def test_an_interruption_from_elsewhere_drops_what_is_queued_and_cancels_nothing(self):
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio("r1", 600))
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        assert not self._sent(seen, "response.cancel")
        before = len(seen["pushed"])
        await service._dispatch(self._audio("r1", 100))
        assert len(seen["pushed"]) == before

    async def test_a_session_the_service_closes_mid_call_ends_the_call(self):
        """A restart (1012) raises out of the socket's iterator rather than ending it."""
        from websockets.exceptions import ConnectionClosedError
        from websockets.frames import Close

        import polyai_realtime

        class Restarted:
            close_code, close_reason = 1012, "service restart"

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise ConnectionClosedError(Close(1012, "service restart"), None)

        service, seen = self._service()
        lost = []
        service.add_event_handler("on_session_lost", lambda *_: lost.append(True))
        service._websocket = Restarted()
        await service._receive()
        assert lost == [True]
        [error] = [frame for name, _, frame in seen["pushed"] if name == "ErrorFrame"]
        assert "code 1012" in error.error and "service restart" in error.error
        # Nothing more goes to the closed socket.
        assert service._websocket is None
        await polyai_realtime.PolyAIRealtimeLLMService._send(service, {"type": "input_audio_buffer.append"})

    async def test_the_harness_can_hang_up_on_a_lost_session(self):
        """The harness hooks the event by name, and skips one a service does not have."""
        import inspect

        assert '_on_event(llm, "on_session_lost", lambda *_: hangup.hang_up("session_lost"))' in inspect.getsource(bot)
        reasons = []
        service, _ = self._service()
        bot._on_event(service, "on_session_lost", lambda *_: reasons.append("session_lost"))
        await service._call_event_handler("on_session_lost")
        assert reasons == ["session_lost"], "handled before the receive loop returns"

    async def test_playback_is_reported_from_after_the_output_transport(self):
        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, TTSTextFrame
        from pipecat.processors.frame_processor import FrameDirection
        from polyai_realtime import ReportsPlayback

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio("r1", 100))
        reporter = ReportsPlayback(service)

        async def forward(frame, direction=FrameDirection.DOWNSTREAM):
            return None

        reporter.push_frame = forward
        for frame in (BotStartedSpeakingFrame(), TTSTextFrame("Hello there.", aggregated_by="sentence"),
                      BotStoppedSpeakingFrame()):
            await reporter.process_frame(frame, FrameDirection.DOWNSTREAM)
        await reporter.process_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        assert [event["type"] for event in seen["sent"]] == ["poly.output_audio.started", "poly.output_audio.stopped"]

    async def test_an_event_this_row_does_not_read_is_named_once(self):
        service, seen = self._service()
        for _ in range(2):
            await service._dispatch({"type": "response.output_audio.done", "response_id": "r1"})
        assert service._unhandled == {"response.output_audio.done"} and not seen["pushed"]

    def test_heard_words_are_apportioned_to_replies_in_order(self):
        from polyai_realtime import heard_by_reply

        texts = ["One moment.", "Your appointment is on Monday."]
        assert heard_by_reply(texts, "One moment. Your appointment", finished=False) == ["One moment.", "Your appointment"]
        assert heard_by_reply(texts, "", finished=True) == texts

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "conversation.item.input_audio_transcription.completed",
                                 "item_id": "u1", "transcript": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert bot.PROVIDERS["polyai-dialog"].caller_transcription == "automatic"

    async def test_each_replys_usage_is_reported(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed", "usage": {
            "total_tokens": 600, "input_tokens": 456, "output_tokens": 144}}})
        [tokens] = seen["usage"]
        assert (tokens.prompt_tokens, tokens.completion_tokens, tokens.total_tokens) == (456, 144, 600)

    def test_a_refused_update_names_the_field(self):
        from polyai_realtime import describe_error

        assert describe_error({"code": "unknown_parameter", "message": "not in schema", "param": "session.voice"}) == (
            "[unknown_parameter] not in schema (param: session.voice)")


class TestSmallestHydra:
    """Hydra's socket, spoken directly: one configuration, an opening of its own, no transcripts."""

    @staticmethod
    def _service(**overrides):
        from smallest_hydra import SmallestHydraLLMService

        provider = bot.PROVIDERS["smallest-hydra"]
        service = provider.build("k", provider.default_model, provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "calls": [], "usage": [], "errors": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def send(event):
            seen["sent"].append(event)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def usage(tokens):
            seen["usage"].append(tokens)

        async def error(error_msg, **_kwargs):
            seen["errors"].append(error_msg)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service._send = send
        service.run_function_calls = run
        service.start_llm_usage_metrics = usage
        service.push_error = error
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                     "stop_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, SmallestHydraLLMService)
        return service, seen

    @staticmethod
    def _audio(response="r1", size=4800):
        import base64

        return {"type": "response.output_audio.delta", "response_id": response, "item_id": "i1",
                "delta": base64.b64encode(b"\1\0" * (size // 2)).decode()}

    @staticmethod
    def _words(seen):
        return [frame.text for name, _, frame in seen["pushed"] if name == "TTSTextFrame"]

    @staticmethod
    def _caller_turn(item_id):
        return {"type": "input_audio_buffer.speech_stopped", "item_id": item_id, "audio_end_ms": 0}

    def test_the_session_carries_no_setting_the_service_does_not_take(self):
        import smallest_hydra

        service, _ = self._service()
        session = service.session()
        assert set(session) == {"instructions", "voice", "output_audio_sample_rate", "generate_initial_response"}
        assert session["voice"] == "sterling" and session["instructions"] == "prompt"
        assert session["output_audio_sample_rate"] == smallest_hydra.OUTPUT_SAMPLE_RATE == 24000
        assert session["generate_initial_response"] is False, "no opening yet, so nothing to open with"
        assert smallest_hydra.SAMPLE_RATE == bot.PROVIDERS["smallest-hydra"].input_rate
        record = record_for("smallest-hydra")
        for key in ("hydra_endpoint", "hydra_turn_detection", "hydra_opening", "hydra_agent_transcript",
                    "hydra_caller_transcription", "tts"):
            assert record[key], key
        assert smallest_hydra.TRANSCRIPTION_MODEL in record["hydra_caller_transcription"]
        assert record["divergences"]["caller_transcription"] == "pulse-pro"

    def test_the_key_is_in_the_url_and_out_of_every_error(self):
        import urllib.parse

        import smallest_hydra

        key = "a/b+c=d"
        url = smallest_hydra.session_url(key, "hydra-v1.1")
        assert urllib.parse.parse_qs(urllib.parse.urlsplit(url).query) == {"model": ["hydra-v1.1"], "api_key": [key]}
        for spelling in (key, urllib.parse.quote_plus(key), urllib.parse.quote(key, safe="")):
            assert smallest_hydra.redact(f"failed on {spelling} here", key) == "failed on <redacted> here"

    async def test_the_opening_goes_into_the_one_configuration_and_the_session_speaks_first(self):
        """The service answers no text turn, so the opening is the session's own first reply."""
        from pipecat.frames.frames import InputAudioRawFrame
        from pipecat.processors.aggregators.llm_context import LLMContext

        server = bot.MockToolServer(suite="appointments")
        service, seen = self._service()
        service.create_task = asyncio.ensure_future
        opening = bot.opening_messages("Thank you for calling.")
        await service._handle_context(LLMContext(opening, tools=bot.build_tools(server)))
        await asyncio.sleep(0)
        assert seen["sent"] == [], "a configuration before session.created is refused"
        await service._dispatch({"type": "session.created", "session_id": "s1"})
        await asyncio.sleep(0)
        [configure] = seen["sent"]
        assert configure["type"] == "session.configure"
        session = configure["session"]
        assert session["tools"] and session["generate_initial_response"] is True
        assert session["instructions"] == f"prompt\n\n{opening[0]['content']}"
        frame = InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        await service._send_audio(frame)
        assert len(seen["sent"]) == 1, "audio before the tools are accepted would reach a toolless session"
        await service._dispatch({"type": "session.configured", "session": session})
        await service._open_task
        await service._send_audio(frame)
        assert [event["type"] for event in seen["sent"]] == ["session.configure", "input_audio_buffer.append"]
        # No text turn and no reply request: the session opens on its own.
        assert not any(event["type"] in ("conversation.item.create", "response.create") for event in seen["sent"])

    async def test_a_reply_is_worded_by_its_own_text_once_it_sounds(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        for word in ("Hello", " there."):
            await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": word})
        assert self._words(seen) == [], "words lead the audio and wait for it"
        await service._dispatch(self._audio())
        assert self._words(seen) == ["Hello", " there."]
        assert not any(frame.includes_inter_frame_spaces for name, _, frame in seen["pushed"] if name == "TTSTextFrame")
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed",
                                                                       "usage": {"input_tokens": 5, "output_tokens": 2,
                                                                                 "total_tokens": 7}}})
        assert service.silent_replies == 0
        assert [(u.prompt_tokens, u.completion_tokens) for u in seen["usage"]] == [(5, 2)]
        assert [name for name, _, _ in seen["pushed"]][-2:] == ["TTSStoppedFrame", "LLMFullResponseEndFrame"]

    async def test_words_of_a_reply_that_never_sounded_are_dropped_and_a_wordless_reply_is_counted(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "unheard"})
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch(self._audio(response="r2"))
        await service._dispatch({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        assert self._words(seen) == []
        assert service.silent_replies == 1

    async def test_a_cut_reply_does_not_reopen_on_audio_in_flight(self):
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio())
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        before = len(seen["pushed"])
        await service._dispatch(self._audio())
        await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "late"})
        assert [name for name, _, _ in seen["pushed"][before:]] == []
        assert not any(event["type"] == "conversation.item.truncate" for event in seen["sent"])
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame"]

    async def test_a_tool_round_is_resumed_once_after_every_result_and_the_responses_close(self):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        for call_id, name in (("c1", "lookup_patient"), ("c2", "check_availability")):
            await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                     "call_id": call_id, "name": name, "arguments": '{"phone": "1"}'})
        assert [(c.tool_call_id, c.function_name) for c in seen["calls"]] == [
            ("c1", "lookup_patient"), ("c2", "check_availability")]
        one = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                          {"role": "tool", "tool_call_id": "c2", "content": "IN_PROGRESS"}])
        await service._handle_context(one)
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"], "c2 has no result yet"
        both = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                           {"role": "tool", "tool_call_id": "c2", "content": '{"slots": []}'}])
        await service._handle_context(both)
        await service._handle_context(both)
        kinds = [event["type"] for event in seen["sent"]]
        assert kinds == ["conversation.item.create", "conversation.item.create", "response.create"]
        assert [event["item"]["call_id"] for event in seen["sent"][:2]] == ["c1", "c2"]

    async def test_a_reply_that_spoke_while_calling_a_tool_is_resumed_without_waiting_for_it_to_close(self):
        """Hydra does not close a reply that spoke and called a tool until it is asked for the next one.

        Waiting for that close left the caller in silence until they spoke again.
        """
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio())
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                 "call_id": "c1", "name": "check_availability", "arguments": '{"date": "x"}'})
        await service._handle_context(LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"slots": []}'}]))
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create", "response.create"]

        # The reply asked for opens; a late close of the one before must not end it.
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch(self._audio(response="r2"))
        pushed = len(seen["pushed"])
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [name for name, _, _ in seen["pushed"][pushed:]] == []
        await service._dispatch({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        assert [name for name, _, _ in seen["pushed"]][-2:] == ["TTSStoppedFrame", "LLMFullResponseEndFrame"]
        assert [event["type"] for event in seen["sent"]].count("response.create") == 1

    async def test_the_transcribers_delay_is_announced_to_the_context(self):
        import smallest_hydra
        from pipecat.frames.frames import STTMetadataFrame

        service, _ = self._service()
        sent = []

        async def broadcast(frame_cls, **kwargs):
            sent.append((frame_cls, kwargs))

        async def connect():
            return None

        service.broadcast_frame = broadcast
        service._connect = connect
        from pipecat.frames.frames import StartFrame

        await service.start(StartFrame())
        [(frame_cls, kwargs)] = sent
        assert frame_cls is STTMetadataFrame
        assert kwargs["ttfs_p99_latency"] == smallest_hydra.TRANSCRIPT_P99_S > 1.0

    async def test_each_caller_turn_is_transcribed_from_the_audio_since_the_last_in_order(self, monkeypatch):
        """Hydra transcribes neither side: the caller's words are Pulse Pro's, one turn at a time."""
        import smallest_hydra
        from pipecat.frames.frames import InputAudioRawFrame
        from pipecat.processors.frame_processor import FrameDirection

        heard = []

        def transcribe(pcm, api_key, rate=smallest_hydra.SAMPLE_RATE):
            heard.append(len(pcm))
            if len(heard) == 2:
                raise TimeoutError("transcriber down")
            return f"turn {len(heard)}"

        monkeypatch.setattr(smallest_hydra, "transcribe", transcribe)
        service, seen = self._service()
        service._configured.set()
        worker = asyncio.ensure_future(service._transcribe_turns())
        try:
            for item, samples in (("u1", 800), ("u2", 400), ("u3", 160)):
                await service._send_audio(InputAudioRawFrame(audio=b"\0\0" * samples, sample_rate=16000, num_channels=1))
                await service._dispatch(self._caller_turn(item))
            # Hydra marking the turn complete later sends nothing more.
            await service._dispatch({"type": "conversation.item.done",
                                     "item": {"id": "u3", "type": "message", "role": "user", "status": "completed"}})
            for _ in range(50):
                if len(heard) == 3:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.01)
        finally:
            worker.cancel()
        assert heard == [1600, 800, 320]
        finals = [(frame.text, direction, frame.result["item_id"]) for name, direction, frame in seen["pushed"]
                  if name == "TranscriptionFrame"]
        assert finals == [("turn 1", FrameDirection.UPSTREAM, "u1"), ("turn 3", FrameDirection.UPSTREAM, "u3")]

    async def test_the_silence_before_a_caller_turn_is_not_transcribed(self, monkeypatch):
        """Half a minute of silence before a turn makes the transcriber invent words."""
        import smallest_hydra
        from pipecat.frames.frames import InputAudioRawFrame

        service, _ = self._service()
        service._configured.set()
        second = smallest_hydra.SAMPLE_RATE  # samples
        await service._send_audio(InputAudioRawFrame(audio=b"\0\0" * 30 * second, sample_rate=16000, num_channels=1))
        await service._dispatch({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        await service._send_audio(InputAudioRawFrame(audio=b"\0\0" * 2 * second, sample_rate=16000, num_channels=1))
        await service._dispatch({"type": "input_audio_buffer.speech_started", "item_id": "u1"})  # restated
        await service._dispatch(self._caller_turn("u1"))
        item, pcm = service._transcripts.get_nowait()
        assert item == "u1"
        assert len(pcm) == int((smallest_hydra.PREROLL_S + 2) * second) * 2

    async def _closing_round(self, service, response_id, call_id, name, *, heard):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service._context = service._context or LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": response_id}})
        if heard:
            await service._dispatch(self._audio(response=response_id))
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": response_id,
                                 "call_id": call_id, "name": name, "arguments": "{}"})
        await service._dispatch({"type": "response.done", "response": {"id": response_id, "status": "completed"}})
        messages = [{"role": "tool", "tool_call_id": c, "content": '{"status": "ending_call"}'}
                    for c in sorted(service._delivered | {call_id})]
        await service._handle_context(LLMContext(messages))

    async def test_a_closing_tool_whose_reply_was_heard_gets_no_reply(self):
        service, seen = self._service()
        await self._closing_round(service, "r1", "c1", "transfer_call", heard=True)
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"]
        assert record_for("smallest-hydra")["hydra_closing_tools"]

    async def test_a_silent_closing_tool_gets_one_reply_and_never_a_second(self):
        service, seen = self._service()
        await self._closing_round(service, "r1", "c1", "end_call", heard=False)
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create", "response.create"]
        await self._closing_round(service, "r2", "c2", "end_call", heard=False)
        assert [event["type"] for event in seen["sent"]].count("response.create") == 1

    async def test_a_service_error_is_named_without_the_key(self):
        service, seen = self._service(_api_key="secret-key")
        await service._dispatch({"type": "error", "error": {"message": "bad request for secret-key"}})
        assert seen["errors"] and "secret-key" not in seen["errors"][0]



class TestRimePrism:
    """Prism: the flat realtime shape, a cause on every reply asked for, and playback reported back."""

    @staticmethod
    def _service(**overrides):
        from rime_prism import RimePrismLLMService

        provider = bot.PROVIDERS["rime-prism"]
        service = provider.build("k", provider.default_model, provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "calls": [], "usage": [], "errors": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def send(event):
            seen["sent"].append(event)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def usage(tokens):
            seen["usage"].append(tokens)

        async def error(error_msg, **_kwargs):
            seen["errors"].append(error_msg)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service._send = send
        service.run_function_calls = run
        service.start_llm_usage_metrics = usage
        service.push_error = error
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                     "stop_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, RimePrismLLMService)
        return service, seen

    @staticmethod
    def _sent(seen, kind):
        return [event for event in seen["sent"] if event["type"] == kind]

    @staticmethod
    def _text(seen):
        return [frame.text for name, _, frame in seen["pushed"] if name == "TTSTextFrame"]

    @staticmethod
    def _audio(response_id, ms, item_id=None):
        """An audio delta carrying ``ms`` of 24 kHz 16-bit silence."""
        import base64

        import rime_prism

        audio = bytes(int(rime_prism.OUTPUT_SAMPLE_RATE * ms / 1000) * 2)
        return {"type": "response.audio.delta", "response_id": response_id, "item_id": item_id or f"item_{response_id}",
                "delta": base64.b64encode(audio).decode()}

    @staticmethod
    def _done(response_id, status="completed", token=None, **extra):
        response = {"id": response_id, "status": status, **extra}
        if token:
            response["metadata"] = {"prism_drain_token": token}
        return {"type": "response.done", "response": response}

    @staticmethod
    def _clock(monkeypatch):
        import rime_prism

        clock = [100.0]
        monkeypatch.setattr(rime_prism, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        return clock

    def test_the_session_sends_only_fields_the_service_accepts(self):
        """Any field outside the service's schema makes it refuse the whole update."""
        server = bot.MockToolServer(suite="appointments")
        service, _ = self._service(_tools=bot.build_tools(server))
        session = service.session()
        assert set(session) == {"instructions", "voice", "tools"}
        assert session["voice"] == bot.PROVIDERS["rime-prism"].default_voice == "astra"
        for tool in session["tools"]:
            assert set(tool) == {"type", "name", "description", "parameters"}, tool
            assert tool["type"] == "function"
        assert {tool["name"] for tool in session["tools"]} >= set(server.tool_names) | {"end_call", "transfer_call"}

    def test_the_pipeline_rates_are_the_services(self):
        import rime_prism

        provider = bot.PROVIDERS["rime-prism"]
        assert rime_prism.SAMPLE_RATE == provider.input_rate == 16000
        assert rime_prism.OUTPUT_SAMPLE_RATE == 24000
        assert (provider.default_model, provider.module, provider.credential_env) == (
            "prism", "rime_prism", ("RIME_API_KEY",))

    def test_the_record_names_the_endpoint_turn_timing_and_playback_reporting(self):
        import rime_prism

        record = record_for("rime-prism")
        for key in ("rime_prism_endpoint", "rime_prism_release", "rime_prism_turn_detection",
                    "rime_prism_opening", "rime_prism_tool_filler", "rime_prism_playback_reporting"):
            assert record[key], key
        assert record["rime_prism_endpoint"] == rime_prism.URL
        assert record["divergences"]["caller_transcription"] == "automatic"
        assert record["divergences"]["result_delivery"] == "immediate"
        assert record["divergences"]["interruptions"] == "pipeline"

    async def test_the_release_and_turn_settings_reach_the_record_once_connected(self):
        record = record_for("rime-prism")
        service, _ = self._service(runtime_record=record)
        await service._dispatch({"type": "session.created", "session": {"id": "s1", "version": "20261027c"}})
        assert record["rime_prism_release"] == "20261027c"
        await service._dispatch({"type": "session.updated", "session": {"version": "20261027c", "turn_detection": {
            "eagerness": "auto", "prism_end_of_turn_timeout_ms": 5000, "interrupt_response": True}}})
        assert record["rime_prism_turn_detection"].startswith(
            "eagerness auto, interrupt_response True, prism_end_of_turn_timeout_ms 5000")
        assert "llm.runtime_record = record" in (AGENT_DIR / "bot.py").read_text()

    async def test_the_call_opens_configured_then_with_a_nudge_once_idle(self):
        """The opening instruction is a nudge, not a caller turn, and waits for the service to be idle."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        server = bot.MockToolServer(suite="appointments")
        service, seen = self._service()
        service.create_task = asyncio.ensure_future
        opening = bot.opening_messages("Thank you for calling.")
        await service._handle_context(LLMContext(opening, tools=bot.build_tools(server)))
        await asyncio.sleep(0)
        assert [event["type"] for event in seen["sent"]] == ["session.update"]
        assert seen["sent"][0]["session"]["tools"]
        await service._dispatch({"type": "session.updated", "session": {}})
        await service._open_task
        assert [event["type"] for event in seen["sent"]] == ["session.update"], "not idle yet"
        await service._dispatch({"type": "prism.typed_input.ready"})
        [nudge] = self._sent(seen, "response.create")
        assert nudge["response"] == {
            "prism_instruction": opening[0]["content"], "metadata": {"prism_cause": "proactive"}}
        assert not self._sent(seen, "conversation.item.create"), "nothing enters the caller's side"
        await service._dispatch({"type": "prism.typed_input.ready"})
        assert len(self._sent(seen, "response.create")) == 1, "sent once"

    async def test_audio_waits_for_the_configuration(self):
        from pipecat.frames.frames import InputAudioRawFrame

        service, seen = self._service()
        frame = InputAudioRawFrame(audio=bytes(640), sample_rate=16000, num_channels=1)
        await service._send_audio(frame)
        assert not seen["sent"]
        await service._dispatch({"type": "session.updated", "session": {}})
        await service._send_audio(frame)
        assert [event["type"] for event in seen["sent"]] == ["input_audio_buffer.append"]

    async def test_an_opening_refused_as_busy_goes_again_unless_the_caller_was_answered(self):
        import rime_prism

        service, seen = self._service()
        service._opening = "Open the call."
        await service._dispatch({"type": "prism.typed_input.ready"})
        await service._dispatch({"type": "error", "error": {
            "code": "instructions_busy", "event_id": rime_prism.OPENING_EVENT_ID}})
        await service._dispatch({"type": "prism.typed_input.ready"})
        assert len(self._sent(seen, "response.create")) == 2 and not seen["errors"]

        service, seen = self._service()
        service._opening = "Open the call."
        await service._dispatch({"type": "prism.typed_input.ready"})
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "error", "error": {
            "code": "instructions_busy", "event_id": rime_prism.OPENING_EVENT_ID}})
        await service._dispatch({"type": "prism.typed_input.ready"})
        assert len(self._sent(seen, "response.create")) == 1

    async def test_a_caller_who_speaks_first_is_answered_without_the_greeting(self):
        service, seen = self._service()
        service._opening = "Open the call."
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "prism.typed_input.ready"})
        assert not self._sent(seen, "response.create")

    async def _tool_round(self, service):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.output_item.added", "response_id": "r1",
                                 "item": {"type": "function_call", "call_id": "c1", "name": "lookup_patient"}})
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": "r1",
                                 "call_id": "c1", "name": "lookup_patient", "arguments": '{"patient_id": "p_1"}'})
        result = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'}])
        await service._handle_context(result)
        await service._handle_context(result)

    async def test_a_continuation_waits_for_the_parent_reply_and_the_results_acknowledgement(self):
        """An early continuation is refused and not kept, so it is sent only once both have arrived."""
        service, seen = self._service()
        await self._tool_round(service)
        [call] = seen["calls"]
        assert (call.function_name, call.arguments) == ("lookup_patient", {"patient_id": "p_1"})
        [result] = self._sent(seen, "conversation.item.create")
        assert result["item"] == {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'}
        await service._dispatch({"type": "conversation.item.created",
                                 "item": {"type": "function_call_output", "call_id": "c1"}})
        assert not self._sent(seen, "response.create"), "the reply that made the call is still open"
        await service._dispatch(self._done("r1"))
        [continuation] = self._sent(seen, "response.create")
        assert continuation["response"] == {"metadata": {
            "prism_cause": "tool_continuation", "prism_parent_response_id": "r1"}}
        await service._dispatch(self._done("r1"))
        assert len(self._sent(seen, "response.create")) == 1, "one continuation per round"

    async def test_a_continuation_also_waits_when_the_reply_ends_first(self):
        service, seen = self._service()
        await self._tool_round(service)
        await service._dispatch(self._done("r1"))
        assert not self._sent(seen, "response.create"), "the result is not stored yet"
        await service._dispatch({"type": "conversation.item.created",
                                 "item": {"type": "function_call_output", "call_id": "c1"}})
        assert len(self._sent(seen, "response.create")) == 1

    async def _closing_round(self, service, response_id, call_id, name, *, heard):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service._context = service._context or LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": response_id}})
        if heard:
            await service._dispatch(self._audio(response_id, 200))
        await service._dispatch({"type": "response.function_call_arguments.done", "response_id": response_id,
                                 "call_id": call_id, "name": name, "arguments": "{}"})
        messages = [{"role": "tool", "tool_call_id": c, "content": '{"status": "ending_call"}'}
                    for c in sorted(set(service._names) | {call_id})]
        await service._handle_context(LLMContext(messages))
        await service._dispatch({"type": "conversation.item.created",
                                 "item": {"type": "function_call_output", "call_id": call_id}})
        await service._dispatch(self._done(response_id))

    async def test_a_closing_tool_whose_reply_was_heard_is_not_continued(self):
        """Its line was the goodbye; a continuation makes the model talk, or close, again."""
        service, seen = self._service()
        await self._closing_round(service, "r1", "c1", "transfer_call", heard=True)
        assert not self._sent(seen, "response.create")
        assert bot.rime_prism_disclosures(asked())["rime_prism_closing_tools"]

    async def test_a_silent_closing_tool_gets_one_reply_and_never_a_second(self):
        service, seen = self._service()
        await self._closing_round(service, "r1", "c1", "end_call", heard=False)
        [continuation] = self._sent(seen, "response.create")
        assert continuation["response"]["metadata"]["prism_parent_response_id"] == "r1"
        await self._closing_round(service, "r2", "c2", "end_call", heard=False)
        assert len(self._sent(seen, "response.create")) == 1

    async def test_a_round_the_caller_overtook_is_not_continued(self):
        service, seen = self._service()
        await self._tool_round(service)
        await service._dispatch(self._done("r1"))
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch({"type": "conversation.item.created",
                                 "item": {"type": "function_call_output", "call_id": "c1"}})
        assert not self._sent(seen, "response.create")

    async def test_words_wait_for_the_replys_first_sound(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.text.delta", "response_id": "r1", "delta": "Sure, "})
        assert not self._text(seen), "held until the reply makes a sound"
        await service._dispatch(self._audio("r1", 100))
        await service._dispatch({"type": "response.text.delta", "response_id": "r1", "delta": "one moment."})
        await service._dispatch(self._done("r1"))
        assert [name for name, _, _ in seen["pushed"]] == [
            "LLMFullResponseStartFrame", "TTSStartedFrame", "TTSTextFrame", "TTSAudioRawFrame", "TTSTextFrame",
            "TTSStoppedFrame", "LLMFullResponseEndFrame"]
        assert self._text(seen) == ["Sure, ", "one moment."]
        [audio] = [frame for name, _, frame in seen["pushed"] if name == "TTSAudioRawFrame"]
        assert audio.sample_rate == 24000

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.text.delta", "response_id": "r1", "delta": "Never heard."})
        await service._dispatch(self._done("r1", status="cancelled"))
        assert not self._text(seen)

    async def test_a_reply_cut_short_is_truncated_at_what_was_heard(self, monkeypatch):
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        clock = self._clock(monkeypatch)
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio("r1", 3000, item_id="m1"))
        await service._dispatch(self._done("r1", token="drn_1"))
        await service.playback_started()
        clock[0] += 1.2
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        [truncate] = self._sent(seen, "conversation.item.truncate")
        assert truncate == {"type": "conversation.item.truncate", "item_id": "m1", "content_index": 0,
                            "audio_end_ms": 1200}
        # Audio still arriving for the cut reply is never played.
        before = len(seen["pushed"])
        await service._dispatch(self._audio("r1", 100, item_id="m1"))
        assert len(seen["pushed"]) == before
        # The output transport's own stop after the cut reports nothing more: the reply did not play out.
        await service.playback_stopped(finished=True)
        assert len(self._sent(seen, "conversation.item.truncate")) == 1
        assert not self._sent(seen, "prism.playback.drained")

    async def test_the_cut_falls_in_the_reply_that_was_playing(self, monkeypatch):
        """Replies in one stretch play back to back; the one the cut fell in is the one truncated."""
        clock = self._clock(monkeypatch)
        service, seen = self._service()
        await service._dispatch(self._audio("r1", 800, item_id="m1"))
        await service.playback_started()
        await service._dispatch(self._audio("r2", 3000, item_id="m2"))
        clock[0] += 1.5
        await service._handle_interruption()
        [truncate] = self._sent(seen, "conversation.item.truncate")
        assert (truncate["item_id"], truncate["audio_end_ms"]) == ("m2", 700)

    async def test_a_reply_cut_before_it_was_audible_was_heard_not_at_all(self):
        service, seen = self._service()
        await service._dispatch(self._audio("r1", 800, item_id="m1"))
        await service._handle_interruption()
        [truncate] = self._sent(seen, "conversation.item.truncate")
        assert (truncate["item_id"], truncate["audio_end_ms"]) == ("m1", 0)

    async def test_a_reply_played_to_the_end_is_reported_drained_when_it_finishes(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio("r1", 800))
        await service.playback_started()
        await service._dispatch(self._done("r1", token="drn_1"))
        assert not self._sent(seen, "prism.playback.drained"), "still playing"
        await service.playback_stopped(finished=True)
        assert self._sent(seen, "prism.playback.drained") == [{"type": "prism.playback.drained",
                                                               "drain_token": "drn_1"}]
        assert not self._sent(seen, "conversation.item.truncate")

    async def test_a_reply_that_had_already_played_is_reported_drained_at_once(self):
        service, seen = self._service()
        await service._dispatch(self._audio("r1", 200))
        await service.playback_started()
        await service.playback_stopped(finished=True)
        await service._dispatch(self._done("r1", token="drn_1"))
        assert [event["drain_token"] for event in self._sent(seen, "prism.playback.drained")] == ["drn_1"]
        # A cancelled reply did not play out, and gets no receipt.
        await service._dispatch(self._done("r2", status="cancelled", token="drn_2"))
        assert len(self._sent(seen, "prism.playback.drained")) == 1

    async def test_playback_is_reported_from_after_the_output_transport(self):
        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
        from pipecat.processors.frame_processor import FrameDirection
        from rime_prism import ReportsPlayback

        service, seen = self._service()
        await service._dispatch(self._audio("r1", 100))
        await service._dispatch(self._done("r1", token="drn_1"))
        reporter = ReportsPlayback(service)

        async def forward(frame, direction=FrameDirection.DOWNSTREAM):
            return None

        reporter.push_frame = forward
        for frame in (BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()):
            await reporter.process_frame(frame, FrameDirection.DOWNSTREAM)
        assert [event["type"] for event in seen["sent"]] == ["prism.playback.drained"]
        assert bot.PROVIDERS["rime-prism"].reports_playback

    def test_each_reporting_row_brings_its_own_playback_stage(self):
        """One row's playback reporting never changes with another row's module."""
        import importlib

        for key, provider in bot.PROVIDERS.items():
            if provider.reports_playback:
                stage = importlib.import_module(provider.module).ReportsPlayback
                assert stage.__module__ == provider.module, key

    def test_the_endpoint_moves_only_from_the_environment_and_is_on_the_record(self, monkeypatch):
        import rime_prism

        assert self._service()[0]._url == rime_prism.URL
        assert bot.rime_prism_disclosures(asked(rime_prism_url="wss://elsewhere"))["rime_prism_endpoint"] == rime_prism.URL
        monkeypatch.setenv(rime_prism.URL_ENV, "wss://prism.beta.example/v1/realtime")
        assert self._service()[0]._url == "wss://prism.beta.example/v1/realtime"
        assert bot.rime_prism_disclosures(asked())["rime_prism_endpoint"] == "wss://prism.beta.example/v1/realtime"

    async def test_the_services_detector_decides_the_callers_turn(self):
        service, seen = self._service()
        await service._dispatch({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        await service._dispatch({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]
        provider = bot.PROVIDERS["rime-prism"]
        assert provider.turns == "provider" and provider.interruptions and provider.results == "immediate"

    async def test_the_callers_words_travel_upstream_to_the_context(self):
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "conversation.item.input_audio_transcription.completed",
                                 "item_id": "u1", "transcript": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert bot.PROVIDERS["rime-prism"].caller_transcription == "automatic"

    async def test_each_replys_usage_is_reported(self):
        service, seen = self._service()
        await service._dispatch(self._done("r1", usage={
            "input_tokens": 573, "output_tokens": 16, "total_tokens": 589, "context_window": 65536}))
        [tokens] = seen["usage"]
        assert (tokens.prompt_tokens, tokens.completion_tokens, tokens.total_tokens) == (573, 16, 589)

    async def test_documented_refusals_are_logged_and_faults_are_errors(self):
        service, seen = self._service()
        for code in ("truncate_not_current", "response_superseded", "nudge_superseded"):
            await service._dispatch({"type": "error", "error": {"code": code}})
        assert not seen["errors"]
        await service._dispatch({"type": "error", "error": {
            "code": "invalid_client_event", "message": "not a field", "param": "session.type", "scope": "event"}})
        assert seen["errors"] == [
            "Prism error: [invalid_client_event] not a field (param: session.type) (scope: event)"]


class TestZoomVoiceAgent:
    """A hosted cascade behind a realtime socket: Zoom's session, OpenAI's later event names, enveloped."""

    @staticmethod
    def _service(**overrides):
        from zoom_voice_agent import ZoomVoiceAgentLLMService

        provider = bot.PROVIDERS["zoom-voice-agent"]
        service = provider.build("k", provider.default_model, provider.default_voice, "prompt", asked())
        for key, value in overrides.items():
            setattr(service, key, value)
        seen = {"pushed": [], "broadcast": [], "sent": [], "calls": [], "usage": []}

        async def push(frame, direction=None):
            seen["pushed"].append((type(frame).__name__, direction, frame))

        async def broadcast(frame_cls, **_kwargs):
            seen["broadcast"].append(frame_cls.__name__)

        async def send(event):
            seen["sent"].append(event)

        async def run(function_calls):
            seen["calls"].extend(function_calls)

        async def usage(tokens):
            seen["usage"].append(tokens)

        async def noop(*_args, **_kwargs):
            return None

        service.push_frame = push
        service.broadcast_frame = broadcast
        service._send = send
        service.run_function_calls = run
        service.start_llm_usage_metrics = usage
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                     "stop_processing_metrics", "stop_all_metrics"):
            setattr(service, name, noop)
        assert isinstance(service, ZoomVoiceAgentLLMService)
        return service, seen

    @staticmethod
    def _audio(response="r1", item="i1", size=3200):
        import base64

        return {"type": "response.output_audio.delta", "response_id": response, "item_id": item, "content_index": 0,
                "delta": base64.b64encode(b"\1\0" * (size // 2)).decode()}

    @staticmethod
    def _words(seen):
        return [frame.text for name, _, frame in seen["pushed"] if name == "TTSTextFrame"]

    def test_the_session_names_every_setting_the_row_depends_on(self):
        import zoom_voice_agent

        service, _ = self._service()
        session = service.session()
        rate = bot.PROVIDERS["zoom-voice-agent"].input_rate
        assert session["type"] == "realtime"
        assert session["listen"] == {"format": {"type": "pcm16", "rate": rate}, "transcription": {"language": "en"}}
        assert session["speak"] == {"format": {"type": "pcm16", "rate": rate}, "voice": "jenna"}
        assert zoom_voice_agent.SAMPLE_RATE == rate == 16000
        think = session["think"]
        assert think["provider"] == {"type": "zoom", "model": "gemma-4"}
        assert think["instructions"] == "prompt"
        assert (think["tools"], think["tool_choice"]) == ([], "none")

    def test_the_record_says_it_is_a_cascade(self):
        record = record_for("zoom-voice-agent")
        assert record["zoom_architecture"].startswith("hosted cascade")
        for key in ("zoom_think_provider", "zoom_transcription_language", "zoom_turn_detection",
                    "zoom_response_token_limit"):
            assert record[key], key
        assert record["s2s_model"] == "gemma-4"

    async def test_the_socket_carries_the_subprotocol_and_the_key(self, monkeypatch):
        import zoom_voice_agent

        opened = {}

        async def connect(**kwargs):
            opened.update(kwargs)
            return object()

        monkeypatch.setattr(zoom_voice_agent, "websocket_connect", connect)
        service, _ = self._service()
        service.create_task = lambda coroutine: coroutine.close()
        await service._connect()
        assert opened["uri"] == "wss://api.zoom.us/v2/ws/aiservices/voice-agent/live"
        assert opened["subprotocols"] == ["voice-agent.zoom.v2"]
        assert opened["additional_headers"] == {"Authorization": "Bearer k"}

    def test_the_key_is_the_one_scoped_to_the_voice_agent(self):
        assert bot.PROVIDERS["zoom-voice-agent"].credential_env == ("ZOOM_AGENT_API_KEY",)

    def test_every_tool_is_declared_flat_with_its_published_schema(self):
        server = bot.MockToolServer(suite="medicare")
        service, _ = self._service(_tools=bot.build_tools(server))
        think = service.session()["think"]
        declared = {tool["name"]: tool for tool in think["tools"]}
        specs = {spec.name: spec for spec in server.tool_specs()}
        assert set(specs) | {"end_call", "transfer_call"} == set(declared)
        for name, spec in specs.items():
            assert declared[name]["type"] == "function" and "function" not in declared[name]
            assert declared[name]["description"] == spec.description
            assert declared[name]["parameters"]["properties"] == spec.parameters["properties"], name
        assert think["tool_choice"] == "auto"

    async def test_the_call_opens_configured_with_tools_then_speaks_first(self):
        """The opening reply is asked for only once the session has accepted the tools."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        server = bot.MockToolServer(suite="appointments")
        service, seen = self._service()
        service.create_task = asyncio.ensure_future
        opening = bot.opening_messages("Thank you for calling.")
        await service._handle_context(LLMContext(opening, tools=bot.build_tools(server)))
        await asyncio.sleep(0)
        assert [event["type"] for event in seen["sent"]] == ["session.update"]
        assert seen["sent"][0]["session"]["think"]["tools"]
        await service._dispatch({"type": "session.updated", "session": {"think": {"provider": {"model": "gemma-4"}}}})
        await service._open_task
        assert [event["type"] for event in seen["sent"]] == [
            "session.update", "conversation.item.create", "response.create"]
        item = seen["sent"][1]["item"]
        assert item["role"] == "user" and item["content"][0]["text"] == opening[0]["content"]

    async def test_server_events_are_read_from_their_envelope(self):
        import json

        messages = [json.dumps({"payload": {"type": "input_audio_buffer.speech_started"}}),
                    json.dumps({"type": "input_audio_buffer.speech_stopped"})]

        class Socket:
            def __aiter__(self):
                return self

            async def __anext__(self):
                if not messages:
                    raise StopAsyncIteration
                return messages.pop(0)

        service, seen = self._service()
        service._websocket, service._closing = Socket(), False

        async def push_error(**_kwargs):
            return None

        service.push_error = push_error
        await service._receive()
        assert seen["broadcast"] == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]

    async def test_a_tool_call_reaches_the_pipeline_and_its_result_resumes_the_reply_once(self):
        """Two calls in one response: one reply, asked for after both results and the response's close."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        for call_id, name in (("c1", "lookup_patient"), ("c2", "check_availability")):
            await service._dispatch({"type": "response.output_item.added", "response_id": "r1",
                                     "item": {"type": "function_call", "call_id": call_id, "name": name}})
        for call_id, name in (("c1", "lookup_patient"), ("c2", "check_availability")):
            await service._dispatch({"type": "response.function_call_arguments.done", "call_id": call_id,
                                     "name": name, "arguments": '{"patient_id": "p_1"}'})
        assert [(c.tool_call_id, c.function_name) for c in seen["calls"]] == [
            ("c1", "lookup_patient"), ("c2", "check_availability")]

        both = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                           {"role": "tool", "tool_call_id": "c2", "content": '{"slots": []}'}])
        await service._handle_context(both)
        await service._handle_context(both)
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create"] * 2, "the response is open"
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert [event["type"] for event in seen["sent"]].count("response.create") == 1

    @pytest.mark.parametrize("closing", ["end_call", "transfer_call"])
    async def test_a_closing_tool_is_answered_with_no_further_reply(self, closing):
        """The goodbye came before the call; a reply after it is the model voicing the hang-up."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        service._context = LLMContext([])
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        for call_id, name in (("c1", "create_handoff_summary"), ("c2", closing)):
            await service._dispatch({"type": "response.function_call_arguments.done", "call_id": call_id,
                                     "name": name, "arguments": "{}"})
        both = LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
                           {"role": "tool", "tool_call_id": "c2", "content": '{"status": "ending_call"}'}])
        await service._handle_context(both)
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        sent = [event["type"] for event in seen["sent"]]
        assert sent == ["conversation.item.create"] * 2 and "response.create" not in sent

    @pytest.mark.parametrize(
        ("order", "asked_again"),
        [(("response.created", "conversation.item.created"), True),
         (("conversation.item.created", "response.created"), False)],
        ids=["reply-began-before-the-result", "reply-began-after-the-result"],
    )
    async def test_a_reply_request_crossing_one_the_service_began_is_not_an_error(self, order, asked_again):
        """The service replies to the caller on its own; a result it added mid-reply needs one more reply."""
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, seen = self._service()
        errors = []

        async def push_error(**kwargs):
            errors.append(kwargs)

        service.push_error = push_error
        service._context = LLMContext([])
        await service._dispatch({"type": "response.function_call_arguments.done", "call_id": "c1",
                                 "name": "route_medicare_call", "arguments": "{}"})
        await service._handle_context(LLMContext([{"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'}]))
        assert [event["type"] for event in seen["sent"]] == ["conversation.item.create", "response.create"]

        for kind in order:
            await service._dispatch({"type": kind, "response": {"id": "r2"},
                                     "item": {"type": "function_call_output", "call_id": "c1"}})
        await service._dispatch({"type": "error", "error": {
            "message": "Conversation already has an active response in progress: r2. Please wait until the "
                       "response is finished before creating a new one.", "type": "invalid_request_error"}})
        await service._dispatch({"type": "response.done", "response": {"id": "r2", "status": "completed"}})

        assert errors == []
        assert [event["type"] for event in seen["sent"]].count("response.create") == (2 if asked_again else 1)

    async def test_a_cut_reply_is_truncated_at_what_was_delivered(self):
        """The audio outruns playback, so what was delivered bounds what was heard only when it is the shorter."""
        from pipecat.frames.frames import InterruptionFrame
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch(self._audio(size=3200))  # 100 ms at 16 kHz
        service._audio_started_ms -= 5000
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        [truncate] = [event for event in seen["sent"] if event["type"] == "conversation.item.truncate"]
        assert (truncate["item_id"], truncate["content_index"], truncate["audio_end_ms"]) == ("i1", 0, 100)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        before = len(seen["pushed"])
        await service._dispatch(self._audio())
        await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "late"})
        assert seen["pushed"][before:] == []

    async def test_a_reply_three_seconds_ahead_is_truncated_at_the_clock(self):
        service, seen = self._service()
        await service._dispatch(self._audio(size=3 * 32000))
        await service._dispatch({"type": "input_audio_buffer.speech_started"})
        [truncate] = [event for event in seen["sent"] if event["type"] == "conversation.item.truncate"]
        assert truncate["audio_end_ms"] < 1000

    async def test_words_reach_the_record_only_once_their_reply_makes_a_sound(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.created", "response": {"id": "r1"}})
        await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "Bye."})
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        assert self._words(seen) == []
        await service._dispatch({"type": "response.created", "response": {"id": "r2"}})
        await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r2", "delta": "Sure, "})
        await service._dispatch(self._audio(response="r2"))
        await service._dispatch({"type": "response.output_audio_transcript.delta", "response_id": "r2", "delta": "one moment."})
        assert self._words(seen) == ["Sure, ", "one moment."]
        audio = next(frame for name, _, frame in seen["pushed"] if name == "TTSAudioRawFrame")
        assert audio.sample_rate == bot.PROVIDERS["zoom-voice-agent"].input_rate

    async def test_the_callers_words_travel_upstream_unasked(self):
        from pipecat.processors.frame_processor import FrameDirection

        service, seen = self._service()
        await service._dispatch({"type": "conversation.item.input_audio_transcription.completed",
                                 "item_id": "u1", "transcript": "I need to reschedule."})
        [(name, direction, frame)] = seen["pushed"]
        assert name == "TranscriptionFrame" and direction is FrameDirection.UPSTREAM
        assert frame.text == "I need to reschedule."
        assert bot.PROVIDERS["zoom-voice-agent"].caller_transcription == "automatic"

    async def test_each_replys_text_tokens_are_reported(self):
        service, seen = self._service()
        await service._dispatch({"type": "response.done", "response": {"id": "r1", "status": "completed", "usage": {
            "total_tokens": 217, "input_tokens": 194, "output_tokens": 23,
            "input_token_details": {"audio_tokens": 0, "cached_tokens": 0, "text_tokens": 194},
            "output_token_details": {"audio_tokens": 0, "text_tokens": 23}}}})
        [tokens] = seen["usage"]
        assert (tokens.prompt_tokens, tokens.completion_tokens, tokens.total_tokens) == (194, 23, 217)
        assert (tokens.input_audio_tokens, tokens.output_audio_tokens) == (0, 0)

    def test_the_rigs_cost_check_accepts_a_row_billed_by_the_minute(self):
        """Text-token totals alone cannot price a native row, unless the row is not billed by its tokens."""
        import local

        def priceable(row):
            meta = {"stack": "native", "s2s_provider": row,
                    "usage": {"call_seconds": 70.7, "usage_reports": 5, "prompt_tokens": 57426, "completion_tokens": 247}}
            checks, *_ = local.checks_for({"provider_data": {"custom_metadata": meta}})
            [(_, passed, seen)] = [c for c in checks if c[0] == "usage can be priced beside the other rows"]
            return passed, seen

        assert priceable("zoom-voice-agent") == (True, "call_seconds")
        assert priceable("azure-realtime") == (False, "totals only: the speech half is not separable")


class TestCascadeCounterparts:
    """The comparison the board exists to make: native against the pipeline it replaces."""

    def test_every_native_provider_has_a_counterpart(self):
        """A native row with nothing to compare against cannot answer the question.

        Nova Sonic, GPT-Live, Phonic, Deepslate, Azure Realtime, Fish and Zoom have no
        vendor-default counterpart: GPT-Live delegates to a backend, so its fair
        pairing is a cascade on that backend; Phonic, Deepslate, Fish, PolyAI and Rime offer no
        text model of their own on an API; the text models Voice Live serves next to Azure
        Realtime are OpenAI's, which the OpenAI cascade already covers; and Deepgram's
        Voice Agent is itself a cascade (Flux, GPT-4.1, Aura) behind one socket, as is Zoom's
        Voice Agent, whose comparison is with these rows, not a twin. Smallest's
        Hydra has none: no text model of Smallest's is in this harness. Qwen-Audio-Live
        delegates to a background model, so, like GPT-Live, its pairing is not one text model.
        A vendor's smaller tier shares its vendor's counterpart: the question it
        answers is "the cheaper model or the flagship", not "native or cascade".
        """
        paired = {c.counterpart_to for c in bot.TEXT_MODELS.values() if c.counterpart_to}
        tiers = {"openai-realtime-mini", "gemini-live-standard", "gemini-flash-live"}
        unpaired = set(bot.PROVIDERS) - paired - {"nova-sonic", "gpt-live", "phonic", "deepslate", "azure-realtime", "fish-realtime", "polyai-dialog",
                                         "smallest-hydra", "rime-prism", "deepgram-voice-agent", "zoom-voice-agent",
                                         "qwen-live"} - tiers
        assert not unpaired, f"native providers with no cascade counterpart: {sorted(unpaired)}"

    def test_a_counterpart_names_a_provider_that_exists(self):
        for key, text in bot.TEXT_MODELS.items():
            if text.counterpart_to is not None:
                assert text.counterpart_to in bot.PROVIDERS, key

    def test_both_stacks_describe_the_same_job(self):
        """If these differ, the two agents were not given the same work to do.

        That is the assumption every native-versus-cascade comparison rests on,
        and it is the one that can break silently: a prompt or tool list that
        drifted between the two paths would produce a difference that looks like
        architecture and is not.
        """
        server = bot.load_agent(asked())
        native = bot.build_record(
            "openai-realtime", bot.PROVIDERS["openai-realtime"], "gpt-realtime-2.1", "marin", server, asked()
        )
        cascade = bot.cascade_record(
            "cascade-openai", bot.TEXT_MODELS["cascade-openai"], "gpt-4.1", server, asked()
        )
        for field in ("agent_definition", "system_prompt_sha256", "first_message_sha256", "tools"):
            assert native[field] == cascade[field], field
        assert native["stack"] == "native" and cascade["stack"] == "cascade"

    def test_a_cascade_row_names_all_three_services(self):
        """A latency column is mostly the endpointer and the voice, not the text model.

        A row naming only its text model would hide the two components doing
        most of what is being measured.
        """
        server = bot.load_agent(asked())
        record = bot.cascade_record(
            "cascade-baseline", bot.TEXT_MODELS["cascade-baseline"], "gpt-4.1", server, asked()
        )
        assert record["stt_model"] and record["llm_model"] and record["tts_model"]

    def test_every_cascade_names_an_importable_module(self):
        import importlib.util

        for key, text in bot.TEXT_MODELS.items():
            assert importlib.util.find_spec(text.module), f"{key}: {text.module}"

    def test_a_configuration_name_is_never_ambiguous(self):
        """One name selects one stack. An overlap would make a run unattributable."""
        assert not (set(bot.PROVIDERS) & set(bot.TEXT_MODELS))


class TestContractRoot:
    """Where the agent looks for the published contract.

    The repository nests this file three directories below the contract; the
    deployed image flattens both into one working directory. A root derived by
    counting parent directories is therefore correct in exactly one of the two
    places, and wrong in the one that runs the benchmark.
    """

    def test_flattened_layout_resolves_beside_the_agent(self, tmp_path):
        """What the deployed image looks like: agent and contract in one directory."""
        (tmp_path / "agent-definitions" / "ck-synthetic-task" / "appointments").mkdir(parents=True)
        assert bot._repo_root(tmp_path / "bot.py") == tmp_path

    def test_repository_layout_resolves_three_directories_up(self):
        assert bot._repo_root(AGENT_DIR / "bot.py") == AGENT_DIR.parent.parent

    def test_resolved_root_holds_the_contract(self):
        assert (bot.REPO_ROOT / "agent-definitions" / "ck-synthetic-task" / "appointments").is_dir()

    def test_the_agent_loads_its_contract_from_that_root(self):
        server = bot.load_agent(asked())
        assert server.system_prompt
        assert server.tool_specs


class TestCallerTranscription:
    """Both halves of the conversation have to reach the record.

    A realtime service that is not asked to transcribe the caller runs perfectly
    well and produces a transcript containing only the agent, which reads as a
    caller who never spoke. Tool calls travel separately, so a run can show
    resolved tools and still carry no speech -- which is why this is checked
    rather than assumed from a passing call.
    """

    def test_openai_realtime_asks_for_caller_transcription(self):
        service = bot.PROVIDERS["openai-realtime"].build(
            "test-key", "gpt-realtime-2.1", "marin", "instructions", asked()
        )
        audio = service._settings.session_properties.audio
        assert audio.input is not None and audio.input.transcription is not None

    def test_grok_names_its_own_transcription_model(self):
        service = bot.PROVIDERS["grok-realtime"].build(
            "test-key", "grok-voice-latest", "eve", "instructions", asked()
        )
        audio = service._settings.session_properties.audio
        assert audio.input.transcription.model == bot.GROK_TRANSCRIBE_MODEL


class TestCallerTurnsReachTheRecord:
    """Transcription is necessary and not sufficient: a turn also has to end.

    A realtime service endpoints on its own server and only *proposes* the
    boundary; the proposal becomes a turn only if a strategy adopts it, and the
    default strategies watch for local voice activity instead. Left at the
    defaults the caller's text is aggregated and never handed over, so the
    record shows an agent talking to nobody -- with tools resolved, turns
    counted and a clean verdict.
    """

    def test_realtime_defers_to_the_service_for_turn_boundaries(self):
        from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

        params = bot.user_aggregator_params(realtime=True)
        assert isinstance(params.user_turn_strategies, ExternalUserTurnStrategies)

    def test_cascade_leaves_room_for_its_speech_to_text_recommendation(self):
        # Naming strategies here would override the ones the speech-to-text
        # service recommends when it announces itself.
        assert bot.user_aggregator_params(realtime=False).user_turn_strategies is None

    def test_every_row_carries_the_speech_clock(self):
        # Response time is measured from the instant the caller fell silent, and
        # only a voice-activity detector marks it. No detector, no latency cell.
        for realtime in (True, False):
            assert bot.user_aggregator_params(realtime=realtime).vad_analyzer is not None


class TestSpeechClockRate:
    """The detector has to survive the rate the fastest providers open at."""

    def test_detector_holds_its_own_rate_when_the_pipeline_differs(self):
        vad = bot.BenchVAD()
        vad.set_sample_rate(24000)  # what openai-realtime and gpt-live open at
        assert vad.sample_rate == bot.VAD_RATE

    @pytest.mark.asyncio
    async def test_pipeline_audio_is_converted_before_analysis(self):
        vad = bot.BenchVAD()
        vad.set_sample_rate(24000)
        # A quarter second of silence at the pipeline's rate. Unconverted this
        # raises inside the detector rather than returning a state.
        assert await vad.analyze_audio(b"\x00\x00" * 6000) is not None


class TestCallerWordsAreExported:
    """The caller reaches the context, and has to reach the exported transcript too.

    In realtime mode the framework reports the end of a caller's turn with no
    text attached -- the service is often still transcribing when the boundary
    is announced -- and delivers the finalized text later on a separate event.
    The tracing SDK subscribes only to the boundary and drops it when it carries
    no text, which is right for a cascade and lossy for every native speech
    model. The call itself is unaffected.

    This drives the real aggregator through the frame order a realtime service
    produces -- boundary first, transcript after -- and asks the SDK's own
    recorder what it kept.
    """

    @staticmethod
    async def _run(register_fix: bool):
        import asyncio

        from cekura.pipecat._speech_timing import SpeechTimingObserver
        from cekura.pipecat.tracer import TranscriptCapture
        from pipecat.frames.frames import (
            Frame,
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
            StartFrame,
            TranscriptionFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
        from pipecat.utils.time import time_now_iso8601

        class FakeRealtimeService(FrameProcessor):
            def __init__(self):
                super().__init__()
                self.done = asyncio.Event()

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    self.create_task(self._script())
                await self.push_frame(frame, direction)

            async def _script(self):
                # The service endpoints on its own server and only proposes the
                # boundary; the caller's words arrive afterwards, upstream.
                await asyncio.sleep(0.05)
                await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
                await asyncio.sleep(0.05)
                await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
                await asyncio.sleep(0.05)
                await self.push_frame(
                    TranscriptionFrame("i need to book an appointment", "", time_now_iso8601()),
                    FrameDirection.UPSTREAM,
                )
                await asyncio.sleep(0.05)
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame("sure, what day works"))
                await self.push_frame(LLMFullResponseEndFrame())
                await asyncio.sleep(1.0)
                self.done.set()

        context = LLMContext([{"role": "system", "content": "be brief"}])
        pair = LLMContextAggregatorPair(
            context,
            realtime_service_mode=True,
            user_params=bot.user_aggregator_params(realtime=True),
        )
        timing = SpeechTimingObserver()
        capture = TranscriptCapture(context, timing)

        # What the SDK itself subscribes to.
        @pair.user().event_handler("on_user_turn_started")
        async def _started(aggregator, strategy):
            await capture.on_user_turn_started()

        @pair.user().event_handler("on_user_turn_stopped")
        async def _stopped(aggregator, strategy, message):
            await capture.on_user_turn_stopped(message)

        if register_fix:
            bot.capture_caller_turns(SimpleNamespace(_transcript_capture=capture), pair.user())

        service = FakeRealtimeService()
        task = PipelineTask(
            Pipeline([pair.user(), service, pair.assistant()]),
            params=PipelineParams(),
            observers=[timing],
        )
        runner = PipelineRunner(handle_sigint=False)
        running = asyncio.create_task(runner.run(task))
        await asyncio.wait_for(service.done.wait(), timeout=30)
        await task.stop_when_done()
        await asyncio.wait_for(running, timeout=30)

        return context, [entry.get("role") for entry in capture.session_transcript]

    @pytest.mark.asyncio
    async def test_the_framework_does_put_the_caller_in_the_context(self):
        # Establishes that nothing upstream is losing the caller: the words are
        # there, so anything missing downstream is ours to fix.
        context, _ = await self._run(register_fix=False)
        assert "user" in [m.get("role") for m in context.messages if isinstance(m, dict)]

    @pytest.mark.asyncio
    async def test_without_the_late_event_the_caller_is_dropped(self):
        _, roles = await self._run(register_fix=False)
        assert "user" not in roles

    @pytest.mark.asyncio
    async def test_the_caller_is_exported(self):
        _, roles = await self._run(register_fix=True)
        assert "user" in roles


class TestTheRunCanBeIdentifiedFromItsOwnLogs:
    """The configuration line has to land inside the window the run captures.

    The agent now collects its log from the call's first line, but the SDK's
    own capture -- the fallback if that handover ever fails -- opens only when
    the task is created. The configuration line stays after that point so it
    reaches the record either way: a log read months later against a single
    result has to say which provider, model, contract and commit produced it.
    """

    @staticmethod
    def _source() -> str:
        return (AGENT_DIR / "bot.py").read_text()

    def test_the_configuration_line_is_logged_after_capture_opens(self):
        source = self._source()
        assert source.index("create_task(pipeline") < source.index(
            'logger.info("agent bench reference agent: {}", record)'
        )

    def test_it_is_logged_exactly_once(self):
        # Twice would mean the pre-build line was left behind, doubling every
        # configuration line in the container output.
        assert self._source().count(
            'logger.info("agent bench reference agent: {}", record)'
        ) == 1

    def test_a_build_that_fails_still_says_what_it_was_building(self):
        # Both branches keep a small line ahead of the build, outside the window.
        assert self._source().count('logger.info("building {} on {}", name, model)') == 2


class TestControlTokensNeverReachTheRecord:
    """A tokenizer artifact is not speech and must not be scored as speech.

    One of these services streams control tokens into the transcript of what it
    said. There is no audio behind them -- the model never uttered them -- but
    on the record they read as the agent saying something incoherent, and any
    word-level comparison counts them as words.
    """

    @staticmethod
    async def _through(text: str) -> str:
        from pipecat.frames.frames import TTSTextFrame
        from pipecat.processors.frame_processor import FrameDirection

        processor = bot.DropControlTokens()
        seen = []

        async def capture(frame, direction=None):
            seen.append(frame)

        processor.push_frame = capture
        await processor.process_frame(
            TTSTextFrame(text, aggregated_by="test"), FrameDirection.DOWNSTREAM
        )
        return seen[-1].text

    @pytest.mark.asyncio
    async def test_the_artifact_is_removed(self):
        assert await self._through("<ctrl46><ctrl46>") == ""

    @pytest.mark.asyncio
    async def test_speech_around_it_survives(self):
        assert await self._through("your appointment <ctrl46>is booked") == "your appointment is booked"

    @pytest.mark.asyncio
    async def test_ordinary_text_is_untouched(self):
        # A filter on a benchmark's transcript is a filter on its evidence.
        for text in ("Hello <there>", "1 < 2 and 3 > 2", "a\n\nb"):
            assert await self._through(text) == text


class TestTheRecordDoesNotDependOnAGoodbye:
    """The record is finished as it goes, because the last moment may not come.

    When the agent ends the call itself -- how a scenario normally finishes --
    the transport tears down before it reports a departed caller, so a handler
    hung on that event never runs, and the tool trace and usage would be lost.
    """

    @pytest.mark.asyncio
    async def test_recording_a_tool_call_rewrites_the_record(self):
        server = bot.MockToolServer(suite="appointments")
        llm = StubLLM()
        trace = bot.ToolTrace()
        rewrites = []
        trace.on_change = lambda: rewrites.append(len(trace.as_metadata()["tool_calls"]))
        bot.register_tools(llm, server, trace, lambda _reason: None)
        await llm.registered["lookup_patient"](a_call(arguments={"phone": "2025550188"}))
        assert rewrites == [1], "the record must be rewritten as each call lands"

    def test_ending_the_call_is_itself_a_recorded_call(self):
        # Which is what makes the rewrite reach the end of a normal scenario.
        source = (AGENT_DIR / "bot.py").read_text()
        assert 'trace.record("end_call"' in source

    def test_the_rewrite_is_wired_to_the_trace(self):
        source = (AGENT_DIR / "bot.py").read_text()
        assert "trace.on_change = publish" in source
        assert source.index("def publish") < source.index("trace.on_change = publish")


class TestWhoDecidesTheCallersTurns:
    """Not every realtime service announces a turn boundary.

    Their API exposes an interruption event and no turn start or end. Following
    an announcement that never comes leaves a pipeline that keeps a conversation
    context with no turn boundary at all: the transcript still arrives, so the
    run looks ordinary, but a caller who speaks across the end of the agent's
    reply can go unanswered. Those rows run a local detector instead, which the
    framework's own guidance prescribes for exactly this case.
    """

    SILENT = ("gemini-live", "gemini-live-standard", "gemini-flash-live", "nova-sonic", "qwen-realtime", "qwen-live")

    def test_the_services_that_announce_nothing_are_marked(self):
        for name in self.SILENT:
            assert bot.PROVIDERS[name].turns == "local", name

    def test_every_other_service_is_followed(self):
        for name, provider in bot.PROVIDERS.items():
            if name not in self.SILENT:
                assert provider.turns == "provider", name

    def test_an_announced_boundary_is_followed(self):
        from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

        params = bot.user_aggregator_params(realtime=True, turns="provider")
        assert isinstance(params.user_turn_strategies, ExternalUserTurnStrategies)

    def test_a_silent_service_gets_a_local_detector(self):
        from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

        params = bot.user_aggregator_params(realtime=True, turns="local")
        assert params.user_turn_strategies is not None
        assert not isinstance(params.user_turn_strategies, ExternalUserTurnStrategies)
        assert params.user_turn_strategies.stop, "a local row needs something to end a turn"

    def test_a_cascade_is_unaffected(self):
        assert bot.user_aggregator_params(realtime=False, turns="local").user_turn_strategies is None

    def test_the_record_says_which_it_was(self):
        # Two rows whose turns were decided by different things are not
        # measuring the same thing, and a reader has to be able to see it.
        record = bot.build_record(
            "gemini-live", bot.PROVIDERS["gemini-live"], "m", "v",
            bot.MockToolServer(suite="appointments"), asked(),
        )
        assert record["turn_source"] == "local"

    def test_a_cascade_says_its_turns_came_from_its_transcriber(self):
        # Three answers, not two. A cascade follows the strategies its
        # speech-to-text service recommends, so the endpointing figure beside
        # its reply time belongs to that service rather than to the text model
        # the row is about -- and a row that left this blank would be read as
        # if it were comparable with a realtime service's own endpointing.
        record = bot.cascade_record(
            "cascade-openai", bot.TEXT_MODELS["cascade-openai"], "gpt-4.1",
            bot.MockToolServer(suite="appointments"), asked(),
        )
        assert record["turn_source"] == "stt"

    def test_every_row_says_whose_endpointing_it_reports(self):
        # The latency column is split into reply and endpointing, and the
        # second half cannot be read without knowing whose it is. A row missing
        # this field is one nobody can place.
        server = bot.MockToolServer(suite="appointments")
        rows = [
            bot.build_record(name, provider, "m", "v", server, asked())
            for name, provider in bot.PROVIDERS.items()
        ] + [
            bot.cascade_record(key, text, "m", server, asked())
            for key, text in bot.TEXT_MODELS.items()
        ]
        for record in rows:
            assert record["turn_source"] in {"provider", "local", "stt"}, record["config"]


class TestEveryLineIsOnTheCallClock:
    """A log line is placed by the time since the call started, not by the wall clock.

    A result raises questions like "what happened around the caller's second
    turn", and a wall-clock timestamp answers none of them. The stamp is the
    same shape the platform's own testing agent puts on its lines, so the two
    sides of a call read on one clock.
    """

    def test_the_stamp_is_minutes_and_seconds(self):
        bot.start_call_clock("clock-test")
        started = bot._CLOCK.get()
        assert bot.call_stamp(now=started) == "[00:00]"
        assert bot.call_stamp(now=started + 125.7) == "[02:05]"

    def test_every_logged_line_carries_it(self):
        from loguru import logger

        bot.start_call_clock("clock-test-2")
        seen = []
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="DEBUG")
        try:
            logger.debug("hello from the test")
        finally:
            logger.remove(sink)
        assert any(line.startswith("[00:00] hello from the test") for line in seen), seen


class TestTheWholeCallLogIsKept:
    """The record ships the log from the call's first line, at DEBUG.

    The SDK's own capture opens when the task is created and keeps INFO and
    above, so the framework's account of each turn -- all at DEBUG -- never left
    the container, and nothing logged while the pipeline was being built did
    either. This collection replaces it and is handed to the SDK so the record
    carries it without a second exporter.
    """

    def _log_of(self, call_id: str) -> "bot.CallLog":
        bot.start_call_clock(call_id)
        return bot.CallLog(call_id)

    def test_debug_lines_are_kept(self):
        from loguru import logger

        log = self._log_of("keep-debug")
        try:
            logger.debug("framework detail")
            logger.info("headline")
        finally:
            log.close()
        levels = [line["level"] for line in log.lines]
        assert "DEBUG" in levels and "INFO" in levels
        assert all(line["message"].startswith("[00:0") for line in log.lines)

    def test_another_calls_lines_are_not_mixed_in(self):
        from loguru import logger

        first = self._log_of("call-a")
        try:
            logger.info("line for a")
            bot.start_call_clock("call-b")
            logger.info("line for b")
        finally:
            first.close()
        assert [line["message"].split("] ", 1)[1] for line in first.lines] == ["line for a"]

    def test_a_long_line_is_cut_and_says_so(self):
        from loguru import logger

        log = self._log_of("long-line")
        try:
            logger.info("x" * (bot.CallLog.MAX_CHARS + 50))
        finally:
            log.close()
        assert "more chars]" in log.lines[-1]["message"]
        assert len(log.lines[-1]["message"]) < bot.CallLog.MAX_CHARS + 40

    def test_the_collection_is_bounded_and_marks_where_it_stopped(self, monkeypatch):
        from loguru import logger

        monkeypatch.setattr(bot.CallLog, "MAX_LINES", 3)
        log = self._log_of("bounded")
        try:
            for i in range(6):
                logger.info("line {}", i)
        finally:
            log.close()
        assert len(log.lines) == 4  # three kept, one marker
        assert "log capture reached 3 lines" in log.lines[-1]["message"]
        assert log.dropped == 3

    def test_it_is_handed_to_the_sdk_in_place_of_its_own(self):
        from loguru import logger

        sdk_lines: list = []
        sdk_sink = logger.add(lambda m: sdk_lines.append(m.record["message"]), level="INFO")
        tracer = SimpleNamespace(_log_sink_id=sdk_sink, _session_logs=sdk_lines)

        log = self._log_of("handover")
        log.hand_to(tracer)
        try:
            logger.debug("after the handover")
        finally:
            logger.remove(tracer._log_sink_id)
        assert tracer._session_logs is log.lines
        assert any("after the handover" in line["message"] for line in log.lines)
        # The SDK's sink is gone: nothing more lands in its old list.
        assert sdk_lines == []
        # The id is kept, not surrendered: the sink lives on the process-wide
        # logger, and if the SDK never finalises, close() is the only thing that
        # will take it down. Removing it twice is harmless.
        assert log._sink_id is not None
        log.close()
        log.close()


class TestTheCallTellsItsOwnStory:
    """One INFO line per thing that happened, on the call clock.

    The framework's DEBUG lines are the right record for debugging the
    framework and the wrong one for reading a call. These are the lines a
    reader wants first: turn boundaries, what each side said, tools asked and
    answered, interruptions, errors, how the pipeline ended.
    """

    @staticmethod
    def _narrate(*frames):
        import asyncio

        from loguru import logger
        from pipecat.observers.base_observer import FramePushed
        from pipecat.processors.frame_processor import FrameDirection

        narrator = bot.CallNarrator()
        seen: list[str] = []
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="DEBUG")

        async def run():
            for frame in frames:
                push = FramePushed(source=None, destination=None, frame=frame, direction=FrameDirection.DOWNSTREAM, timestamp=0)
                await narrator.on_push_frame(push)
                # Broadcast frames arrive at every processor; the story has one line each.
                await narrator.on_push_frame(push)

        try:
            asyncio.run(run())
        finally:
            logger.remove(sink)
        return narrator, [line.split("] ", 1)[1] for line in seen]

    def test_turns_speech_and_tools_are_narrated_once_each(self):
        from pipecat.frames.frames import (
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            TranscriptionFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
        )

        narrator, lines = self._narrate(
            UserStartedSpeakingFrame(),
            TranscriptionFrame("book me in", "", "t"),
            UserStoppedSpeakingFrame(),
            LLMFullResponseStartFrame(),
            FunctionCallInProgressFrame(function_name="lookup_patient", tool_call_id="c1", arguments={"phone": "1"}, cancel_on_interruption=False),
            FunctionCallResultFrame(function_name="lookup_patient", tool_call_id="c1", arguments={"phone": "1"}, result={"ok": True}),
            LLMFullResponseEndFrame(),
        )
        assert lines == [
            "caller turn 1 starts",
            "caller transcript: \"book me in\"",
            "caller turn 1 ends",
            "agent response 1 starts",
            'tool lookup_patient requested',
            'tool lookup_patient answered',
            "agent response 1 ends",
        ]
        assert (narrator.caller_turns, narrator.agent_turns) == (1, 1)

    def test_a_broadcast_pair_is_one_event_not_two(self):
        # The framework constructs a separate frame for each direction and links
        # them. Counting by frame identity would count each broadcast turn twice,
        # and which frames are broadcast differs by provider.
        from pipecat.frames.frames import UserStartedSpeakingFrame, UserStoppedSpeakingFrame

        def pair(cls):
            downstream, upstream = cls(), cls()
            downstream.broadcast_sibling_id = upstream.id
            upstream.broadcast_sibling_id = downstream.id
            return downstream, upstream

        narrator, lines = self._narrate(*pair(UserStartedSpeakingFrame), *pair(UserStoppedSpeakingFrame))
        assert lines == ["caller turn 1 starts", "caller turn 1 ends"]
        assert narrator.caller_turns == 1

    def test_only_an_interruption_over_live_audio_is_a_barge_in(self):
        # In realtime mode the aggregator broadcasts an interruption at the
        # start of every caller turn, whether or not the agent was saying
        # anything, so counting those would report a barge-in per turn on every
        # row. A barge-in is one that lands while the agent is speaking.
        from pipecat.frames.frames import (
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
            InterruptionFrame,
        )

        narrator, lines = self._narrate(
            InterruptionFrame(),                     # ordinary turn start, agent silent
            BotStartedSpeakingFrame(),
            InterruptionFrame(),                     # the caller cuts in
            BotStoppedSpeakingFrame(),
            InterruptionFrame(),                     # silent again
        )
        assert narrator.barge_ins == 1
        assert [line for line in lines if "barge-in" in line] == [
            "barge-in 1: the caller spoke over the agent"
        ]

    def test_errors_and_endings_are_narrated(self):
        from pipecat.frames.frames import CancelFrame, EndFrame, ErrorFrame

        narrator, lines = self._narrate(ErrorFrame("boom"), EndFrame(), CancelFrame())
        assert lines[0].startswith("error frame: ") and "boom" in lines[0]
        assert "pipeline ending" in lines[1] and "pipeline cancelled" in lines[2]
        assert narrator.errors == 1


class TestEventsATransportLacksAreSkippedQuietly:
    """Asking a transport for an event it never emits must not put a warning in every call."""

    def test_an_unknown_event_is_skipped_without_a_warning(self):
        from loguru import logger
        from pipecat.utils.base_object import BaseObject

        transport = BaseObject()
        seen = []
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
        try:
            bot._on_event(transport, "on_participant_joined", lambda *_: None)
        finally:
            logger.remove(sink)
        assert seen == []


class TestToolRowsAfterTheLastTurnAreExported:
    """A tool call that ends the call has to reach the exported transcript.

    The exporter copies the context into the transcript when an assistant turn
    ends, and no turn ends after the call is over -- so ``end_call`` and
    ``transfer_call``, which are always the last thing the agent does, were
    written to the context and never exported. A scenario is scored on whether
    they were made. The SDK snapshots the transcript inside its finalisation,
    on every path that ends a call, and that snapshot is where the rows still in
    the context are swept across.
    """

    @staticmethod
    async def _run(finish: bool):
        import asyncio

        from cekura.pipecat._speech_timing import SpeechTimingObserver
        from cekura.pipecat.tracer import TranscriptCapture
        from pipecat.frames.frames import (
            EndTaskFrame,
            Frame,
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            LLMFullResponseEndFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
            StartFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

        class FakeRealtimeService(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    self.create_task(self._script())
                await self.push_frame(frame, direction)

            async def _script(self):
                await asyncio.sleep(0.05)
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame("thanks for calling, goodbye"))
                await self.push_frame(LLMFullResponseEndFrame())
                await asyncio.sleep(0.2)
                # The agent hangs up: a tool call, its result, and the end of the task.
                await self.push_frame(FunctionCallInProgressFrame(
                    function_name="end_call", tool_call_id="c9", arguments={}, cancel_on_interruption=False,
                ))
                await asyncio.sleep(0.05)
                await self.push_frame(FunctionCallResultFrame(
                    function_name="end_call", tool_call_id="c9", arguments={}, result={"status": "ending_call"},
                ))
                await self.push_frame(EndTaskFrame(), FrameDirection.UPSTREAM)

        context = LLMContext([{"role": "user", "content": "greet"}])
        pair = LLMContextAggregatorPair(
            context, realtime_service_mode=True, user_params=bot.user_aggregator_params(realtime=True),
        )
        capture = TranscriptCapture(context, SpeechTimingObserver())

        @pair.assistant().event_handler("on_assistant_turn_stopped")
        async def _stopped(aggregator, message):
            await capture.on_assistant_turn_stopped(message)

        published = []
        if finish:
            bot.finish_record(
                SimpleNamespace(_transcript_capture=capture), context,
                publish=lambda: published.append("record"), summarise=lambda: published.append("summary"),
            )

        task = PipelineTask(Pipeline([pair.user(), FakeRealtimeService(), pair.assistant()]), params=PipelineParams())
        await asyncio.wait_for(PipelineRunner(handle_sigint=False).run(task), timeout=30)
        # What the SDK does at finalisation.
        snapshot = capture.to_dict()
        rows = [(e.get("role"), "tool_calls" in e, e.get("tool_call_id")) for e in snapshot["transcript"]]
        return rows, published

    @pytest.mark.asyncio
    async def test_the_context_has_the_rows_and_the_export_did_not(self):
        rows, _ = await self._run(finish=False)
        assert ("tool", False, "c9") not in rows

    @pytest.mark.asyncio
    async def test_the_snapshot_sweeps_them_in_and_finishes_the_record(self):
        rows, published = await self._run(finish=True)
        assert ("assistant", True, None) in rows, "the model's request for end_call"
        assert ("tool", False, "c9") in rows, "and its answer"
        assert published == ["record", "summary"]


class TestARestatedTranscriptIsNotRepeatedSpeech:
    """One service restates the whole turn on every final; the rest send one.

    The aggregator appends each final, which is right for every service that
    sends one per turn and triples the caller's words for the one that does
    not. The transcript is what a judge reads and what a word-level comparison
    counts.

    The correction is a statement about transcripts, not about a vendor: pass on
    only the part of a final that is new. For a service sending one final per
    turn it does nothing, which is the test of whether it is fair.
    """

    @staticmethod
    async def _through(*texts):
        import asyncio

        from pipecat.frames.frames import Frame, StartFrame, TranscriptionFrame, UserStartedSpeakingFrame
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
        from pipecat.utils.time import time_now_iso8601

        kept: list[str] = []

        class Sink(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, TranscriptionFrame):
                    kept.append(frame.text)

        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask

        filter_ = bot.RestatementIsNotSpeech()

        class Source(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    self.create_task(self._script())
                await self.push_frame(frame, direction)

            async def _script(self):
                await asyncio.sleep(0.05)
                await self.push_frame(UserStartedSpeakingFrame())
                for text in texts:
                    if text is None:
                        await self.push_frame(UserStartedSpeakingFrame())
                        continue
                    await self.push_frame(TranscriptionFrame(text, "", time_now_iso8601()))
                    await asyncio.sleep(0.02)
                await asyncio.sleep(0.3)

        task = PipelineTask(Pipeline([Source(), filter_, Sink()]), params=PipelineParams())
        runner = PipelineRunner(handle_sigint=False)
        running = asyncio.create_task(runner.run(task))
        await asyncio.sleep(1.0)
        await task.stop_when_done()
        await asyncio.wait_for(running, timeout=30)
        return kept, filter_

    @pytest.mark.asyncio
    async def test_a_cumulative_turn_is_reassembled_once(self):
        # A service that restates the whole turn on every final.
        kept, filter_ = await self._through(
            "Hi, I'd like to book",
            "Hi, I'd like to book a new appointment.",
            "Hi, I'd like to book a new appointment.",
        )
        # What the aggregator would append is what the service last reported.
        assert " ".join(kept) == "Hi, I'd like to book a new appointment."
        assert filter_.restatements == 2

    @pytest.mark.asyncio
    async def test_one_final_per_turn_is_untouched(self):
        # Every other service on the board. A correction that changed these rows
        # would be a patch aimed at one vendor rather than a fix.
        kept, filter_ = await self._through("I need to book an appointment.")
        assert kept == ["I need to book an appointment."]
        assert filter_.restatements == 0

    @pytest.mark.asyncio
    async def test_a_new_turn_starts_again(self):
        # The same words in a later turn are new speech, not a restatement.
        kept, _ = await self._through("Yes, that's correct.", None, "Yes, that's correct.")
        assert kept == ["Yes, that's correct.", "Yes, that's correct."]

    @pytest.mark.asyncio
    async def test_genuinely_new_speech_survives(self):
        kept, _ = await self._through("No.", "Wait, actually yes.")
        assert " ".join(kept) == "No. Wait, actually yes."

    @pytest.mark.asyncio
    async def test_punctuation_does_not_make_a_restatement_look_new(self):
        # The same service rewrites "July 8th." as "July 8th if possible." on
        # the next pass. Compared byte for byte that is a fresh sentence, and
        # the whole thing is appended again.
        kept, filter_ = await self._through(
            "July 8th.", "July 8th if possible.", "July 8th if possible.",
        )
        assert " ".join(kept) == "July 8th. if possible."
        assert filter_.restatements == 2

    @pytest.mark.asyncio
    async def test_a_shorter_rewrite_is_not_appended(self):
        # It also revises downwards: "Perfect, got it." becomes "Perfect, got."
        # The longer version stands; appending the shorter one would say it twice.
        kept, filter_ = await self._through("Perfect, got it.", "Perfect, got.")
        assert " ".join(kept) == "Perfect, got it."
        assert filter_.restatements == 1


class TestTheSpeechHalfOfACostIsRecorded:
    """One provider bills its speech model by the second, and only logs it.

    Its token counts come from the *backend* text model it delegates to, which
    is the cheaper half. A row priced from those alone understates the call by
    most of it, and would sit on a board beside rows that are complete.
    """

    @pytest.mark.asyncio
    async def test_the_seconds_reach_the_record(self):
        reported = []

        class LiveService:
            async def _report_usage(self, usage):
                reported.append(usage)

        meter = bot.UsageMeter()
        service = LiveService()
        bot.capture_live_audio(service, meter)
        # Reported cumulatively during the call, so the last figure is the call's.
        await service._report_usage(SimpleNamespace(seconds=42.0))
        await service._report_usage(SimpleNamespace(seconds=104.0))
        assert meter.as_metadata()["usage"]["live_audio_seconds"] == 104.0
        assert len(reported) == 2, "the service's own reporting must still happen"

    @pytest.mark.asyncio
    async def test_a_service_that_bills_by_the_token_is_untouched(self):
        class TokenService:
            pass

        meter = bot.UsageMeter()
        bot.capture_live_audio(TokenService(), meter)
        assert "live_audio_seconds" not in meter.as_metadata()["usage"]


class TestSpeechTokensAreKeptApartFromText:
    """A row billed at one rate for speech and another for text needs both counts."""

    @staticmethod
    def _event(delta_in, delta_out, total_in, total_out):
        return {"usageEvent": {"details": {
            "delta": {"input": {"speechTokens": delta_in[0], "textTokens": delta_in[1]},
                      "output": {"speechTokens": delta_out[0], "textTokens": delta_out[1]}},
            "total": {"input": {"speechTokens": total_in[0], "textTokens": total_in[1]},
                      "output": {"speechTokens": total_out[0], "textTokens": total_out[1]}},
        }}}

    @pytest.mark.asyncio
    async def test_the_running_speech_totals_reach_the_record(self):
        handled = []

        class SpeechService:
            async def _handle_usage_event(self, event_json):
                handled.append(event_json)

        meter = bot.UsageMeter()
        service = SpeechService()
        bot.capture_speech_tokens(service, meter)
        await service._handle_usage_event(self._event((40, 900), (0, 0), (40, 900), (0, 0)))
        await service._handle_usage_event(self._event((25, 0), (120, 30), (65, 900), (120, 30)))
        usage = meter.as_metadata()["usage"]
        assert usage["input_audio_tokens"] == 65
        assert usage["output_audio_tokens"] == 120
        assert len(handled) == 2, "the service's own reporting must still happen"

    @pytest.mark.asyncio
    async def test_a_service_without_the_split_is_untouched(self):
        class TokenService:
            pass

        meter = bot.UsageMeter()
        bot.capture_speech_tokens(TokenService(), meter)
        assert "input_audio_tokens" not in meter.as_metadata()["usage"]

    def test_the_framework_still_collapses_the_split(self):
        # Tripwire: if the framework starts reporting speech apart, this wrapper
        # becomes a second writer of the same fields and should go.
        from pipecat.services.aws.nova_sonic.llm import AWSNovaSonicLLMService

        source = inspect.getsource(AWSNovaSonicLLMService._handle_usage_event)
        assert "input_audio_tokens" not in source
        assert 'get("speechTokens", 0) + input_tokens.get("textTokens", 0)' in source

    def test_every_call_captures_both(self):
        source = inspect.getsource(bot.run_bot)
        assert "capture_live_audio(llm, meter)" in source
        assert "capture_speech_tokens(llm, meter)" in source


class TestARewrittenWordIsStillTheSameTurn:
    """The same service also corrects words as it goes, not only adds them.

    "Hi, I'd like to book an" becomes "Hi, I'd like to book a new appointment."
    Compared word for word those diverge at the article, so a strict test reads
    the second as a new sentence and appends the whole thing again. Two versions
    that agree on most of their words are the same words, rewritten.
    """

    @staticmethod
    def _run(*finals: str) -> str:
        """What the aggregator would end up with, without a pipeline."""
        import asyncio

        from pipecat.frames.frames import TranscriptionFrame, UserStartedSpeakingFrame
        from pipecat.processors.frame_processor import FrameDirection
        from pipecat.utils.time import time_now_iso8601

        filter_ = bot.RestatementIsNotSpeech()
        kept: list[str] = []

        async def push(frame, direction=FrameDirection.UPSTREAM):
            if isinstance(frame, TranscriptionFrame):
                kept.append(frame.text)

        filter_.push_frame = push

        async def drive():
            await filter_.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            for text in finals:
                await filter_.process_frame(
                    TranscriptionFrame(text, "", time_now_iso8601()), FrameDirection.UPSTREAM
                )

        asyncio.run(drive())
        return " ".join(kept)

    def test_a_corrected_word_does_not_repeat_the_sentence(self):
        said = self._run(
            "Hi, I'd like to book an",
            "Hi, I'd like to book a new appointment.",
            "Hi, I'd like to book a new appointment.",
        )
        # The stray article survives -- what was already reported cannot be
        # withdrawn -- but the sentence is said once, not three times.
        assert said.count("appointment") == 1, said
        assert said.lower().count("hi") == 1, said

    def test_two_different_utterances_are_both_kept(self):
        said = self._run("I need to cancel.", "Actually, let me reschedule instead.")
        assert said == "I need to cancel. Actually, let me reschedule instead."


class TestOneFinalPerItemReachesTheTranscript:
    """A realtime service that names the item a final belongs to may send several
    finals for it -- repeated, extended, or with a word rewritten -- and the
    caller's message is the latest of them, said once.

    Replayed through the real realtime user aggregator, with the restatement
    filter in front of it and turn starts where the service announced them. The
    filter's memory ends at every turn start, the aggregator's only when it
    writes to the context, so a sequence that crosses a turn start is the one
    that used to come out repeated.
    """

    TURN, WRITE = "turn", "write"

    @staticmethod
    async def _replay(*steps):
        from pipecat.frames.frames import (
            Frame, StartFrame, TranscriptionFrame, UserStartedSpeakingFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
        from pipecat.utils.time import time_now_iso8601

        aggregators = bot.BenchAggregators(
            LLMContext(), realtime_service_mode=True,
            user_params=bot.user_aggregator_params(realtime=True),
        )
        user = aggregators.user()
        written: list[str] = []

        @user.event_handler("on_user_turn_message_added")
        async def _written(_aggregator, message):
            written.append(message.content)

        class Source(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    self.create_task(self._script())

            async def _script(self):
                await asyncio.sleep(0.05)
                for step in steps:
                    if step == TestOneFinalPerItemReachesTheTranscript.TURN:
                        await self.push_frame(UserStartedSpeakingFrame())
                    elif step == TestOneFinalPerItemReachesTheTranscript.WRITE:
                        await asyncio.sleep(0.05)
                        await user.push_aggregation()
                    else:
                        item, text = step
                        result = SimpleNamespace(item_id=item) if item else None
                        await self.push_frame(TranscriptionFrame(text, "", time_now_iso8601(), result=result))
                    await asyncio.sleep(0.02)

        task = PipelineTask(Pipeline([Source(), bot.RestatementIsNotSpeech(), user]), params=PipelineParams())
        running = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
        await asyncio.sleep(0.3 + 0.1 * len(steps))
        await task.stop_when_done()
        await asyncio.wait_for(running, timeout=30)
        return written

    @pytest.mark.asyncio
    async def test_repeated_finals_cross_a_turn_start_and_are_said_once(self):
        # The service announced a new turn mid-utterance, and the one-word final
        # before it had nothing for the filter to match against.
        written = await self._replay(
            self.TURN, ("a", "Hi."), self.TURN, ("a", "Hi."), ("a", "Hi, I'd like to book."),
            ("a", "Hi, I'd like to book a check-up."), ("a", "Hi, I'd like to book a check-up."),
            ("a", "Hi, I'd like to book a check-up."), self.WRITE,
        )
        assert written == ["Hi, I'd like to book a check-up."]

    @pytest.mark.asyncio
    async def test_a_one_word_final_repeated_is_one_word(self):
        written = await self._replay(self.TURN, ("a", "Okay."), ("a", "Okay."), ("a", "Okay."), self.WRITE)
        assert written == ["Okay."]

    @pytest.mark.asyncio
    async def test_a_rewritten_word_does_not_survive_its_rewrite(self):
        # Appending only the new tail kept the old punctuation in the middle:
        # "... call back. now."
        written = await self._replay(
            self.TURN, ("a", "Okay, I'll call"), ("a", "Okay, I'll call back."), ("a", "Okay, I'll call back now."),
            self.WRITE,
        )
        assert written == ["Okay, I'll call back now."]

    @pytest.mark.asyncio
    async def test_a_final_after_the_write_does_not_open_the_next_message(self):
        written = await self._replay(
            self.TURN, ("a", "Yes, that's right."), self.WRITE, ("a", "Yes, that's right."),
            self.TURN, ("b", "My name is Sam."), self.WRITE,
        )
        assert written == ["Yes, that's right.", "My name is Sam."]

    @pytest.mark.asyncio
    async def test_two_items_in_one_message_are_both_kept(self):
        written = await self._replay(
            self.TURN, ("a", "I need to cancel."), self.TURN, ("b", "Actually, let me reschedule."), self.WRITE,
        )
        assert written == ["I need to cancel. Actually, let me reschedule."]

    @pytest.mark.asyncio
    async def test_finals_without_an_item_are_still_trimmed_by_the_filter(self):
        written = await self._replay(
            self.TURN, (None, "Hi, I'd like to book"), (None, "Hi, I'd like to book a new appointment."), self.WRITE,
        )
        assert written == ["Hi, I'd like to book a new appointment."]


class TestTheMiddleOutcomeSurvivesTheExport:
    """A record found after speech bent an argument is neither a hit nor a miss,
    and the payload has to say so: a bare matched flag hides it."""

    @staticmethod
    def _trace():
        trace = bot.ToolTrace()
        trace.record("lookup_patient", {"phone": "1"}, False, {}, 0.0, "fuzzy")
        trace.record("book_appointment", {"id": "2"}, True, {}, 0.0, "exact")
        return trace.as_metadata()["tool_calls"]

    def test_a_nearest_record_is_reported_as_such(self):
        assert self._trace()[0]["resolution"] == "fuzzy"

    def test_it_is_not_flattened_into_the_matched_flag(self):
        fuzzy = self._trace()[0]
        assert fuzzy["matched"] is False and fuzzy["resolution"] != "none"

    def test_an_outright_match_still_says_exact(self):
        assert self._trace()[1]["resolution"] == "exact"


class TestHowLongTheAgentTookToAnswer:
    """Timed from our own detector hearing the caller stop, because that instant
    is the same on every row -- a service that decides its own turns is measured
    from where a service whose turns this pipeline decides is measured."""

    @staticmethod
    def _narrator():
        return bot.CallNarrator()

    def test_a_greeting_is_not_a_reply(self):
        narrator = self._narrator()
        narrator._agent_speaking = False
        assert narrator.timing() == {}

    def test_the_interval_is_reported_with_its_spread(self):
        narrator = self._narrator()
        narrator.replies = [0.4, 0.9, 1.1, 3.0]
        reply = narrator.timing()["reply"]
        assert (reply["count"], reply["p50_ms"], reply["max_ms"]) == (4, 1100, 3000)

    def test_endpointing_is_reported_beside_it_not_inside_it(self):
        narrator = self._narrator()
        narrator.replies, narrator.endpointing = [1.0], [0.6]
        timing = narrator.timing()
        assert timing["reply"]["p50_ms"] == 1000 and timing["endpointing"]["p50_ms"] == 600

    def test_a_call_with_no_reply_exports_nothing_rather_than_zero(self):
        assert "reply" not in self._narrator().timing()

    @pytest.mark.asyncio
    async def test_every_turn_is_kept_with_when_in_the_call_it_happened(self):
        # The spread is a summary; the turns are the measurement, and a later
        # reading lines them up with the platform's own per-turn figures.
        import asyncio

        from pipecat.frames.frames import (
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
            UserStoppedSpeakingFrame,
            VADUserStoppedSpeakingFrame,
        )
        from pipecat.observers.base_observer import FramePushed
        from pipecat.processors.frame_processor import FrameDirection

        bot.start_call_clock("turns")
        narrator = self._narrator()

        async def push(frame):
            await narrator.on_push_frame(FramePushed(
                source=None, destination=None, frame=frame, direction=FrameDirection.DOWNSTREAM, timestamp=0))

        for _ in range(2):
            await push(VADUserStoppedSpeakingFrame())
            await asyncio.sleep(0.02)
            await push(UserStoppedSpeakingFrame())
            await asyncio.sleep(0.03)
            await push(BotStartedSpeakingFrame())
            await push(BotStoppedSpeakingFrame())

        timing = narrator.timing()
        replies, endpointing = timing["reply"]["turns"], timing["endpointing"]["turns"]
        assert len(replies) == len(endpointing) == timing["reply"]["count"] == 2
        assert all(turn["ms"] >= 45 for turn in replies)
        assert all(15 <= turn["ms"] < replies[0]["ms"] for turn in endpointing)
        assert replies[0]["caller_stopped_at_s"] < replies[1]["caller_stopped_at_s"]
        assert replies[0]["caller_stopped_at_s"] == endpointing[0]["caller_stopped_at_s"]


class TestEveryRowIsCheckedWhetherOrNotItLooksWrong:
    """The checks that run on every call, in the order that matters: before
    anyone has decided the row is worth examining.

    A fault is otherwise only ever found in a row someone thought to look at,
    and the row nobody looks at is the one that looks fine. These say whether
    the call was delivered and answered as a call -- not whether the model was
    any good at it."""

    @staticmethod
    def _narrator():
        return bot.CallNarrator()

    def test_a_steady_call_reports_that_the_checks_ran(self):
        narrator = self._narrator()
        narrator.replies = [1.0, 1.2, 0.9, 1.1]
        narrator.caller_turns, narrator.audible_turns = 4, 4
        assert narrator.integrity()["checks"] == ["ok"]

    def test_replies_that_grow_through_a_call_are_named(self):
        # A slow model is slow evenly. A session falling behind the audio it is
        # sent gets slower as the call goes on, and only the second half shows it.
        narrator = self._narrator()
        narrator.replies = [1.0, 1.2, 12.0, 20.0]
        narrator.caller_turns, narrator.audible_turns = 4, 4
        report = narrator.integrity()
        assert "replies_drifting" in report["checks"]
        assert report["reply_drift_ms"] > 2000

    def test_a_uniformly_slow_model_is_not_a_broken_row(self):
        narrator = self._narrator()
        narrator.replies = [8.0, 8.2, 8.1, 8.3]
        narrator.caller_turns, narrator.audible_turns = 4, 4
        assert narrator.integrity()["checks"] == ["ok"]

    def test_caller_turns_that_drew_no_reply_are_named(self):
        narrator = self._narrator()
        narrator.caller_turns, narrator.audible_turns = 10, 2
        assert "turns_unanswered" in narrator.integrity()["checks"]
        assert narrator.integrity()["answered"] == "2/10"

    def test_a_call_where_neither_side_spoke_is_named(self):
        assert "silent_call" in self._narrator().integrity()["checks"]

    def test_audio_arriving_slower_than_the_clock_is_named(self):
        clock = bot.AudioClock()
        clock.add(-4.0)  # four seconds of audio short of the time that has passed
        narrator = bot.CallNarrator(clock)
        narrator.caller_turns, narrator.audible_turns = 4, 4
        report = narrator.integrity()
        assert "audio_in_starved" in report["checks"]
        assert report["audio_in_drift_ms"] == -4000

    def test_one_call_does_not_read_the_clock_of_the_one_before_it(self):
        """The accumulator is a process-level object; the narrator is per call.

        A narrator that reached for the global rather than being handed one
        would report the previous call's audio on this call's row."""
        busy = bot.AudioClock()
        busy.add(600.0)
        fresh = bot.CallNarrator()
        fresh.caller_turns, fresh.audible_turns = 4, 4
        assert "audio_in_drift_ms" not in fresh.integrity()

    @staticmethod
    def _clock(ticks: list[float]) -> "bot.AudioClock":
        stamps = iter(ticks)
        return bot.AudioClock(now=lambda: next(stamps))

    def test_the_tail_after_the_caller_stops_is_not_missing_caller_audio(self):
        """A call ends with the agent talking, tools finishing and the transport
        closing. Caller audio has rightly stopped by then, so a reading taken at
        the end would report the whole tail as audio that never arrived."""
        clock = self._clock([0.0, 0.02, 0.04])
        for _ in range(3):
            clock.add(0.02)
        narrator = bot.CallNarrator(clock)
        narrator.caller_turns, narrator.audible_turns = 4, 4
        # No clock is read after the last buffer, so no tail can enter the figure.
        assert narrator.integrity()["checks"] == ["ok"]

    def test_audio_missing_while_the_caller_is_still_speaking_is_still_named(self):
        """The counterpart: a gap that opens between two caller buffers is the one
        worth reporting, and taking the reading early must not hide it."""
        clock = self._clock([0.0, 1.0, 8.0])
        for _ in range(3):
            clock.add(1.0)  # the third buffer is five seconds late
        narrator = bot.CallNarrator(clock)
        narrator.caller_turns, narrator.audible_turns = 4, 4
        report = narrator.integrity()
        assert "audio_in_starved" in report["checks"]
        assert report["audio_in_drift_ms"] == -5000

    def test_a_live_call_delivers_one_second_of_audio_per_second(self):
        clock = bot.AudioClock()
        assert clock.drift() is None
        clock.add(1.0)
        # Wall time has barely moved, so a second of audio is a second ahead.
        assert 0.9 < clock.drift() <= 1.0


class TestAFailingServiceIsNamedNotScoredAsAnAnswer:
    """A service that errs, goes quiet or stops hearing the caller produces a
    call that reads like a model that answered badly. These checks name it, so
    the board can count those runs apart from the model's own misses."""

    class _Clock:
        def __init__(self) -> None:
            self.t = 0.0

        def __call__(self) -> float:
            return self.t

    def _narrate(self, *steps):
        """Frames at chosen moments: each step is a time in seconds, a frame, or a callable."""
        import asyncio

        from pipecat.observers.base_observer import FramePushed
        from pipecat.processors.frame_processor import FrameDirection

        clock = self._Clock()
        narrator = bot.CallNarrator(now=clock)

        async def run():
            for step in steps:
                if isinstance(step, (int, float)):
                    clock.t = float(step)
                elif callable(step) and not hasattr(step, "id"):
                    step(narrator)
                else:
                    await narrator.on_push_frame(FramePushed(
                        source=None, destination=None, frame=step,
                        direction=FrameDirection.DOWNSTREAM, timestamp=0))

        asyncio.run(run())
        return narrator, clock

    @staticmethod
    def _frames():
        from pipecat.frames import frames
        return frames

    def test_a_reply_the_service_started_but_never_voiced_is_not_an_answer(self):
        f = self._frames()
        narrator, _ = self._narrate(
            f.UserStartedSpeakingFrame(), f.UserStoppedSpeakingFrame(),
            f.LLMFullResponseStartFrame(), f.LLMFullResponseEndFrame(),
            f.UserStartedSpeakingFrame(), f.UserStoppedSpeakingFrame(),
            f.LLMFullResponseStartFrame(), f.LLMFullResponseEndFrame(),
        )
        report = narrator.integrity()
        assert narrator.agent_turns == 2
        assert report["answered"] == "0/2"
        assert "turns_unanswered" in report["checks"]

    def _pieces_then_one_reply(self, service_answers):
        # A caller who answers in four pieces, which a service deciding its own
        # turns waits through and answers once.
        import asyncio

        from pipecat.observers.base_observer import FramePushed
        from pipecat.processors.frame_processor import FrameDirection

        f = self._frames()
        narrator = bot.CallNarrator(service_answers=service_answers)
        frames = [f.BotStartedSpeakingFrame(), f.BotStoppedSpeakingFrame()]
        for _ in range(4):
            frames += [f.UserStartedSpeakingFrame(), f.UserStoppedSpeakingFrame()]
        frames += [f.BotStartedSpeakingFrame(), f.BotStoppedSpeakingFrame()]

        async def run():
            for frame in frames:
                await narrator.on_push_frame(FramePushed(
                    source=None, destination=None, frame=frame,
                    direction=FrameDirection.DOWNSTREAM, timestamp=0))

        asyncio.run(run())
        return narrator.integrity()

    def test_pieces_the_service_answered_once_count_as_one_turn(self):
        report = self._pieces_then_one_reply(service_answers=True)
        assert report["answered"] == "1/1"
        assert "turns_unanswered" not in report["checks"]

    def test_pieces_count_separately_where_the_pipeline_decides_the_answer(self):
        report = self._pieces_then_one_reply(service_answers=False)
        assert report["answered"] == "2/4"
        assert "turns_unanswered" in report["checks"]

    def test_an_error_during_the_call_is_named_with_its_message_once(self):
        f = self._frames()
        narrator, _ = self._narrate(
            1.0, f.ErrorFrame("model currently not available"),
            2.0, f.ErrorFrame("model currently not available"),
            3.0, f.ErrorFrame("Error code: 400"),
        )
        report = narrator.integrity()
        assert "service_error" in report["checks"]
        assert report["service_errors"]["count"] == 3
        assert report["service_errors"]["messages"] == ["model currently not available", "Error code: 400"]

    def test_an_error_the_teardown_throws_is_kept_apart(self):
        f = self._frames()
        narrator, _ = self._narrate(
            1.0, f.CancelFrame(),
            2.0, f.ErrorFrame("The session is closing and cannot accept new client events."),
        )
        report = narrator.integrity()
        assert "service_error" not in report["checks"]
        assert report["teardown_errors"] == 1

    def test_a_turn_the_caller_gave_up_waiting_on_is_a_stall(self):
        f = self._frames()
        narrator, _ = self._narrate(
            0.0, f.VADUserStartedSpeakingFrame(), 2.0, f.VADUserStoppedSpeakingFrame(),
            13.0, f.VADUserStartedSpeakingFrame(),  # eleven seconds of nothing, then "hello?"
            14.0, f.VADUserStoppedSpeakingFrame(), 15.5, f.BotStartedSpeakingFrame(),
        )
        report = narrator.integrity()
        assert "reply_stalled" in report["checks"]
        assert [(s["owed"], s["ms"], s["answered"]) for s in report["stalls"]] == [("reply", 11000, False)]

    def test_a_slow_reply_that_arrives_is_not_a_stall(self):
        f = self._frames()
        narrator, _ = self._narrate(
            0.0, f.VADUserStoppedSpeakingFrame(), 8.5, f.BotStartedSpeakingFrame(),
            10.0, f.BotStoppedSpeakingFrame(), 11.0, f.VADUserStartedSpeakingFrame(),
            11.5, f.VADUserStoppedSpeakingFrame(), 12.0, f.VADUserStartedSpeakingFrame(),  # a pause mid-turn
        )
        assert "reply_stalled" not in narrator.integrity()["checks"]

    def test_a_greeting_that_comes_half_a_minute_late_is_a_stall(self):
        f = self._frames()
        narrator, _ = self._narrate(0.0, lambda n: n.caller_connected(), 33.0, f.BotStartedSpeakingFrame())
        report = narrator.integrity()
        assert [(s["owed"], s["ms"], s["answered"]) for s in report["stalls"]] == [("greeting", 33000, True)]

    def test_a_wait_still_open_when_the_call_ends_is_a_stall(self):
        f = self._frames()
        narrator, _ = self._narrate(0.0, f.VADUserStoppedSpeakingFrame(), 10.5, f.CancelFrame())
        report = narrator.integrity()
        assert [(s["ms"], s["answered"]) for s in report["stalls"]] == [(10500, False)]

    def test_caller_turns_the_service_never_transcribed_are_named(self):
        f = self._frames()
        narrator, clock = self._narrate(
            0.0, f.UserStartedSpeakingFrame(), f.TranscriptionFrame("hi", "", "t"),
            5.0, f.UserStartedSpeakingFrame(),
            16.0, f.UserStartedSpeakingFrame(),
            27.0, f.UserStartedSpeakingFrame(),
            30.0,
        )
        report = narrator.integrity()
        assert "caller_audio_unacknowledged" in report["checks"]
        # The last turn is three seconds old; its transcript may still be on the way.
        assert report["unheard_turns"] == 2

    def test_one_transcript_for_several_turns_hears_all_of_them(self):
        f = self._frames()
        narrator, _ = self._narrate(
            0.0, f.UserStartedSpeakingFrame(), 4.0, f.UserStartedSpeakingFrame(),
            8.0, f.UserStartedSpeakingFrame(), 9.0, f.TranscriptionFrame("all three turns", "", "t"),
            40.0,
        )
        assert "caller_audio_unacknowledged" not in narrator.integrity()["checks"]


class TestAToolResultReachesTheModelThatAskedForIt:
    """A realtime service learns what a tool returned from the context frame the
    assistant aggregator pushes upstream, and from nothing else. A caller who
    talks over the agent while that push is waiting must not cost the model the
    answer -- otherwise it asks for the same tool again, and the call is scored
    with a duplicate."""

    @staticmethod
    def _assistant(realtime: bool = True):
        from pipecat.processors.aggregators.llm_context import LLMContext

        return bot.BenchAggregators(LLMContext([]), realtime_service_mode=realtime).assistant()

    @staticmethod
    async def _narrated_tool_call_then_barge_in(assistant) -> None:
        """The caller talks over the narration: the user half announces the
        turn, broadcasts an interruption, and the transport reports the agent
        has stopped. The caller's turn ends a moment later."""
        from pipecat.frames.frames import (
            BotStoppedSpeakingFrame,
            InterruptionFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
        )
        from pipecat.processors.frame_processor import FrameDirection

        await narrate_a_tool_call(assistant, cancel_on_interruption=False)
        for frame in [
            UserStartedSpeakingFrame(),
            InterruptionFrame(),
            BotStoppedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
        ]:
            await assistant.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def test_a_result_interrupted_by_the_caller_is_delivered_once_the_turn_ends(self):
        from pipecat.processors.frame_processor import FrameDirection

        assistant = self._assistant()
        pushed = spy_on_pushes(assistant)
        await self._narrated_tool_call_then_barge_in(assistant)
        # One downstream push records the cut-off narration; exactly one upstream
        # push tells the model what the tool returned.
        assert pushed.count(FrameDirection.UPSTREAM) == 1
        assert pushed[-1] is FrameDirection.UPSTREAM
        assert assistant._push_context_on_bot_stopped_speaking is False
        results = [m for m in assistant.context.get_messages() if m.get("role") == "tool"]
        assert [m.get("tool_call_id") for m in results] == ["call-1"]

    async def test_a_cascade_row_leaves_the_delivery_to_the_half_that_owns_it(self):
        """There the user half pushes the context at turn end regardless, so a
        second push here would answer the same turn twice."""
        from pipecat.processors.frame_processor import FrameDirection

        assistant = self._assistant(realtime=False)
        pushed = spy_on_pushes(assistant)
        await self._narrated_tool_call_then_barge_in(assistant)
        assert FrameDirection.UPSTREAM not in pushed
        assert assistant._push_context_on_bot_stopped_speaking is False

    async def test_the_framework_still_needs_this(self):
        """The one test that should fail on a framework upgrade.

        This works around a defect: when the caller interrupts, the stock
        aggregator records the cut-off utterance with a downstream push that
        clears the pending delivery, then resets, and never retries. If that
        stops being true the workaround is not merely unnecessary, it pushes a
        second time and the row records an answer the caller never prompted --
        so this asserts the defect is still there, and fails loudly when it is
        not."""
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMContextAggregatorPair,
        )
        from pipecat.processors.frame_processor import FrameDirection

        stock = LLMContextAggregatorPair(LLMContext([]), realtime_service_mode=True).assistant()
        pushed = spy_on_pushes(stock)
        await self._narrated_tool_call_then_barge_in(stock)
        assert FrameDirection.UPSTREAM not in pushed, (
            "the framework now delivers a tool result interrupted by a barge-in; "
            "delete DeliversToolResults and BenchAggregators"
        )


class TestAResultThatLandsWhileTheCallerIsTalkingIsNotLost:
    """The model calls a tool as the caller starts a new sentence, and the result
    comes back before the caller has finished. The stock aggregator skips the
    push then and remembers nothing, so a realtime model waits, asks for the
    same tool again with the same arguments, and the call is scored with a
    duplicate -- or it never hears the answer at all."""

    @staticmethod
    def _assistant(*, realtime: bool = True, deliver_immediately: bool = False, stock: bool = False):
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair

        pair = LLMContextAggregatorPair if stock else bot.BenchAggregators
        kwargs = {} if stock else {"deliver_immediately": deliver_immediately}
        return pair(LLMContext([]), realtime_service_mode=realtime, **kwargs).assistant()

    @staticmethod
    async def _result_during_the_callers_turn(assistant):
        """Upstream pushes by the time the result lands, and once the caller stops."""
        from pipecat.frames.frames import (
            FunctionCallFromLLM,
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            FunctionCallsStartedFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
        )
        from pipecat.processors.frame_processor import FrameDirection

        pushes = spy_on_pushes(assistant)

        def upstream():
            return len([d for d in pushes if d is FrameDirection.UPSTREAM])

        call = {"function_name": "lookup", "tool_call_id": "call-1", "arguments": {"id": 1}}
        for frame in [
            UserStartedSpeakingFrame(),
            make_frame(FunctionCallsStartedFrame,
                       function_calls=[make_frame(FunctionCallFromLLM, **call, context=None)]),
            make_frame(FunctionCallInProgressFrame, **call, cancel_on_interruption=False),
            make_frame(FunctionCallResultFrame, **call, result={"found": True}, run_llm=None, properties=None),
        ]:
            await assistant.process_frame(frame, FrameDirection.DOWNSTREAM)
        at_result = upstream()
        await assistant.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        return at_result, upstream()

    async def test_a_row_that_only_forwards_the_result_gets_it_at_once(self):
        # Forwarding prompts nothing, so the caller is not talked over.
        assert await self._result_during_the_callers_turn(self._assistant(deliver_immediately=True)) == (1, 1)

    async def test_a_row_that_answers_on_a_result_gets_it_when_the_caller_stops(self):
        # Delivering now would start a reply over the caller.
        assert await self._result_during_the_callers_turn(self._assistant()) == (0, 1)

    async def test_a_cascade_row_leaves_it_to_the_turn_end(self):
        assert await self._result_during_the_callers_turn(self._assistant(realtime=False)) == (0, 0)

    async def test_the_framework_still_drops_it(self):
        """Fails when the framework starts delivering this itself; the override then pushes twice."""
        assert await self._result_during_the_callers_turn(self._assistant(stock=True)) == (0, 0), (
            "the framework now delivers a result that lands during the caller's turn; "
            "delete the caller-speaking branch of DeliversToolResults"
        )


class TestAResumedGeminiSessionIsNotToldOldResultsAgain:
    """The service resumes a dropped connection from a handle the server gave
    it, so the server still holds every tool result already delivered. The
    reconnect must not make the next context frame deliver them all again."""

    @staticmethod
    def _service(service_class):
        svc = service_class(api_key="unused")
        svc._completed_tool_calls = {"call-1"}
        svc._tool_call_id_to_name = {"call-1": "lookup"}
        connected: list = []

        async def disconnect():  # what the framework's own disconnect does to these
            svc._completed_tool_calls = set()
            svc._tool_call_id_to_name = {}

        async def connect(session_resumption_handle=None):
            connected.append(session_resumption_handle)

        svc._disconnect, svc._connect = disconnect, connect
        return svc, connected

    async def test_a_resume_keeps_what_was_already_delivered(self):
        svc, connected = self._service(bot.gemini_service_class())
        svc._session_resumption_handle = "handle"
        await svc._reconnect()
        assert connected == ["handle"]
        assert svc._completed_tool_calls == {"call-1"}
        assert svc._tool_call_id_to_name == {"call-1": "lookup"}

    async def test_a_fresh_reconnect_starts_clean_as_before(self):
        """Without a handle the framework re-seeds the history itself, and marks
        those results delivered as it goes; nothing to carry over."""
        svc, connected = self._service(bot.gemini_service_class())
        await svc._reconnect()
        assert connected == [None]
        assert svc._completed_tool_calls == set()

    async def test_the_framework_still_needs_this(self):
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        svc, _ = self._service(GeminiLiveLLMService)
        svc._session_resumption_handle = "handle"
        await svc._reconnect()
        assert svc._completed_tool_calls == set(), (
            "the framework now keeps delivered tool results across a resumed session; "
            "delete gemini_service_class"
        )


class TestARowSaysWhereItDiffersFromTheOthers:
    """One pipeline answers every row, but the session opened at the top of it is
    not identical, because these services do not offer the same contract. What
    differs is the part of a result that is ours rather than the model's, so it
    travels with the score."""

    def test_every_native_row_declares_the_same_set(self):
        expected = {"endpointing", "service_vad", "interruptions",
                    "caller_transcription", "input_rate", "result_delivery"}
        for key in bot.PROVIDERS:
            assert set(record_for(key)["divergences"]) == expected, key

    def test_a_cascade_row_declares_it_too(self):
        server = bot.load_agent(asked())
        for key, text in bot.TEXT_MODELS.items():
            record = bot.cascade_record(key, text, "m", server, asked())
            assert record["divergences"]["endpointing"] == "stt", key

    def test_the_declared_detector_is_the_one_the_service_is_built_with(self):
        # The declaration and the builder are two places, so they can disagree.
        # This is the check that stops them.
        # Every Gemini row runs the service's own detector at the vendor's
        # defaults, and the record says the service decided the answers.
        for key in ("gemini-live", "gemini-live-standard", "gemini-flash-live"):
            provider = bot.PROVIDERS[key]
            assert provider.service_vad is True, key
            service = provider.build("k", provider.default_model, provider.default_voice, "p", {})
            assert service._vad_disabled is False and service._settings.vad is None, key
            divergences = record_for(key)["divergences"]
            assert divergences["service_vad"] == "on" and divergences["endpointing"] == "provider", key

    def test_the_declared_interruption_owner_is_the_one_in_force(self):
        for key, provider in bot.PROVIDERS.items():
            if provider.turns != "provider":
                continue
            strategies = bot.user_aggregator_params(
                realtime=True, turns=provider.turns, interruptions=provider.interruptions
            ).user_turn_strategies
            declared = record_for(key)["divergences"]["interruptions"]
            assert strategies.enable_interruptions is (declared == "pipeline"), key


class TestVendorDefaultsAreExplicitAndOnTheRecord:
    """A setting the vendor applies when nothing is sent is still a setting.

    Every vendor default that affects a result (a reasoning effort, a detector
    threshold, a pause before answering) is sent explicitly and disclosed.
    """

    def test_no_default_model_is_an_alias(self):
        for key, provider in bot.PROVIDERS.items():
            assert "latest" not in provider.default_model, key

    def test_grok_sends_its_reasoning_effort_and_detector_settings(self):
        provider = bot.PROVIDERS["grok-realtime"]
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        properties = service._settings.session_properties
        assert properties.reasoning.effort == bot.GROK_REASONING
        assert properties.turn_detection.type == "server_vad"
        for name, value in bot.GROK_VAD.items():
            assert getattr(properties.turn_detection, name) == value, name
        record = record_for("grok-realtime")
        assert record["grok_reasoning"] == bot.GROK_REASONING
        assert "threshold 0.85" in record["grok_vad"]

    def test_openai_sends_its_best_reasoning_effort_and_says_so(self):
        provider = bot.PROVIDERS["openai-realtime"]
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        assert service._settings.session_properties.reasoning.effort == bot.OPENAI_REASONING == "high"
        assert record_for("openai-realtime")["openai_reasoning"] == "high"

    def test_gemini_runs_its_thinking_model_at_a_named_level(self):
        provider = bot.PROVIDERS["gemini-live"]
        assert provider.default_model.endswith("-extended-thinking")
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        assert service._settings.thinking.thinking_level.value == bot.GEMINI_THINKING
        # The framework reads the model id to decide the turn waits for the
        # background reasoning to finish, and to not replace the level.
        assert service._expects_interaction_status
        assert service._resolved_thinking_config().thinking_level.value == "HIGH"
        assert record_for("gemini-live")["gemini_thinking_level"] == "HIGH"

    def test_gemini_without_extended_thinking_sends_no_level(self):
        # The plain model rejects a setup naming a level, and without the
        # thinking id the framework neither waits out background reasoning
        # nor forces tools non-blocking.
        provider = bot.PROVIDERS["gemini-live-standard"]
        assert provider.default_model == "models/gemini-3.8-live"
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        assert service._resolved_thinking_config() is None
        assert not service._expects_interaction_status
        assert service._supports_blocking_tools
        assert record_for("gemini-live-standard")["gemini_thinking_level"] == "not sent"

    def test_the_live_backend_reasons_at_a_named_effort(self):
        provider = bot.PROVIDERS["gpt-live"]
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        backend = service._delegation.settings
        assert (backend.model, backend.reasoning.effort) == ("gpt-6-sol", "low")
        record = record_for("gpt-live")
        assert (record["s2s_backend_model"], record["s2s_backend_reasoning"]) == ("gpt-6-sol", "low")

    def test_the_session_names_the_backends_effort(self):
        # Without it in the accepted keys the session's value was dropped and
        # the call ran at the default, with the record saying so and nothing
        # saying it was not what was asked for.
        provider = bot.PROVIDERS["gpt-live"]
        settings = asked(s2s_backend_reasoning="high")
        service = provider.build("k", provider.default_model, provider.default_voice, "p", settings)
        assert service._delegation.settings.reasoning.effort == "high"
        assert record_for("gpt-live", s2s_backend_reasoning="high")["s2s_backend_reasoning"] == "high"

    def test_the_live_backend_sends_no_tier_unless_asked(self):
        provider = bot.PROVIDERS["gpt-live"]
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        assert service._delegation.service_tier is None
        assert record_for("gpt-live")["s2s_backend_service_tier"] == "not sent"

    def test_the_session_names_the_backends_tier(self):
        provider = bot.PROVIDERS["gpt-live"]
        settings = asked(s2s_backend_service_tier="ultrafast")
        service = provider.build("k", provider.default_model, provider.default_voice, "p", settings)
        assert service._delegation.service_tier == "ultrafast"
        assert record_for("gpt-live", s2s_backend_service_tier="ultrafast")["s2s_backend_service_tier"] == "ultrafast"

    def test_the_live_backend_sends_no_cache_key_unless_asked(self):
        provider = bot.PROVIDERS["gpt-live"]
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        assert "prompt_cache_key" not in service._delegation.settings.extra
        assert record_for("gpt-live")["s2s_backend_prompt_cache_key"] == "not sent"

    def test_the_session_names_the_backends_cache_key(self):
        provider = bot.PROVIDERS["gpt-live"]
        settings = asked(s2s_backend_prompt_cache_key="s2shb-run-1")
        service = provider.build("k", provider.default_model, provider.default_voice, "p", settings)
        assert service._delegation.settings.extra == {"prompt_cache_key": "s2shb-run-1"}
        record = record_for("gpt-live", s2s_backend_prompt_cache_key="s2shb-run-1")
        assert record["s2s_backend_prompt_cache_key"] == "s2shb-run-1"

    def test_the_live_backend_keeps_optional_arguments_optional(self):
        # A tool without ``strict`` is strict to the Responses API, which makes
        # every optional parameter required; the framework drops the field.
        provider = bot.PROVIDERS["gpt-live"]
        service = provider.build("k", provider.default_model, provider.default_voice, "p", asked())
        schema = bot.ToolsSchema(standard_tools=[
            bot.FunctionSchema(name="save", description="d", properties={"name": {"type": "string"}, "zip": {"type": "string"}}, required=["name"]),
        ])
        (tool,) = service.get_llm_adapter().to_provider_tools_format(schema)
        assert tool["strict"] is False
        assert tool["parameters"]["required"] == ["name"]

    @pytest.mark.parametrize("key", ["cascade-openai", "cascade-google", "cascade-grok"])
    def test_a_cascade_counterpart_sends_its_level_and_says_so(self, key):
        text = bot.TEXT_MODELS[key]
        assert text.reasoning, key
        service = text.build("k", text.default_model, text.reasoning)
        if key == "cascade-google":
            # Unset, the framework would pick the lowest level the model takes.
            assert service._settings.thinking.thinking_level == text.reasoning
        elif key == "cascade-openai":
            assert service._settings.reasoning.effort == text.reasoning
        else:
            assert service._settings.extra == {"reasoning_effort": text.reasoning}
        assert service._settings.model == text.default_model
        record = bot.cascade_record(key, text, text.default_model, bot.load_agent(asked()), asked())
        assert record["llm_reasoning"] == text.reasoning

    def test_the_cascade_baseline_has_no_reasoning_step(self):
        text = bot.TEXT_MODELS["cascade-baseline"]
        assert text.build("k", text.default_model, text.reasoning)._settings.extra == {}
        record = bot.cascade_record(
            "cascade-baseline", text, text.default_model, bot.load_agent(asked()), asked()
        )
        assert record["llm_reasoning"] == "none"

    def test_qwen_runs_its_audio_model(self):
        provider = bot.PROVIDERS["qwen-realtime"]
        assert (provider.default_model, provider.default_voice) == ("qwen-audio-3.0-realtime-plus", "longanqian")
        assert provider.caller_transcription == "automatic"

    def test_nova_sends_its_endpointing_sensitivity(self, monkeypatch):
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secretpart")
        provider = bot.PROVIDERS["nova-sonic"]
        service = provider.build("AKIAEXAMPLE", provider.default_model, provider.default_voice, "p", asked())
        assert service._settings.endpointing_sensitivity == bot.NOVA_ENDPOINTING
        record = record_for("nova-sonic")
        assert record["nova_endpointing"] == bot.NOVA_ENDPOINTING

    def test_the_live_model_is_told_when_to_delegate_and_the_backend_gets_the_prompt(self):
        provider = bot.PROVIDERS["gpt-live"]
        service = provider.build("k", provider.default_model, provider.default_voice, "AGENT PROMPT", asked())
        live = service._settings.system_instruction
        assert live.startswith("AGENT PROMPT\n\n")
        assert live.endswith(bot.DELEGATION_PROMPT)
        assert "ended" in bot.DELEGATION_PROMPT and "transfer" in bot.DELEGATION_PROMPT
        backend = service._delegation.settings
        assert backend.system_instruction == "AGENT PROMPT"
        assert backend.model == bot.backend_model(asked())
        record = record_for("gpt-live")
        assert record["prompt_addendum"] == "gpt-live-delegation"
        # The name alone would let the section be rewritten with every digest
        # on the record unchanged, so the section is hashed too -- and it is
        # not the prompt digest, which covers the prompt this row shares.
        assert record["prompt_addendum_sha256"] != record["system_prompt_sha256"]
        assert record["prompt_addendum_sha256"] == bot._digest(bot.DELEGATION_PROMPT)

    def test_every_other_row_gets_the_prompt_unchanged(self, monkeypatch):
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secretpart")
        for key in ("openai-realtime", "gemini-live", "grok-realtime", "nova-sonic"):
            provider = bot.PROVIDERS[key]
            service = provider.build("AKIAEXAMPLE", provider.default_model, provider.default_voice, "AGENT PROMPT", asked())
            assert service._settings.system_instruction == "AGENT PROMPT", key

    def test_the_record_separates_who_ended_the_turn_from_who_decided_to_answer(self):
        # Nova and Gemini run their own detector over the whole call and answer on
        # it; the pipeline's local turn only feeds the context. A service with its
        # detector switched off answers on the pipeline's word instead. Same
        # turn_source, different endpointing -- and the difference is a second
        # and a half of reply time.
        import dataclasses

        server = bot.load_agent(asked())
        for key in ("nova-sonic", "gemini-live"):
            record = bot.build_record(key, bot.PROVIDERS[key], "m", "v", server, asked())
            assert record["turn_source"] == "local" and record["divergences"]["endpointing"] == "provider", key
        detector_off = dataclasses.replace(bot.PROVIDERS["gemini-live"], service_vad=False)
        record = bot.build_record("gemini-live", detector_off, "m", "v", server, asked())
        assert record["turn_source"] == "local" and record["divergences"]["endpointing"] == "local"

    def test_the_row_that_takes_its_result_off_the_frame_says_so(self):
        # GPT-Live never reads a tool result out of the context: the service
        # takes it off the frame and answers at once, so neither the wait for
        # the agent to stop speaking nor the immediate push describes it.
        assert bot.PROVIDERS["gpt-live"].results == "service"
        assert record_for("gpt-live")["divergences"]["result_delivery"] == "service"


class TestAConfigurationReconnectOpensANewGeminiSession:
    """A resumed session keeps the setup it was opened with, tools included.

    The framework connects before the context carrying the tools arrives and
    reconnects to apply them. If the server has already issued a resumption
    handle by then, that reconnect resumes the tool-less session and the model
    spends the call unable to call anything. The handle is dropped for that one
    reconnect and kept for every later one.

    These drive the real ``_reconnect`` and read the handle the connection was
    actually opened with, because that is the thing the session is made of --
    a test that stubs the reconnect can only assert that we called ourselves.
    """

    @staticmethod
    def _service(service_class):
        service = gemini_service(service_class)
        service._session_resumption_handle = "handle-from-the-first-connection"
        resumed = []

        async def connect(session_resumption_handle=None):
            resumed.append(session_resumption_handle)

        service._connect = connect
        return service, resumed

    @staticmethod
    def _context_carrying_tools():
        from pipecat.adapters.schemas.function_schema import FunctionSchema
        from pipecat.adapters.schemas.tools_schema import ToolsSchema
        from pipecat.processors.aggregators.llm_context import LLMContext

        return LLMContext(
            [{"role": "assistant", "content": "hello"}],
            tools=ToolsSchema(standard_tools=[FunctionSchema("t", "d", {}, [])]),
        )

    async def test_the_first_context_opens_a_new_session(self):
        service, resumed = self._service(bot.gemini_service_class())
        await service._handle_context(self._context_carrying_tools())
        assert resumed == [None]

    async def test_the_framework_still_resumes_there(self):
        # Tripwire: the day the framework opens a new session for a
        # configuration change, this override is redundant and should go.
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
        service, resumed = self._service(GeminiLiveLLMService)
        await service._handle_context(self._context_carrying_tools())
        assert resumed == ["handle-from-the-first-connection"]

    async def test_a_later_reconnect_still_resumes(self):
        # The mid-call error path: the session is under way, and resuming is
        # the whole point -- a new session there would lose the conversation.
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, resumed = self._service(bot.gemini_service_class())
        service._context = LLMContext([])
        await service._reconnect()
        assert resumed == ["handle-from-the-first-connection"]

    async def test_a_handle_is_not_discarded_for_a_reconnect_that_never_happens(self):
        # A context with nothing to apply does not reconnect, so the handle it
        # arrived with has to survive for the next mid-call error to use.
        from pipecat.processors.aggregators.llm_context import LLMContext

        service, resumed = self._service(bot.gemini_service_class())
        await service._handle_context(LLMContext([{"role": "assistant", "content": "hi"}]))
        assert resumed == []
        assert service._session_resumption_handle == "handle-from-the-first-connection"


class TestAResultIsDeliveredWhileTheAgentIsStillSpeaking:
    """The wait for the agent to stop is the window in which a barge-in withdraws the call.

    A service whose context handling only forwards the result can have it at
    once. One that opens a new response on it keeps the framework's timing, so
    its narration is not cut short.
    """

    @staticmethod
    def _assistant(deliver_immediately: bool):
        from pipecat.processors.aggregators.llm_context import LLMContext

        return bot.BenchAggregators(
            LLMContext([]), realtime_service_mode=True, deliver_immediately=deliver_immediately
        ).assistant()

    @staticmethod
    async def _narrated_tool_call(assistant):
        """Upstream pushes before the agent stops speaking, and after."""
        from pipecat.frames.frames import BotStoppedSpeakingFrame
        from pipecat.processors.frame_processor import FrameDirection

        pushes = spy_on_pushes(assistant)

        def upstream():
            return [d for d in pushes if d is FrameDirection.UPSTREAM]

        await narrate_a_tool_call(assistant)
        before = upstream()
        await assistant.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        return before, upstream()

    async def test_an_immediate_row_delivers_before_the_agent_stops(self):
        before, after = await self._narrated_tool_call(self._assistant(True))
        assert len(before) == 1 and len(after) == 1

    async def test_a_row_left_to_the_framework_delivers_after(self):
        before, after = await self._narrated_tool_call(self._assistant(False))
        assert len(before) == 0 and len(after) == 1

    def test_the_rows_that_only_forward_a_result_are_the_immediate_ones(self):
        assert {k for k, p in bot.PROVIDERS.items() if p.results == "immediate"} == {
            "gemini-live", "gemini-live-standard", "gemini-flash-live", "nova-sonic", "phonic", "deepslate",
            "fish-realtime", "polyai-dialog", "rime-prism", "deepgram-voice-agent", "qwen-live",
        }
        for key in ("openai-realtime", "openai-realtime-mini", "grok-realtime"):
            assert bot.PROVIDERS[key].results == "after_speech", key


class TestAWithdrawnGeminiToolCallIsClosedAndMarked:
    """The service withdraws a call it is no longer waiting for; the framework has no branch for it."""

    @staticmethod
    def _message(ids):
        return SimpleNamespace(
            server_content=None, tool_call=None, session_resumption_update=None,
            usage_metadata=None, setup_complete=None, go_away=None,
            tool_call_cancellation=SimpleNamespace(ids=ids),
        )

    @staticmethod
    def _service(service_class, still_running=()):
        from pipecat.processors.aggregators.llm_context import LLMContext

        service = gemini_service(service_class)
        service._context = LLMContext([])
        service._tool_call_id_to_name = {"fc-1": "lookup"}
        seen = {"frames": [], "events": []}

        async def broadcast(frame_cls, **kwargs):
            seen["frames"].append((frame_cls.__name__, kwargs))

        async def cancel_tasks(predicate, **_kwargs):
            running = [SimpleNamespace(tool_call_id=tid, function_name="lookup")
                       for tid in still_running]
            return [item for item in running if predicate(item)]

        async def event(name, *args):
            seen["events"].append((name, args))

        service.broadcast_frame = broadcast
        service._cancel_function_call_tasks = cancel_tasks
        service._call_event_handler = event
        return service, seen

    async def test_the_withdrawn_call_gets_no_result_and_the_pipeline_is_told(self):
        service, seen = self._service(bot.gemini_service_class())
        await service._handle_server_message(self._message(["fc-1"]))
        assert "fc-1" in service._completed_tool_calls
        assert seen["frames"] == [
            ("FunctionCallCancelFrame",
             {"function_name": "lookup", "tool_call_id": "fc-1", "run_llm": False}),
        ]
        assert [name for name, _ in seen["events"]] == ["on_function_calls_cancelled"]
        assert seen["events"][0][1][0][0].tool_call_id == "fc-1"

    async def test_a_call_withdrawn_while_it_was_still_running_is_left_to_the_framework(self):
        # The framework's own helper settles a running call. Broadcasting a
        # second cancellation for it would settle it twice.
        service, seen = self._service(bot.gemini_service_class(), still_running=["fc-1"])
        await service._handle_server_message(self._message(["fc-1"]))
        assert "fc-1" in service._completed_tool_calls
        assert seen["frames"] == [] and seen["events"] == []

    async def test_the_framework_still_ignores_the_message(self):
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
        service, seen = self._service(GeminiLiveLLMService)
        await service._handle_server_message(self._message(["fc-1"]))
        assert "fc-1" not in service._completed_tool_calls and seen["frames"] == []

    def test_the_trace_marks_a_withdrawn_call_and_keeps_it(self):
        trace = bot.ToolTrace()
        rewrites = []
        trace.record("lookup", {"id": 1}, True, {"found": True}, 0.0, "exact", tool_call_id="fc-1")
        trace.record("lookup", {"id": 1}, True, {"found": True}, 5.0, "exact", tool_call_id="fc-2")
        trace.on_change = lambda: rewrites.append(1)
        trace.cancel(["fc-1", "fc-2"])
        meta = trace.as_metadata()
        assert meta["tool_call_count"] == 2 and meta["tool_calls_cancelled"] == 2
        assert rewrites == [1], "a withdrawn batch rewrites the record once, not once per call"

    def test_a_call_withdrawn_before_it_returned_is_not_on_the_record(self):
        # Nothing to mark, and nothing to count: the handler was cancelled
        # mid-run, so the call never reached the trace.
        trace = bot.ToolTrace()
        rewrites = []
        trace.on_change = lambda: rewrites.append(1)
        trace.cancel(["fc-9"])
        assert trace.as_metadata()["tool_calls_cancelled"] == 0 and rewrites == []


class TestAGoodbyeLeftOpenIsClosedForTheAgent:
    """A model can say goodbye and never hang up. The backstop closes that call
    -- and only that call -- the same way on every row, and the record says who
    closed it."""

    @pytest.mark.parametrize("text", [
        "Great. Thanks for calling the clinic. Take care.",
        "You're all set. Have a great day!",
        "Goodbye.",
        "Alright, bye now.",
    ])
    def test_a_turn_ending_on_a_sign_off_is_a_goodbye(self, text):
        assert bot.is_farewell(text)

    @pytest.mark.parametrize("text", [
        # A greeting thanks the caller for calling and then asks what they need.
        "Thank you for calling the clinic, this is Ava. How can I help you today?",
        "You're welcome. Is there anything else I can help with?",
        "I'll take care of that booking now.",
        "Your appointment is booked for Tuesday at ten.",
    ])
    def test_a_question_a_task_or_a_result_is_not(self, text):
        assert not bot.is_farewell(text)

    @pytest.mark.parametrize("text, closes", [
        ("Bye", True), ("Okay, got it", True), ("Thanks, you too.", True), ("No, that's all. Thanks", True),
        ("Are you still there", False), ("Wait, can I also reschedule?", False),
        ("Actually I need to change the time", False), ("What was the confirmation number?", False),
        ("Okay but I also wanted to ask about my other appointment next week please", False),
        # Past an acknowledgement's length, only saying outright that they are done counts.
        ("Perfect, got it. Thank you, that’s all I needed", True),
        ("Okay great, I think my last appointment was with Doctor Lee sometime in May", False),
        # A caller saying their question or request has been answered is done, although
        # "question" on its own would start something new.
        ("That answers my question. Goodbye.", True),
        ("That answers my request, thank you. I have nothing further to add.", True),
        ("The outcome answers my request, and I have nothing further to add.", True),
        ("That answers my question, but I also need to book another visit", False),
        ("That answers my question. What time do you open tomorrow", False),
        ("I have one more question", False),
        # Each sentence on its own: a closing word in one does not cover a request in the next.
        ("Okay. I would like to discuss my options.", False),
        ("That answers my question. I need to reschedule my appointment.", False),
        # A reply that ends on a sign-off and asks for nothing is a goodbye, whatever it says first.
        ("Thanks. I understand. Goodbye.", True),
        ("That is the right next step. Goodbye.", True),
        ("That works. Goodbye.", True),
        ("Great, thank you. That's everything.", True),
    ])
    def test_only_a_goodbye_or_an_acknowledgement_answers_one(self, text, closes):
        assert bot.is_closing_reply(text) is closes

    @staticmethod
    def _after_goodbye():
        watch = bot.ClosesAfterAnUnfinishedGoodbye(lambda reason: None)
        watch.agent_said("Thanks for calling. Take care.", now=10.0)
        return watch

    def test_a_caller_goodbye_into_silence_closes_three_seconds_after_it(self):
        watch = self._after_goodbye()
        watch._caller_stopped = 14.0
        watch.caller_said("Bye")
        assert not watch.due(16.9)
        assert watch.due(17.0)

    def test_silence_on_both_sides_closes_after_five_seconds(self):
        watch = self._after_goodbye()
        assert not watch.due(14.9)
        assert watch.due(15.0)

    def test_a_caller_who_says_their_question_is_answered_is_hung_up_on_three_seconds_after_it(self):
        watch = self._after_goodbye()
        watch._caller_stopped = 14.0
        watch.caller_said("That answers my question. Goodbye.")
        assert not watch.due(16.9)
        assert watch.due(17.0)

    def test_a_caller_who_asks_something_is_answered_not_hung_up_on(self):
        watch = self._after_goodbye()
        watch._caller_stopped = 12.0
        watch.caller_said("Wait, what was the confirmation number?")
        assert not watch.due(60.0)

    def test_the_agent_speaking_again_stands_the_backstop_down(self):
        # A correction after a goodbye is the agent still working.
        watch = self._after_goodbye()
        watch._agent_speaking = True
        assert not watch.due(30.0)
        watch.agent_said("Sorry, the correct confirmation number is C W nine K two M.", now=31.0)
        watch._agent_speaking, watch._agent_stopped = False, 32.0
        assert not watch.due(60.0)

    def test_a_running_tool_or_a_fresh_delegation_holds_it_off(self):
        watch = self._after_goodbye()
        watch._tools.add("call_1")
        assert not watch.due(30.0)
        watch._tools.clear()
        watch.delegated(now=14.0)
        assert not watch.due(17.9), "a backend asked after the goodbye may be closing the call itself"
        assert watch.due(18.0)

    def test_a_caller_reply_not_yet_transcribed_waits_out_the_silence(self):
        watch = self._after_goodbye()
        watch._caller_stopped = 11.0
        assert not watch.due(14.5), "unknown words are not a goodbye"
        assert watch.due(15.0)

    def test_an_interrupted_goodbye_is_not_one(self):
        watch = bot.ClosesAfterAnUnfinishedGoodbye(lambda reason: None)
        watch.agent_said("Thanks for calling. Take care.", interrupted=True, now=10.0)
        assert not watch.due(60.0)

    async def test_the_frames_of_a_goodbye_left_open_end_the_call_and_name_the_closer(self):
        import asyncio

        from pipecat.frames.frames import (
            BotStartedSpeakingFrame, BotStoppedSpeakingFrame, CancelFrame, Frame, StartFrame,
            TranscriptionFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

        hangup = bot.HangsUpOnceHeard()
        hangup.QUIET_SECS = 0.05
        watch = bot.ClosesAfterAnUnfinishedGoodbye(hangup.hang_up)
        watch.REPLY_QUIET_SECS, watch.SILENCE_SECS, watch.POLL_SECS = 0.2, 5.0, 0.02
        ended: list[str] = []

        class Source(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    self.create_task(self._run())
                await self.push_frame(frame, direction)

            async def _run(self):
                watch.start()
                await self.push_frame(BotStartedSpeakingFrame())
                watch.agent_said("Great. Thanks for calling. Take care.")
                await self.push_frame(BotStoppedSpeakingFrame())
                await asyncio.sleep(0.05)
                await self.push_frame(VADUserStartedSpeakingFrame())
                await asyncio.sleep(0.05)
                await self.push_frame(VADUserStoppedSpeakingFrame())
                await self.push_frame(make_frame(TranscriptionFrame, text="Bye", user_id="caller", timestamp="0"))

        class Sink(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, CancelFrame):
                    ended.append("cancel")
                await self.push_frame(frame, direction)

        task = PipelineTask(Pipeline([Source(), hangup, Sink()]), params=PipelineParams(), observers=[watch])
        try:
            await asyncio.wait_for(PipelineRunner(handle_sigint=False).run(task), timeout=3)
        finally:
            await watch.stop()
        assert ended == ["cancel"], "the call left open must end"
        assert hangup.reason == "backstop" and hangup.closed_by == "harness"

    def test_who_closed_the_call_is_on_the_record_and_disclosed_on_every_row(self):
        import time

        closed = bot.CallNarrator(hangup=SimpleNamespace(
            hung_up_at=time.monotonic(), left_at=time.monotonic(), closed_by="harness"))
        closed.caller_turns, closed.audible_turns = 4, 4
        report = closed.integrity()
        assert report["checks"] == ["ok"], "a call the backstop closed was still delivered as a call"
        assert report["closed_by"] == "harness"
        assert record_for("grok-realtime")["hangup_backstop"] == bot.HANGUP_BACKSTOP
        tool_closed = bot.HangsUpOnceHeard()
        tool_closed.reason = "end_call"
        assert tool_closed.closed_by == "agent"


class TestTheImageCarriesEveryModule:
    """A row imports its service module only when a call builds it, so a module
    left out of the image fails every call of that row before the agent joins
    the room, and nothing local notices: local runs read the repository."""

    def test_every_sibling_module_bot_imports_is_copied_into_the_image(self):
        import re

        source = (AGENT_DIR / "bot.py").read_text()
        dockerfile = (AGENT_DIR / "Dockerfile").read_text()
        imported = {
            path.stem for path in AGENT_DIR.glob("*.py")
            if path.name != "bot.py" and re.search(rf"^\s*(from {path.stem} import|import {path.stem}\b)", source, re.M)
        }
        assert {"polyai_realtime", "rime_prism"} <= imported
        missing = sorted(m for m in imported if f"COPY reference-agents/pipecat-s2s/{m}.py ./{m}.py" not in dockerfile)
        assert not missing, f"imported by bot.py but not copied into the image: {missing}"


class TestEveryRowIsToldTheSameThing:
    """What the agent should do is said once, in the same words, to every row.
    The one row with a section of its own is told only how to reach its tools."""

    def test_the_shared_rules_follow_the_definition_prompt(self):
        told = bot.agent_instructions("AGENT PROMPT")
        assert told.startswith("AGENT PROMPT\n\n") and told.endswith(bot.SHARED_RULES)
        assert "confirmation number" in bot.SHARED_RULES and "end the call" in bot.SHARED_RULES

    def test_every_branch_sends_the_shared_rules_and_not_the_bare_definition(self):
        import re

        source = (AGENT_DIR / "bot.py").read_text()
        assert "instructions = agent_instructions(server.system_prompt)" in source
        assert "provider.build(credential, model, voice, instructions, settings)" in source
        assert "build_cascade(cascade, credential, model, instructions, settings)" in source
        assert not re.search(r"build(?:_cascade)?\([^)]*server\.system_prompt", source)

    def test_the_live_row_gets_mechanics_not_extra_coaching(self):
        # Result and goodbye behaviour belongs to the shared rules; repeating it
        # here would tell one row something the others are not told.
        section = bot.DELEGATION_PROMPT
        assert "confirmation number" not in section
        assert "Do not guess" not in section
        assert "same turn" not in section

    def test_both_kinds_of_row_carry_the_rules_digest(self):
        native = record_for("openai-realtime")
        assert native["shared_rules_sha256"] == bot._digest(bot.SHARED_RULES)
        assert record_for("gpt-live")["shared_rules_sha256"] == native["shared_rules_sha256"]


class TestAHangUpEndsTheCallOnceTheGoodbyeHasPlayed:
    """A hang-up has to reach the caller as a call that ended -- after the
    goodbye has been heard, and not long after.

    Each runs the processor in a real pipeline whose only way to end is the
    hang-up, so a cancel that is pushed and never acted on fails by not
    finishing. The waits are shortened on the instance, which is where the
    processor reads them.
    """

    QUIET = 0.05
    MOST = 0.6

    async def _call(self, script, leave=None, order=None):
        """Run the script against a live pipeline; return what the hang-up did and when."""
        import asyncio
        import time

        from pipecat.frames.frames import CancelFrame, EndFrame, Frame, StartFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

        hangup = bot.HangsUpOnceHeard(leave=leave)
        hangup.QUIET_SECS, hangup.MAX_WAIT_SECS = self.QUIET, self.MOST
        marks: dict[str, float] = {}
        ended: list[str] = []

        class Source(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    self.create_task(self._run())
                await self.push_frame(frame, direction)

            async def _run(self):
                await asyncio.sleep(0.02)
                await script(self, hangup, lambda name: marks.setdefault(name, time.monotonic()))

        class Sink(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, (CancelFrame, EndFrame)):
                    ended.append(type(frame).__name__)
                    if order is not None:
                        order.append(type(frame).__name__)
                await self.push_frame(frame, direction)

        task = PipelineTask(Pipeline([Source(), hangup, Sink()]), params=PipelineParams())
        # Timed rather than trusted: when the wait below runs out, the runner
        # swallows the cancellation and returns as if the call had ended.
        await asyncio.wait_for(PipelineRunner(handle_sigint=False).run(task), timeout=5)
        finished = time.monotonic()
        assert hangup.hung_up_at is not None, "the call ended without the agent hanging up"
        assert finished - hangup.hung_up_at < 0.5, "the hang-up was decided and the call stayed up"
        assert ended == ["CancelFrame"], "the call must end by cancelling, not by draining"
        marks["hung_up"] = hangup.hung_up_at
        marks["left"] = hangup.left_at
        return marks

    async def test_a_goodbye_still_playing_is_heard_out(self):
        import asyncio

        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame

        async def script(source, hangup, mark):
            await source.push_frame(BotStartedSpeakingFrame())
            hangup.hang_up("end_call")
            await asyncio.sleep(0.2)
            mark("stopped")
            await source.push_frame(BotStoppedSpeakingFrame())

        marks = await self._call(script)
        waited = marks["hung_up"] - marks["stopped"]
        assert self.QUIET <= waited < self.QUIET + 0.1, "hung up mid-goodbye, or sat on the line after it"

    async def test_a_hang_up_after_the_goodbye_ends_the_call_at_once(self):
        async def script(source, hangup, mark):
            mark("asked")
            hangup.hang_up("end_call")

        marks = await self._call(script)
        assert marks["hung_up"] - marks["asked"] < self.QUIET + 0.1

    async def test_a_reply_that_starts_after_the_hang_up_is_heard_out(self):
        # A model often answers its own tool's result: "done, goodbye".
        import asyncio

        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame

        async def script(source, hangup, mark):
            hangup.hang_up("end_call")
            await asyncio.sleep(self.QUIET / 3)
            await source.push_frame(BotStartedSpeakingFrame())
            await asyncio.sleep(0.2)
            mark("stopped")
            await source.push_frame(BotStoppedSpeakingFrame())

        marks = await self._call(script)
        assert marks["hung_up"] >= marks["stopped"] + self.QUIET

    async def test_a_goodbye_that_never_ends_does_not_hold_the_line(self):
        from pipecat.frames.frames import BotStartedSpeakingFrame

        async def script(source, hangup, mark):
            await source.push_frame(BotStartedSpeakingFrame())
            mark("asked")
            hangup.hang_up("end_call")

        marks = await self._call(script)
        assert self.MOST <= marks["hung_up"] - marks["asked"] < self.MOST + 0.1

    async def test_a_closing_reply_the_service_reports_is_followed_without_waiting_for_more(self):
        # PolyAI's goodbye is the closing tool's own line, and its response.done
        # is the cue: no allowance is left for a reply to the tool's result.
        import asyncio

        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame

        done = asyncio.Event()

        async def script(source, hangup, mark):
            hangup.closing_reply, hangup.QUIET_SECS = done, 0.4
            await source.push_frame(BotStartedSpeakingFrame())
            hangup.hang_up("end_call")
            await asyncio.sleep(0.1)
            done.set()
            await asyncio.sleep(0.05)
            mark("stopped")
            await source.push_frame(BotStoppedSpeakingFrame())

        marks = await self._call(script)
        assert 0 <= marks["hung_up"] - marks["stopped"] < 0.2, "hung up mid-goodbye, or waited for another reply"

    async def test_a_hang_up_by_the_backstop_does_not_wait_for_a_closing_reply(self):
        import asyncio

        async def script(source, hangup, mark):
            hangup.closing_reply = asyncio.Event()
            mark("asked")
            hangup.hang_up("backstop")

        marks = await self._call(script)
        assert marks["hung_up"] - marks["asked"] < self.QUIET + 0.1

    async def test_the_room_is_left_before_the_teardown_starts(self):
        # The cancel reaches the transport only after the realtime service has
        # closed its own connection, seconds on some rows; the caller should not
        # wait for that.
        order: list[str] = []

        async def leave():
            order.append("left")

        async def script(source, hangup, mark):
            hangup.hang_up("end_call")

        marks = await self._call(script, leave=leave, order=order)
        assert order == ["left", "CancelFrame"]
        assert marks["left"] is not None and marks["left"] - marks["hung_up"] < 0.1

    async def test_a_room_that_cannot_be_left_early_still_ends_the_call(self):
        async def leave():
            raise RuntimeError("the transport refused")

        async def script(source, hangup, mark):
            hangup.hang_up("end_call")

        marks = await self._call(script, leave=leave)
        assert marks["left"] is None, "a failed leave must not be reported as the caller let go"

    def test_only_a_transport_whose_room_is_shared_is_left_early(self):
        assert bot.leaves_the_room(SimpleNamespace(_client=SimpleNamespace(leave=None))) is None

    def test_the_framework_leaves_a_shared_room_once_and_ignores_a_surplus_release(self):
        """What leaving early depends on, asserted against the framework itself.

        Both transport halves hold the room through one shared client, the room
        is left when the second hold is released, and a release with nothing
        held does nothing -- so the halves' own releases after an early leave
        are harmless. If either stops being true, leaving early either leaves
        nothing or leaves twice, and this should fail before a call does."""
        import asyncio

        from pipecat.transports.daily import transport as daily
        from pipecat.utils.shared import acquires, releases

        source = inspect.getsource(daily.DailyTransportClient)
        assert '@acquires("room")\n    async def join' in source
        assert '@releases("room")\n    async def leave' in source

        class Room:
            def __init__(self):
                self.left = 0

            @acquires("room")
            async def join(self):
                pass

            @releases("room")
            async def leave(self):
                self.left += 1

        async def early_leave_then_both_halves():
            room = Room()
            await room.join()
            await room.join()
            await room.leave()
            await room.leave()  # left here
            await room.leave()  # the input half's own release
            await room.leave()  # the output half's
            return room.left

        assert asyncio.run(early_leave_then_both_halves()) == 1

    def test_the_waits_are_the_ones_a_caller_can_live_with(self):
        # Long enough to ride out a pause inside a sentence; short enough that a
        # caller does not hear a line that has gone quiet but not closed.
        assert 0.5 <= bot.HangsUpOnceHeard.QUIET_SECS <= 1.5
        assert bot.HangsUpOnceHeard.MAX_WAIT_SECS <= 10

    async def test_both_closing_tools_hang_up_and_are_still_on_the_record(self):
        server = bot.load_agent(asked())
        llm = StubLLM()
        trace = bot.ToolTrace()
        closed: list[str] = []
        bot.register_tools(llm, server, trace, closed.append)
        await llm.registered["end_call"](a_call(function_name="end_call"))
        await llm.registered["transfer_call"](a_call(function_name="transfer_call"))
        assert closed == ["end_call", "transfer_call"]
        assert [c["name"] for c in trace.as_metadata()["tool_calls"]] == ["end_call", "transfer_call"]

    def test_it_sits_where_the_goodbye_is_played(self):
        # Upstream of the output transport the processor would see the agent's
        # audio before the caller does, and hang up on a goodbye still queued.
        import re

        source = (AGENT_DIR / "bot.py").read_text()
        assert len(re.findall(r"transport\.output\(\),\s*hangup,", source)) == 2, "both rows' pipelines"

    def test_a_hang_up_that_did_not_end_the_call_is_named(self):
        import time

        held = bot.CallNarrator(
            hangup=SimpleNamespace(hung_up_at=time.monotonic() - 5.0, left_at=None, closed_by="agent")
        )
        held.caller_turns, held.audible_turns = 4, 4
        report = held.integrity()
        assert "hangup_held" in report["checks"] and report["hangup_tail_ms"] >= 5000

        prompt = bot.CallNarrator(hangup=SimpleNamespace(hung_up_at=time.monotonic(), left_at=None, closed_by="agent"))
        prompt.caller_turns, prompt.audible_turns = 4, 4
        assert prompt.integrity()["checks"] == ["ok"]

        # The caller is let go when the room is left, whatever the teardown does after.
        left_early = bot.CallNarrator(
            hangup=SimpleNamespace(
                hung_up_at=time.monotonic() - 5.0, left_at=time.monotonic() - 4.98, closed_by="agent"
            )
        )
        left_early.caller_turns, left_early.audible_turns = 4, 4
        report = left_early.integrity()
        assert report["checks"] == ["ok"] and report["hangup_tail_ms"] < 100

        no_hang_up = bot.CallNarrator(hangup=SimpleNamespace(hung_up_at=None, left_at=None))
        no_hang_up.caller_turns, no_hang_up.audible_turns = 4, 4
        assert "hangup_tail_ms" not in no_hang_up.integrity()


class TestEachDefinitionReportsToItsOwnAgent:
    """A run finds its transcript only under its own platform agent, so the
    record goes to the agent for the definition that was loaded."""

    @pytest.fixture(autouse=True)
    def _agents(self, monkeypatch):
        monkeypatch.setenv("CEKURA_AGENT_ID", "10")
        monkeypatch.setenv("CEKURA_AGENT_ID_APPOINTMENTS", "11")
        monkeypatch.setenv("CEKURA_AGENT_ID_MEDICARE", "22")

    def test_the_id_follows_the_definition(self):
        assert bot.cekura_agent_id("appointments") == "11"
        assert bot.cekura_agent_id("medicare") == "22"

    def test_the_plain_id_answers_only_for_a_definition_without_its_own(self, monkeypatch):
        monkeypatch.delenv("CEKURA_AGENT_ID_MEDICARE")
        assert bot.cekura_agent_id("medicare") == "10"

    def test_the_tracer_and_the_record_name_that_agent(self, monkeypatch):
        import cekura.pipecat

        built = {}

        class Tracer:
            def __init__(self, **kwargs):
                built.update(kwargs)

            def track_and_create_task(self, pipeline, context, **kwargs):
                built["custom_metadata"] = kwargs["custom_metadata"]
                return "task"

        monkeypatch.setenv("CEKURA_API_KEY", "key")
        monkeypatch.setattr(cekura.pipecat, "PipecatTracer", Tracer)
        record = {"agent_definition": "medicare"}
        task, _ = bot.create_task("pipeline", "context", None, None, None, record, [])
        assert task == "task"
        assert built["agent_id"] == 22 and built["custom_metadata"]["cekura_agent_id"] == 22
        # The record is sent again whole when the call ends, so the id has to be on it.
        assert record["cekura_agent_id"] == 22


class TestToolAnswersStayTheAgentsOwn:
    """The tool answers are part of what is measured. The tracing SDK swaps in the
    platform agent's mock tools on a simulation run unless told not to."""

    def test_the_tracer_is_built_with_platform_mock_tools_off(self, monkeypatch):
        import cekura.pipecat

        seen = {}

        class Tracer:
            def __init__(self, **kwargs):
                seen["mock_tools"] = os.environ.get("CEKURA_MOCK_TOOLS_ENABLED")

            def track_and_create_task(self, pipeline, context, **kwargs):
                return "task"

        monkeypatch.setenv("CEKURA_API_KEY", "key")
        monkeypatch.setenv("CEKURA_AGENT_ID", "10")
        monkeypatch.setenv("CEKURA_MOCK_TOOLS_ENABLED", "true")
        monkeypatch.setattr(cekura.pipecat, "PipecatTracer", Tracer)
        bot.create_task("pipeline", "context", None, None, None, {"agent_definition": "medicare"}, [])
        assert seen["mock_tools"] == "false"


class TestTheTaskSendsNoRTVI:
    """No caller of the agent is an RTVI client. Pipecat's default RTVI only broadcasts the
    agent's telemetry: a whole reply's words at once for a row that generates faster than
    real time, landing on the caller as the reply's audio starts."""

    @pytest.mark.parametrize("mode", ["track", "observe"])
    def test_a_traced_task_is_built_without_rtvi(self, monkeypatch, mode):
        import cekura.pipecat

        built = {}

        class Tracer:
            def __init__(self, **kwargs):
                pass

            def track_and_create_task(self, pipeline, context, **kwargs):
                built.update(kwargs)
                return "task"

            observe_and_create_task = track_and_create_task

        monkeypatch.setenv("CEKURA_API_KEY", "key")
        monkeypatch.setenv("CEKURA_AGENT_ID", "10")
        monkeypatch.setattr(cekura.pipecat, "PipecatTracer", Tracer)
        bot.create_task("pipeline", "context", None, None, None, {"agent_definition": "appointments", "cekura_mode": mode}, [])
        assert built["enable_rtvi"] is False

    def test_an_untraced_task_has_no_rtvi_processor(self, monkeypatch):
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.task import PipelineParams

        monkeypatch.delenv("CEKURA_API_KEY", raising=False)
        task, tracer = bot.create_task(Pipeline([]), None, PipelineParams(), None, None, {"agent_definition": "appointments"}, [])
        assert tracer is None
        with pytest.raises(Exception, match="RTVI is not enabled"):
            task.rtvi  # Pipecat raises when the task has no RTVI processor


def test_qwen_live_serves_audio_4_from_its_own_endpoint():
    from qwen_live import FOREGROUND_MODEL, service_model

    assert service_model("qwen-audio-4-live") == "qwen-audio-4-live"
    assert service_model(FOREGROUND_MODEL) == "qwen-audio-3.1-live"
