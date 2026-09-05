"""The prompt-first API: routing, learning, persistence, service, adapters."""

from __future__ import annotations

import json
import random
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from graphagents.adapters import (
    CallableAdapter,
    FileAdapter,
    HTTPAdapter,
    StudioSync,
    prompt_set_from_records,
)
from graphagents.prompts import (
    DISPATCHER,
    MissingVariables,
    PromptRouter,
    PromptSet,
    PromptVariant,
)
from graphagents.service import PromptService, ServiceError, dashboard_html, serve
from graphagents.testing import FakeClient, text_response


def summarize_set(bullets: str = "Summarize as bullets: {text}") -> PromptSet:
    return PromptSet("summarize", [
        PromptVariant("terse", "Summarize in one sentence: {text}"),
        PromptVariant("bullets", bullets),
    ])


def train(router: PromptRouter, best: str, n: int = 200, seed: int = 0,
          spread: float = 0.05) -> None:
    rng = random.Random(seed)
    for i in range(n):
        result = router.route({"text": f"document number {i}"})
        mean = 0.85 if result.variant_id == best else 0.3
        router.feedback(result.run_id, rng.gauss(mean, spread))


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


class PromptVariantTests(unittest.TestCase):
    def test_variables_are_read_off_the_template(self):
        variant = PromptVariant("v", "Hello {name}, about {topic}: {name}?")
        self.assertEqual(variant.variables, {"name", "topic"})

    def test_render_reports_what_is_missing(self):
        variant = PromptVariant("v", "Hello {name} about {topic}")
        with self.assertRaises(MissingVariables) as caught:
            variant.render({"name": "x"})
        self.assertIn("topic", str(caught.exception))

    def test_missing_variables_message_is_a_sentence_not_a_repr(self):
        # It ends up verbatim in an HTTP error body.
        variant = PromptVariant("v", "{a}")
        with self.assertRaises(MissingVariables) as caught:
            variant.render({})
        self.assertFalse(str(caught.exception).startswith('"'))

    def test_fingerprint_tracks_what_gets_sent_to_the_model(self):
        base = PromptVariant("v", "Do {x}", system="Be brief.")
        self.assertEqual(base.fingerprint, PromptVariant("v", "Do {x}", system="Be brief.").fingerprint)
        # The id and display name are labels; the text and the model are not.
        self.assertEqual(base.fingerprint, PromptVariant("other", "Do {x}", system="Be brief.").fingerprint)
        self.assertNotEqual(base.fingerprint, PromptVariant("v", "Do {x} now", system="Be brief.").fingerprint)
        self.assertNotEqual(base.fingerprint, PromptVariant("v", "Do {x}", system="Be verbose.").fingerprint)
        self.assertNotEqual(
            base.fingerprint,
            PromptVariant("v", "Do {x}", system="Be brief.", model="claude-haiku-4-5").fingerprint,
        )


class PromptSetTests(unittest.TestCase):
    def test_variants_must_be_interchangeable(self):
        with self.assertRaises(ValueError) as caught:
            PromptSet("s", [
                PromptVariant("a", "Do {x}"),
                PromptVariant("b", "Do {y}"),
            ])
        self.assertIn("same variables", str(caught.exception))

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            PromptSet("s", [PromptVariant("a", "{x}"), PromptVariant("a", "{x}")])

    def test_empty_set_rejected(self):
        with self.assertRaises(ValueError):
            PromptSet("s", [])

    def test_reserved_id_rejected(self):
        with self.assertRaises(ValueError):
            PromptSet("s", [PromptVariant(DISPATCHER, "{x}")])

    def test_json_round_trip(self):
        original = summarize_set()
        restored = PromptSet.from_json(original.to_json())
        self.assertEqual(restored.to_dict(), original.to_dict())

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            summarize_set().save(path)
            self.assertEqual(PromptSet.load(path).ids, ["terse", "bullets"])


# ---------------------------------------------------------------------------
# Routing and learning
# ---------------------------------------------------------------------------


class RoutingTests(unittest.TestCase):
    def test_traffic_shifts_to_the_better_prompt(self):
        router = PromptRouter(summarize_set(), execute=False, strategy="ucb")
        train(router, best="bullets")
        by_id = {s.variant_id: s for s in router.stats()}
        self.assertGreater(by_id["bullets"].uses, by_id["terse"].uses * 5)
        self.assertEqual(router.best_for({"text": "anything"}), "bullets")

    def test_leader_stays_none_until_the_intervals_separate(self):
        router = PromptRouter(summarize_set(), execute=False, strategy="ucb")
        rng = random.Random(0)
        for _ in range(30):
            result = router.route({"text": "a document"})
            router.feedback(result.run_id, rng.gauss(0.5, 0.3))
        # Both variants are genuinely equal; naming a winner would be noise.
        self.assertIsNone(router.leader())
        train(router, best="bullets", n=200, seed=1)
        self.assertIsNotNone(router.leader())
        self.assertEqual(router.leader().variant_id, "bullets")

    def test_no_leader_while_a_variant_is_untried(self):
        prompts = PromptSet("summarize", [
            PromptVariant("terse", "Summarize in one sentence: {text}"),
            PromptVariant("bullets", "Summarize as bullets: {text}"),
            PromptVariant("headline", "Headline for: {text}"),
        ])
        router = PromptRouter(prompts, execute=False, strategy="ucb")
        for _ in range(60):
            result = router.route({"text": "x"})
            router.feedback(result.run_id, 1.0 if result.variant_id == "terse" else 0.1)
        # Zero out one variant's history, as editing its prompt would.
        router._reset("headline")
        self.assertIsNone(router.leader())
        # An untried prompt could be the best one; a front-runner is not a winner.
        self.assertGreater(router.stats()[0].uses, 0)

    def test_route_returns_the_chosen_variant_rendered(self):
        router = PromptRouter(summarize_set(), execute=False)
        result = router.route({"text": "an article"})
        expected = router.prompt_set.get(result.variant_id).render({"text": "an article"})
        self.assertEqual(result.prompt, expected)
        self.assertFalse(result.executed)
        self.assertEqual(result.output, "")

    def test_route_rejects_missing_variables(self):
        router = PromptRouter(summarize_set(), execute=False)
        with self.assertRaises(MissingVariables):
            router.route({"wrong": "key"})

    def test_reward_is_clamped(self):
        router = PromptRouter(summarize_set(), execute=False)
        result = router.route({"text": "x"})
        router.feedback(result.run_id, 47.0)
        self.assertEqual(max(s.mean_reward for s in router.stats()), 1.0)

    def test_feedback_is_single_use(self):
        router = PromptRouter(summarize_set(), execute=False)
        result = router.route({"text": "x"})
        router.feedback(result.run_id, 1.0)
        with self.assertRaises(KeyError):
            router.feedback(result.run_id, 1.0)

    def test_unscored_decisions_do_not_grow_without_bound(self):
        router = PromptRouter(summarize_set(), execute=False, max_pending=10)
        for i in range(50):
            router.route({"text": f"doc {i}"})
        self.assertEqual(router.pending, 10)
        self.assertEqual(router.dropped_pending, 40)

    def test_contextual_routing_splits_traffic_by_input(self):
        prompts = PromptSet("answer", [
            PromptVariant("code", "You are a coder. {q}"),
            PromptVariant("prose", "You are a writer. {q}"),
        ])
        router = PromptRouter(prompts, execute=False, strategy="contextual",
                              context_alpha=0.5, seed=0)
        code = ["fix the python bug", "write a sql query",
                "refactor this function", "debug the stack trace"]
        prose = ["write a poem about rain", "draft an email to the team",
                 "summarize this essay", "write a short story"]
        rng = random.Random(0)
        for _ in range(400):
            kind = rng.choice(["code", "prose"])
            question = rng.choice(code if kind == "code" else prose)
            result = router.route({"q": question})
            good = result.variant_id == kind
            router.feedback(result.run_id, rng.gauss(0.9 if good else 0.2, 0.08))

        # Held-out phrasings: neither string was ever routed during training.
        self.assertEqual(router.best_for({"q": "optimize the sql query"}), "code")
        self.assertEqual(router.best_for({"q": "refactor the parser"}), "code")
        self.assertEqual(router.best_for({"q": "write an essay about rain"}), "prose")
        self.assertEqual(router.best_for({"q": "draft a short email"}), "prose")
        # And because each is used where it wins, neither is a global winner.
        self.assertIsNone(router.leader())


class ExecutionTests(unittest.TestCase):
    def test_the_rendered_prompt_is_sent_verbatim(self):
        prompts = PromptSet("summarize", [
            PromptVariant("terse", "Summarize in one sentence: {text}", system="Be brief."),
        ])
        client = FakeClient([text_response("a summary", input_tokens=500, output_tokens=50)])
        router = PromptRouter(prompts, client=client)
        result = router.run({"text": "a long article"})

        request = client.requests[-1]
        # No role framing, no "prior agent contributions" — the prompt the
        # caller wrote is the prompt the model sees.
        self.assertEqual(request["messages"][0]["content"],
                         "Summarize in one sentence: a long article")
        self.assertEqual(request["system"], "Be brief.")
        self.assertEqual(result.output, "a summary")
        self.assertTrue(result.executed)
        self.assertGreater(result.cost, 0.0)
        self.assertEqual(result.tokens, 550)

    def test_a_broken_variant_is_contained_and_learned_around(self):
        prompts = PromptSet("summarize", [
            PromptVariant("good", "Good: {text}"),
            PromptVariant("broken", "Broken: {text}"),
        ])
        router = PromptRouter(prompts, execute=True, strategy="ucb", seed=0)
        # Only the broken variant's transport raises.
        router.graph.agents["broken"].backend._client = FakeClient(
            raises=ConnectionError("upstream down")
        )
        router.graph.agents["good"].backend._client = FakeClient(
            lambda kwargs, i: text_response("fine")
        )
        for _ in range(40):
            result = router.run({"text": "x"})
            router.feedback(result.run_id, 0.0 if result.failed else 1.0)

        by_id = {s.variant_id: s for s in router.stats()}
        self.assertGreater(by_id["good"].uses, by_id["broken"].uses * 5)
        self.assertEqual(by_id["broken"].failures, by_id["broken"].uses)
        self.assertEqual(router.best_for({"text": "x"}), "good")

    def test_each_variant_can_pin_its_own_model(self):
        prompts = PromptSet("s", [PromptVariant("cheap", "{x}", model="claude-haiku-4-5")])
        client = FakeClient([text_response("ok")])
        router = PromptRouter(prompts, client=client)
        result = router.run({"x": "hi"})
        self.assertEqual(client.requests[-1]["model"], "claude-haiku-4-5")
        self.assertEqual(result.model, "claude-haiku-4-5")


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class PersistenceTests(unittest.TestCase):
    def test_unchanged_prompts_keep_their_learning(self):
        router = PromptRouter(summarize_set(), execute=False, strategy="ucb")
        train(router, best="bullets")
        before = {s.variant_id: s.uses for s in router.stats()}

        restored = PromptRouter(summarize_set(), execute=False, strategy="ucb")
        self.assertEqual(sorted(restored.load(router.state())), ["bullets", "terse"])
        self.assertEqual({s.variant_id: s.uses for s in restored.stats()}, before)
        self.assertEqual(restored.best_for({"text": "x"}), "bullets")

    def test_an_edited_prompt_does_not_inherit_the_old_ones_results(self):
        router = PromptRouter(summarize_set(), execute=False, strategy="ucb")
        train(router, best="bullets")
        state = router.state()

        edited = PromptRouter(
            summarize_set("Summarize as a bulleted list, at most five items: {text}"),
            execute=False, strategy="ucb",
        )
        self.assertEqual(edited.load(state), ["terse"])
        by_id = {s.variant_id: s for s in edited.stats()}
        self.assertEqual(by_id["bullets"].uses, 0)
        self.assertEqual(by_id["bullets"].mean_reward, 0.0)
        # And its edge weight is back to the neutral prior, not the learned one.
        weight = edited.graph.edges[(DISPATCHER, "bullets")].weight_for("summarize")
        self.assertAlmostEqual(weight, 0.5)
        # The untouched variant keeps everything it learned.
        self.assertEqual(by_id["terse"].uses, {s.variant_id: s.uses for s in router.stats()}["terse"])

    def test_strict_load_raises_on_an_edited_prompt(self):
        router = PromptRouter(summarize_set(), execute=False)
        train(router, best="bullets", n=20)
        edited = PromptRouter(summarize_set("Different: {text}"), execute=False)
        with self.assertRaises(ValueError):
            edited.load(router.state(), strict=True)

    def test_save_and_restore_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            router = PromptRouter(summarize_set(), execute=False, strategy="ucb")
            train(router, best="bullets")
            router.save(path)

            restored = PromptRouter(summarize_set(), execute=False, strategy="ucb")
            self.assertEqual(sorted(restored.restore(path)), ["bullets", "terse"])
            self.assertEqual(restored.best_for({"text": "x"}), "bullets")

    def test_restore_from_a_missing_file_is_a_no_op(self):
        router = PromptRouter(summarize_set(), execute=False)
        self.assertEqual(router.restore("/nonexistent/state.json"), [])

    def test_pending_decisions_are_not_persisted(self):
        router = PromptRouter(summarize_set(), execute=False)
        result = router.route({"text": "x"})
        restored = PromptRouter(summarize_set(), execute=False)
        restored.load(router.state())
        # A reward still in flight belongs to the process that issued it.
        with self.assertRaises(KeyError):
            restored.feedback(result.run_id, 1.0)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class PromptServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = PromptService(default_strategy="ucb")
        self.service.register(summarize_set())

    def test_route_then_feedback(self):
        result = self.service.route("summarize", {"text": "an article"})
        self.assertIn(result["variant_id"], ("terse", "bullets"))
        response = self.service.feedback(result["run_id"], 0.9)
        self.assertTrue(response["ok"])
        self.assertEqual(self.service.stats("summarize")["pending_feedback"], 0)

    def test_unknown_prompt_set_is_404(self):
        with self.assertRaises(ServiceError) as caught:
            self.service.route("nope", {"text": "x"})
        self.assertEqual(caught.exception.status, 404)

    def test_missing_variables_is_400(self):
        with self.assertRaises(ServiceError) as caught:
            self.service.route("summarize", {"wrong": "x"})
        self.assertEqual(caught.exception.status, 400)

    def test_run_on_a_decision_only_set_is_400(self):
        with self.assertRaises(ServiceError) as caught:
            self.service.run("summarize", {"text": "x"})
        self.assertEqual(caught.exception.status, 400)

    def test_unknown_run_id_is_404(self):
        with self.assertRaises(ServiceError) as caught:
            self.service.feedback("nope", 1.0)
        self.assertEqual(caught.exception.status, 404)

    def test_re_registering_keeps_learning_for_unchanged_prompts(self):
        rng = random.Random(0)
        for i in range(200):
            result = self.service.route("summarize", {"text": f"doc {i}"})
            mean = 0.85 if result["variant_id"] == "bullets" else 0.3
            self.service.feedback(result["run_id"], rng.gauss(mean, 0.05))

        self.service.register(summarize_set())          # same text
        self.assertEqual(self.service.best_for("summarize", {"text": "x"})["variant_id"],
                         "bullets")
        self.service.register(summarize_set("Rewritten: {text}"))   # edited
        stats = {s["variant_id"]: s for s in self.service.stats("summarize")["stats"]}
        self.assertEqual(stats["bullets"]["uses"], 0)
        self.assertGreater(stats["terse"]["uses"], 0)

    def test_unregister_drops_the_set_and_its_runs(self):
        result = self.service.route("summarize", {"text": "x"})
        self.service.unregister("summarize")
        with self.assertRaises(ServiceError):
            self.service.feedback(result["run_id"], 1.0)
        self.assertEqual(self.service.list_sets()["prompt_sets"], [])

    def test_state_dir_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = PromptService(state_dir=tmp, default_strategy="ucb")
            service.register(summarize_set())
            rng = random.Random(0)
            for i in range(200):
                result = service.route("summarize", {"text": f"doc {i}"})
                mean = 0.85 if result["variant_id"] == "bullets" else 0.3
                service.feedback(result["run_id"], rng.gauss(mean, 0.05))
            service.save()

            reborn = PromptService(state_dir=tmp, default_strategy="ucb")
            reborn.register(summarize_set())
            self.assertEqual(reborn.best_for("summarize", {"text": "x"})["variant_id"],
                             "bullets")

    def test_execute_service_runs_the_prompt(self):
        client = FakeClient(lambda kwargs, i: text_response("done"))
        service = PromptService(client=client, execute=True)
        service.register(summarize_set())
        result = service.run("summarize", {"text": "x"})
        self.assertEqual(result["output"], "done")


class HTTPTests(unittest.TestCase):
    """One end-to-end pass over a real socket."""

    @classmethod
    def setUpClass(cls):
        cls.service = PromptService(default_strategy="ucb")
        cls.service.register(summarize_set())
        cls.server = serve(cls.service, port=0, api_key="secret")
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, method: str, path: str, body: dict | None = None,
             key: str | None = "secret") -> tuple[int, dict]:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data,
            headers=headers, method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health(self):
        self.assertEqual(self.call("GET", "/healthz"), (200, {"ok": True}))

    def test_api_key_is_enforced(self):
        status, body = self.call("GET", "/healthz", key=None)
        self.assertEqual(status, 401)
        self.assertEqual(body["error"], "unauthorized")

    def test_route_feedback_stats_over_http(self):
        rng = random.Random(0)
        for i in range(120):
            status, result = self.call(
                "POST", "/v1/prompt_sets/summarize/route",
                {"variables": {"text": f"doc {i}"}},
            )
            self.assertEqual(status, 200)
            mean = 0.85 if result["variant_id"] == "bullets" else 0.3
            status, _ = self.call("POST", "/v1/feedback",
                                  {"run_id": result["run_id"], "reward": rng.gauss(mean, 0.05)})
            self.assertEqual(status, 200)

        status, stats = self.call("GET", "/v1/prompt_sets/summarize/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["leader"], "bullets")

        status, best = self.call("POST", "/v1/prompt_sets/summarize/best",
                                 {"variables": {"text": "x"}})
        self.assertEqual(best["variant_id"], "bullets")

        status, export = self.call("GET", "/v1/prompt_sets/summarize/export")
        self.assertEqual(status, 200)
        self.assertEqual(export["prompt_set"]["name"], "summarize")
        self.assertIn("weights", export)

    def test_register_over_http(self):
        prompts = PromptSet("classify", [
            PromptVariant("a", "Classify: {text}"),
            PromptVariant("b", "What category is this? {text}"),
        ])
        status, body = self.call("POST", "/v1/prompt_sets",
                                 {"prompt_set": prompts.to_dict(),
                                  "config": {"strategy": "thompson"}})
        self.assertEqual(status, 200)
        self.assertEqual(body["strategy"], "thompson")
        status, _ = self.call("DELETE", "/v1/prompt_sets/classify")
        self.assertEqual(status, 200)

    def test_bad_json_is_400_not_500(self):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/prompt_sets/summarize/route",
            data=b"{not json",
            headers={"content-type": "application/json", "authorization": "Bearer secret"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(caught.exception.code, 400)

    def test_unknown_route_is_404(self):
        status, _ = self.call("GET", "/v1/nope")
        self.assertEqual(status, 404)

    def test_root_serves_the_console(self):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/",
            headers={"authorization": "Bearer secret"}, method="GET",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.status, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/html"))
            page = response.read().decode()
        self.assertIn("Prompt Router Console", page)
        self.assertIn("/v1/feedback", page)


class DashboardTests(unittest.TestCase):
    def test_the_shell_wraps_the_artifact_body_exactly_once(self):
        page = dashboard_html()
        for tag in ("<!doctype html>", "<head>", "</head>", "<body>", "</body>"):
            self.assertEqual(page.lower().count(tag), 1, tag)

    def test_styles_land_in_the_head_and_markup_in_the_body(self):
        head, _, body = dashboard_html().partition("<body>")
        # The token block must be in the head, or the page renders unstyled.
        self.assertIn("--s1:", head)
        self.assertIn("<title>", head)
        self.assertIn('class="wrap"', body)
        self.assertNotIn('class="wrap"', head)

    def test_both_themes_are_defined(self):
        page = dashboard_html()
        # Every token needs a bare :root definition plus both dark scopes,
        # or the un-stamped "system" viewer gets one theme's text on the
        # other theme's ground.
        self.assertIn("@media (prefers-color-scheme: dark)", page)
        self.assertIn(':root:not([data-theme="light"])', page)
        self.assertIn(':root[data-theme="dark"]', page)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


class AdapterTests(unittest.TestCase):
    def test_records_are_mapped_by_naming_their_keys(self):
        records = [
            {"slug": "a", "body": "Do {x}", "instructions": "Be brief.",
             "id": 1234, "updated_at": "yesterday"},
            {"slug": "b", "body": "Please do {x}", "instructions": None},
        ]
        prompts = prompt_set_from_records(
            "task", records, id_key="slug", template_key="body", system_key="instructions",
        )
        self.assertEqual(prompts.ids, ["a", "b"])
        self.assertEqual(prompts.get("a").system, "Be brief.")
        # Vendor fields survive so they can go back out through publish.
        self.assertEqual(prompts.get("a").metadata["updated_at"], "yesterday")

    def test_a_record_without_a_template_says_which_keys_it_had(self):
        with self.assertRaises(KeyError) as caught:
            prompt_set_from_records("task", [{"slug": "a"}], id_key="slug")
        self.assertIn("slug", str(caught.exception))

    def test_file_adapter_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = FileAdapter(tmp)
            summarize_set().save(adapter.path_for("summarize"))
            self.assertEqual(adapter.fetch("summarize").ids, ["terse", "bullets"])
            adapter.publish("summarize", {"leader": "bullets"})
            published = json.loads((Path(tmp) / "summarize.results.json").read_text())
            self.assertEqual(published["leader"], "bullets")

    def test_file_adapter_reads_a_bare_list_of_vendor_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "task.json").write_text(json.dumps([
                {"slug": "a", "body": "Do {x}"},
                {"slug": "b", "body": "Please do {x}"},
            ]))
            adapter = FileAdapter(tmp, record_keys={"id_key": "slug", "template_key": "body"})
            self.assertEqual(adapter.fetch("task").ids, ["a", "b"])

    def test_http_adapter_talks_json(self):
        seen: list[tuple[str, bytes | None]] = []

        class Response:
            def __init__(self, payload):
                self.payload = payload

            def read(self):
                return json.dumps(self.payload).encode()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def opener(request, timeout):
            seen.append((request.full_url, request.data))
            if request.get_method() == "GET":
                return Response({"prompts": [{"id": "a", "template": "Do {x}"}]})
            return Response({})

        adapter = HTTPAdapter(
            fetch_url="https://studio.example/api/prompts/{name}",
            publish_url="https://studio.example/api/prompts/{name}/results",
            records_key="prompts",
            opener=opener,
        )
        self.assertEqual(adapter.fetch("task").ids, ["a"])
        adapter.publish("task", {"leader": "a"})
        self.assertEqual(seen[0][0], "https://studio.example/api/prompts/task")
        self.assertEqual(json.loads(seen[1][1])["leader"], "a")

    def test_read_only_adapters_say_so(self):
        adapter = HTTPAdapter(fetch_url="https://x/{name}")
        with self.assertRaises(RuntimeError):
            adapter.publish("task", {})
        with self.assertRaises(RuntimeError):
            CallableAdapter(fetch=lambda name: summarize_set()).publish("task", {})


class StudioSyncTests(unittest.TestCase):
    def test_editing_one_prompt_resets_only_that_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = FileAdapter(tmp)
            summarize_set().save(adapter.path_for("summarize"))
            sync = StudioSync(adapter, "summarize", execute=False, strategy="ucb")

            self.assertEqual(sync.refresh(),
                             {"added": ["bullets", "terse"], "removed": [],
                              "edited": [], "kept": []})
            train(sync.ensure(), best="bullets")
            self.assertEqual(sync.ensure().best_for({"text": "x"}), "bullets")

            # Someone edits one prompt in the studio and we re-pull.
            summarize_set("A tighter bulleted summary: {text}").save(
                adapter.path_for("summarize"))
            change = sync.refresh()
            self.assertEqual(change["edited"], ["bullets"])
            self.assertEqual(change["kept"], ["terse"])
            stats = {s.variant_id: s for s in sync.ensure().stats()}
            self.assertEqual(stats["bullets"].uses, 0)
            self.assertGreater(stats["terse"].uses, 0)

    def test_adding_and_removing_variants_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = FileAdapter(tmp)
            summarize_set().save(adapter.path_for("summarize"))
            sync = StudioSync(adapter, "summarize", execute=False)
            sync.refresh()

            PromptSet("summarize", [
                PromptVariant("terse", "Summarize in one sentence: {text}"),
                PromptVariant("headline", "Give a headline for: {text}"),
            ]).save(adapter.path_for("summarize"))
            change = sync.refresh()
            self.assertEqual(change["added"], ["headline"])
            self.assertEqual(change["removed"], ["bullets"])
            self.assertEqual(change["kept"], ["terse"])

    def test_learning_survives_a_cold_start_via_state_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = FileAdapter(tmp)
            summarize_set().save(adapter.path_for("summarize"))
            state_path = Path(tmp) / "state.json"

            sync = StudioSync(adapter, "summarize", state_path=state_path,
                              execute=False, strategy="ucb")
            train(sync.ensure(), best="bullets")
            sync.save()

            # A brand-new process, same state file.
            reborn = StudioSync(adapter, "summarize", state_path=state_path,
                                execute=False, strategy="ucb")
            change = reborn.refresh()
            self.assertEqual(change["kept"], ["bullets", "terse"])
            self.assertEqual(reborn.ensure().best_for({"text": "x"}), "bullets")

    def test_publish_sends_the_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = FileAdapter(tmp)
            summarize_set().save(adapter.path_for("summarize"))
            sync = StudioSync(adapter, "summarize", execute=False, strategy="ucb")
            train(sync.ensure(), best="bullets")
            payload = sync.publish()
            self.assertEqual(payload["leader"], "bullets")
            written = json.loads((Path(tmp) / "summarize.results.json").read_text())
            self.assertEqual(written["leader"], "bullets")


if __name__ == "__main__":
    unittest.main()
