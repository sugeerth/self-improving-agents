"""An HTTP API in front of the prompt router.

A prompt studio is usually not a Python process. This exposes the router
over JSON so any of them can call it:

    POST /v1/prompt_sets/summarize/route   {"variables": {"text": "..."}}
    -> {"run_id": "...", "variant_id": "bullets", "prompt": "Summarize..."}

    POST /v1/feedback   {"run_id": "...", "reward": 0.9}
    -> {"ok": true}

Two calls. The studio keeps executing prompts on its own stack; the
router only decides which variant to send and learns from what comes
back. `/run` is there for the case where you want it to execute too.

The split here is deliberate: `PromptService` holds the state and
implements every operation as a plain method, and `serve()` is a thin
`http.server` shim over it. So the API is testable without a socket, and
embeddable in whatever web framework you already run — Flask, FastAPI,
Lambda — by calling the methods directly.

Stdlib only. `ThreadingHTTPServer` handles concurrent studio traffic and
a lock guards the routers, since routing mutates learned state.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .prompts import MissingVariables, PromptRouter, PromptSet


class ServiceError(Exception):
    """An error with an HTTP status attached."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Registration:
    router: PromptRouter
    config: dict


class PromptService:
    """The API's logic, with no HTTP in it.

    `execute` defaults to False: a service that only decides needs no API
    key, makes no upstream calls, and cannot run up a bill. Turn it on
    per prompt set when you want the service to call the model too.
    """

    def __init__(
        self,
        client: Any = None,
        state_dir: str | Path | None = None,
        default_strategy: str = "contextual",
        execute: bool = False,
    ):
        self.client = client
        self.state_dir = Path(state_dir) if state_dir else None
        self.default_strategy = default_strategy
        self.execute = execute
        self._registry: dict[str, Registration] = {}
        self._lock = threading.RLock()
        self._runs: dict[str, str] = {}      # run_id -> prompt set name

    # -- registration ----------------------------------------------------

    def register(self, prompt_set: PromptSet, **config: Any) -> dict:
        """Add or replace a prompt set. Learning survives a replace when
        the variant's text did not change (see `PromptVariant.fingerprint`)."""
        settings = {
            "strategy": self.default_strategy,
            "execute": self.execute,
            **config,
        }
        router = PromptRouter(prompt_set, client=self.client, **settings)

        with self._lock:
            existing = self._registry.get(prompt_set.name)
            if existing is not None:
                router.load(existing.router.state())
            elif self.state_dir is not None:
                router.restore(self._state_path(prompt_set.name))
            self._registry[prompt_set.name] = Registration(router, settings)
        return {
            "name": prompt_set.name,
            "variants": prompt_set.ids,
            "strategy": settings["strategy"],
            "execute": bool(settings["execute"]),
        }

    def unregister(self, name: str) -> dict:
        with self._lock:
            if self._registry.pop(name, None) is None:
                raise ServiceError(404, f"no prompt set {name!r}")
            for run_id, owner in list(self._runs.items()):
                if owner == name:
                    del self._runs[run_id]
        return {"name": name, "removed": True}

    def list_sets(self) -> dict:
        with self._lock:
            return {
                "prompt_sets": [
                    {
                        "name": name,
                        "variants": reg.router.prompt_set.ids,
                        "strategy": reg.config["strategy"],
                        "execute": bool(reg.config["execute"]),
                        "pending_feedback": reg.router.pending,
                    }
                    for name, reg in sorted(self._registry.items())
                ]
            }

    def _router(self, name: str) -> PromptRouter:
        with self._lock:
            reg = self._registry.get(name)
        if reg is None:
            raise ServiceError(404, f"no prompt set {name!r}; register it first")
        return reg.router

    def _state_path(self, name: str) -> Path:
        assert self.state_dir is not None
        return self.state_dir / f"{name}.state.json"

    # -- the two calls that matter ---------------------------------------

    def route(self, name: str, variables: dict) -> dict:
        """Decide which variant to use and render it. Executes nothing."""
        return self._decide(name, variables, execute=False)

    def run(self, name: str, variables: dict) -> dict:
        """Decide, render, and execute. Requires a configured client."""
        return self._decide(name, variables, execute=True)

    def _decide(self, name: str, variables: dict, execute: bool) -> dict:
        router = self._router(name)
        if execute and not router.execute:
            raise ServiceError(
                400,
                f"prompt set {name!r} is registered as decision-only; "
                "register it with execute=true to run prompts here",
            )
        if not isinstance(variables, dict):
            raise ServiceError(400, "'variables' must be an object")
        try:
            # Deliberately outside the service lock: with execute=True this
            # is a model call, and serializing every studio request behind
            # one mutex would make the API the bottleneck. PromptRouter
            # does its own locking around the parts that mutate.
            result = router.run(variables) if execute else router.route(variables)
        except MissingVariables as exc:
            raise ServiceError(400, str(exc)) from exc
        with self._lock:
            self._runs[result.run_id] = name
        return result.to_dict()

    def feedback(
        self,
        run_id: str,
        reward: float,
        failed: bool | None = None,
        cost: float | None = None,
    ) -> dict:
        """Report how a routed call went."""
        with self._lock:
            name = self._runs.pop(run_id, None)
        if name is None:
            raise ServiceError(404, f"unknown, expired, or already-scored run_id {run_id!r}")
        try:
            reward = float(reward)
        except (TypeError, ValueError) as exc:
            raise ServiceError(400, f"reward must be a number, got {reward!r}") from exc
        router = self._router(name)
        try:
            router.feedback(run_id, reward, failed=failed, cost=cost)
        except KeyError as exc:
            raise ServiceError(404, str(exc)) from exc
        return {"ok": True, "prompt_set": name, "run_id": run_id, "reward": reward}

    # -- reporting -------------------------------------------------------

    def stats(self, name: str) -> dict:
        router = self._router(name)
        leader = router.leader()
        return {
            "prompt_set": name,
            "stats": [s.to_dict() for s in router.stats()],
            # None means the intervals still overlap: too early to call.
            "leader": leader.variant_id if leader else None,
            "pending_feedback": router.pending,
        }

    def export(self, name: str) -> dict:
        return self._router(name).export()

    def best_for(self, name: str, variables: dict) -> dict:
        router = self._router(name)
        try:
            variant_id = router.best_for(variables)
        except MissingVariables as exc:
            raise ServiceError(400, str(exc)) from exc
        return {"prompt_set": name, "variant_id": variant_id}

    # -- persistence -----------------------------------------------------

    def save(self) -> dict:
        """Write every router's learned state to `state_dir`."""
        if self.state_dir is None:
            raise ServiceError(400, "this service has no state_dir configured")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            names = list(self._registry)
            for name in names:
                self._registry[name].router.save(self._state_path(name))
        return {"saved": sorted(names)}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

ROUTES: list[tuple[str, str, Callable[[PromptService, list[str], dict], dict]]] = [
    ("GET", "/healthz", lambda s, p, b: {"ok": True}),
    ("GET", "/v1/prompt_sets", lambda s, p, b: s.list_sets()),
    ("POST", "/v1/prompt_sets", lambda s, p, b: s.register(
        PromptSet.from_dict(b.get("prompt_set", b)), **b.get("config", {}))),
    ("DELETE", "/v1/prompt_sets/*", lambda s, p, b: s.unregister(p[0])),
    ("POST", "/v1/prompt_sets/*/route", lambda s, p, b: s.route(p[0], b.get("variables", {}))),
    ("POST", "/v1/prompt_sets/*/run", lambda s, p, b: s.run(p[0], b.get("variables", {}))),
    ("POST", "/v1/prompt_sets/*/best", lambda s, p, b: s.best_for(p[0], b.get("variables", {}))),
    ("GET", "/v1/prompt_sets/*/stats", lambda s, p, b: s.stats(p[0])),
    ("GET", "/v1/prompt_sets/*/export", lambda s, p, b: s.export(p[0])),
    ("POST", "/v1/feedback", lambda s, p, b: s.feedback(
        b.get("run_id", ""), b.get("reward", 0.0),
        failed=b.get("failed"), cost=b.get("cost"))),
    ("POST", "/v1/save", lambda s, p, b: s.save()),
]


DASHBOARD = Path(__file__).with_name("dashboard.html")


HEAD_BODY_SPLIT = "<!-- ==== body ==== -->"


def dashboard_html() -> str:
    """The console page, wrapped in the document shell it needs on its own.

    `dashboard.html` is written to be publishable as a standalone artifact,
    where the host supplies `<html>`, `<head>` and `<body>`. Served from
    here there is no host, so this splits the file at its marker and adds
    the shell around it.
    """
    content = DASHBOARD.read_text()
    head, marker, body = content.partition(HEAD_BODY_SPLIT)
    if not marker:                       # marker removed: serve it as-is
        head, body = "", content
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>\n"
        f"{head}</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def _match(method: str, path: str) -> tuple[Callable, list[str]] | None:
    parts = [p for p in path.split("/") if p]
    for route_method, pattern, handler in ROUTES:
        if route_method != method:
            continue
        expected = [p for p in pattern.split("/") if p]
        if len(expected) != len(parts):
            continue
        captured = [got for want, got in zip(expected, parts) if want == "*"]
        if all(want == "*" or want == got for want, got in zip(expected, parts)):
            return handler, captured
    return None


def make_handler(service: PromptService, api_key: str | None = None, quiet: bool = True):
    """Build a request handler class bound to a service."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "graphagents-prompt-service"

        def log_message(self, fmt: str, *args: Any) -> None:
            if not quiet:
                super().log_message(fmt, *args)

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self._raw(status, body, "application/json")

        def _raw(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_dashboard(self) -> None:
            try:
                page = dashboard_html().encode()
            except OSError as exc:
                self._send(500, {"error": f"dashboard unavailable: {exc}"})
                return
            self._raw(200, page, "text/html; charset=utf-8")

        def _authorized(self) -> bool:
            if api_key is None:
                return True
            header = self.headers.get("authorization", "")
            return header == f"Bearer {api_key}"

        def _handle(self, method: str) -> None:
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            path = self.path.split("?", 1)[0]
            if method == "GET" and path in ("/", "/index.html"):
                self._serve_dashboard()
                return
            match = _match(method, path)
            if match is None:
                self._send(404, {"error": f"no route for {method} {path}"})
                return
            handler, captured = match

            body: dict = {}
            length = int(self.headers.get("content-length") or 0)
            if length:
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError as exc:
                    self._send(400, {"error": f"invalid JSON body: {exc}"})
                    return
                if not isinstance(body, dict):
                    self._send(400, {"error": "body must be a JSON object"})
                    return

            try:
                self._send(200, handler(service, captured, body))
            except ServiceError as exc:
                self._send(exc.status, {"error": exc.message})
            except (KeyError, ValueError) as exc:
                # Malformed prompt sets and bad ids land here; they are the
                # caller's problem, so 400, not a 500 and a stack trace.
                self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:                  # noqa: BLE001 - keep the server up
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self) -> None:      # noqa: N802 - BaseHTTPRequestHandler API
            self._handle("GET")

        def do_POST(self) -> None:     # noqa: N802
            self._handle("POST")

        def do_DELETE(self) -> None:   # noqa: N802
            self._handle("DELETE")

    return Handler


def serve(
    service: PromptService,
    host: str = "127.0.0.1",
    port: int = 8080,
    api_key: str | None = None,
    quiet: bool = True,
) -> ThreadingHTTPServer:
    """Start the API. Returns the server; call `serve_forever()` on it.

    Binds to loopback by default — this speaks for your prompt routing
    and, with `execute=True`, your API key.
    """
    server = ThreadingHTTPServer((host, port), make_handler(service, api_key, quiet))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Serve the prompt router over HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--state-dir", default=None,
                        help="directory to persist learned state into")
    parser.add_argument("--strategy", default="contextual",
                        choices=["contextual", "ucb", "thompson", "softmax"])
    parser.add_argument("--execute", action="store_true",
                        help="let the service call the model (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--api-key", default=None, help="require this bearer token")
    parser.add_argument("--prompt-set", action="append", default=[],
                        help="JSON file to register at startup (repeatable)")
    args = parser.parse_args(argv)

    service = PromptService(
        state_dir=args.state_dir,
        default_strategy=args.strategy,
        execute=args.execute,
    )
    for path in args.prompt_set:
        registered = service.register(PromptSet.load(path))
        print(f"registered {registered['name']}: {registered['variants']}")

    server = serve(service, args.host, args.port, args.api_key, quiet=False)
    print(f"console  http://{args.host}:{args.port}/")
    print(f"api      http://{args.host}:{args.port}/v1/  "
          f"(strategy={args.strategy}, execute={args.execute})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        if args.state_dir:
            print(service.save())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
