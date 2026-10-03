"""Plugging into a prompt studio, without picking one.

"Prompt studio" is a category, not a product — PromptLayer, PromptHub,
Portkey, Bedrock Prompt Management, Langfuse, an internal Git repo of YAML.
They disagree about almost everything except two operations:

    fetch(name)            -> the prompt and its variants
    publish(name, payload) -> here is how they performed

That pair is the whole contract (`PromptStudioAdapter`). Three adapters
implement it out of the box — a directory of JSON files, a generic REST
endpoint, and a pair of callables for anything with an SDK — and
`prompt_set_from_records` maps most vendors' JSON onto `PromptSet` by
naming their keys, so a new studio is usually a few keyword arguments
rather than a new class.

`StudioSync` is the operational loop on top: pull the prompts, route
traffic, push results back, and — the part that matters — **re-pull safely
after someone edits a prompt**. An edited variant loses its learned
reputation and starts over; the untouched ones keep theirs. Getting that
wrong means an edit silently inherits the old prompt's win rate, and your
dashboard reports a result that was never measured.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from .prompts import PromptRouter, PromptSet, PromptVariant


class PromptStudioAdapter(Protocol):
    """Two operations, both optional to make useful."""

    def fetch(self, name: str) -> PromptSet:
        """Load a prompt and its variants from the studio."""
        ...

    def publish(self, name: str, payload: dict) -> None:
        """Push learned performance back (the output of `router.export()`)."""
        ...


# ---------------------------------------------------------------------------
# Mapping a vendor's JSON onto a PromptSet
# ---------------------------------------------------------------------------


def prompt_set_from_records(
    name: str,
    records: Iterable[dict],
    id_key: str = "id",
    template_key: str = "template",
    system_key: str = "system",
    model_key: str = "model",
    version_key: str = "version",
    label_key: str = "name",
    description: str = "",
) -> PromptSet:
    """Build a `PromptSet` from a list of vendor dicts by naming their keys.

    Everything not consumed is kept in `metadata`, so a studio's ids,
    labels, and timestamps survive the round trip back through `publish`.
    """
    consumed = {id_key, template_key, system_key, model_key, version_key, label_key}
    variants = []
    for index, record in enumerate(records):
        template = record.get(template_key)
        if template is None:
            raise KeyError(
                f"record {index} in prompt set {name!r} has no {template_key!r} key; "
                f"keys present: {sorted(record)}"
            )
        variant = PromptVariant(
            id=str(record.get(id_key, f"v{index}")),
            template=str(template),
            system=record.get(system_key),
            name=str(record.get(label_key, "") or ""),
            version=str(record.get(version_key, "1")),
            metadata={k: v for k, v in record.items() if k not in consumed},
        )
        model = record.get(model_key)
        if model:
            variant.model = str(model)
        variants.append(variant)
    return PromptSet(name=name, variants=variants, description=description)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


class FileAdapter:
    """A directory of JSON files.

    Reads `<directory>/<name>.json` and writes results to
    `<directory>/<name>.results.json`. Every studio can export JSON, so
    this is the zero-integration path: export, point at the folder, and
    read the results file back in.

    Accepts either this framework's `PromptSet` shape or a bare list of
    records; pass `record_keys` to map a vendor's field names.
    """

    def __init__(
        self,
        directory: str | Path,
        record_keys: dict[str, str] | None = None,
        results_suffix: str = ".results.json",
    ):
        self.directory = Path(directory)
        self.record_keys = record_keys or {}
        self.results_suffix = results_suffix

    def path_for(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def fetch(self, name: str) -> PromptSet:
        data = json.loads(self.path_for(name).read_text())
        return _coerce(name, data, self.record_keys)

    def publish(self, name: str, payload: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{name}{self.results_suffix}"
        target.write_text(json.dumps(payload, indent=2, sort_keys=True))


class HTTPAdapter:
    """A generic REST studio.

    `fetch_url` and `publish_url` are format strings taking `{name}`. The
    response may be a `PromptSet` dict, a bare list of records, or an
    object with the records under `records_key`; `record_keys` maps a
    vendor's field names onto `PromptVariant`'s.

    stdlib `urllib` only — this package has no dependencies, and adding
    one to talk to an HTTP endpoint would be a poor trade.
    """

    def __init__(
        self,
        fetch_url: str,
        publish_url: str | None = None,
        headers: dict[str, str] | None = None,
        records_key: str | None = None,
        record_keys: dict[str, str] | None = None,
        timeout: float = 10.0,
        opener: Callable[[urllib.request.Request, float], Any] | None = None,
    ):
        self.fetch_url = fetch_url
        self.publish_url = publish_url
        self.headers = {"content-type": "application/json", **(headers or {})}
        self.records_key = records_key
        self.record_keys = record_keys or {}
        self.timeout = timeout
        # Injectable so the adapter is testable without a socket.
        self.opener = opener or (lambda req, timeout: urllib.request.urlopen(req, timeout=timeout))

    def _call(self, url: str, body: dict | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            url, data=data, headers=self.headers,
            method="POST" if data is not None else "GET",
        )
        with self.opener(request, self.timeout) as response:
            raw = response.read()
        return json.loads(raw) if raw else None

    def fetch(self, name: str) -> PromptSet:
        data = self._call(self.fetch_url.format(name=name))
        if self.records_key is not None and isinstance(data, dict):
            data = data[self.records_key]
        return _coerce(name, data, self.record_keys)

    def publish(self, name: str, payload: dict) -> None:
        if self.publish_url is None:
            raise RuntimeError("this HTTPAdapter is read-only (no publish_url)")
        self._call(self.publish_url.format(name=name), payload)


class CallableAdapter:
    """Wrap two functions — the escape hatch for a studio with an SDK.

        CallableAdapter(
            fetch=lambda name: prompt_set_from_records(name, sdk.list(name)),
            publish=lambda name, payload: sdk.annotate(name, payload),
        )
    """

    def __init__(
        self,
        fetch: Callable[[str], PromptSet],
        publish: Callable[[str, dict], None] | None = None,
    ):
        self._fetch = fetch
        self._publish = publish

    def fetch(self, name: str) -> PromptSet:
        return self._fetch(name)

    def publish(self, name: str, payload: dict) -> None:
        if self._publish is None:
            raise RuntimeError("this CallableAdapter is read-only (no publish function)")
        self._publish(name, payload)


def _coerce(name: str, data: Any, record_keys: dict[str, str]) -> PromptSet:
    """Accept a PromptSet dict or a bare list of vendor records."""
    if isinstance(data, dict) and "variants" in data:
        return PromptSet.from_dict({**data, "name": data.get("name", name)})
    if isinstance(data, list):
        return prompt_set_from_records(name, data, **record_keys)
    raise ValueError(
        f"cannot read prompt set {name!r}: expected a list of records or an object "
        f"with 'variants', got {type(data).__name__}"
    )


# ---------------------------------------------------------------------------
# The sync loop
# ---------------------------------------------------------------------------


class StudioSync:
    """Keep a `PromptRouter` in step with a studio that people are editing.

    The lifecycle is deliberately explicit — no background threads, no
    hidden polling. Call `refresh()` when the studio says its prompts
    changed (webhook, poll, deploy hook); call `publish()` when you want
    the numbers to show up next to the prompts.
    """

    def __init__(
        self,
        adapter: PromptStudioAdapter,
        name: str,
        state_path: str | Path | None = None,
        **router_kwargs: Any,
    ):
        self.adapter = adapter
        self.name = name
        self.state_path = Path(state_path) if state_path else None
        self.router_kwargs = router_kwargs
        self.router: PromptRouter | None = None
        self.last_change: dict[str, list[str]] = {}

    def refresh(self) -> dict[str, list[str]]:
        """Re-pull the prompts and rebuild the router, keeping what's still valid.

        Returns what changed: `added`, `removed`, `edited` (same id, new
        text — learning discarded), and `kept` (learning carried over).
        """
        incoming = self.adapter.fetch(self.name)
        # Prior learning comes from the live router, or from disk on a
        # cold start. Both arrive as the same state dict, so the
        # fingerprint comparison below does not care which.
        if self.router is not None:
            prior = self.router.state()
        elif self.state_path is not None and self.state_path.exists():
            prior = json.loads(self.state_path.read_text())
        else:
            prior = None

        before = prior.get("fingerprints", {}) if prior else {}
        now = {v.id: v.fingerprint for v in incoming.variants}
        change = {
            "added": sorted(set(now) - set(before)),
            "removed": sorted(set(before) - set(now)),
            "edited": sorted(i for i in set(before) & set(now) if before[i] != now[i]),
            "kept": sorted(i for i in set(before) & set(now) if before[i] == now[i]),
        }

        router = PromptRouter(incoming, **self.router_kwargs)
        # `load` drops any variant whose fingerprint moved, so an edited
        # prompt never inherits the old prompt's win rate.
        if prior is not None:
            router.load(prior)

        self.router = router
        self.last_change = change
        return change

    def ensure(self) -> PromptRouter:
        """The current router, pulling the prompts on first use."""
        if self.router is None:
            self.refresh()
        assert self.router is not None
        return self.router

    def publish(self) -> dict:
        """Push learned performance back to the studio."""
        payload = self.ensure().export()
        self.adapter.publish(self.name, payload)
        return payload

    def save(self) -> None:
        if self.state_path is not None and self.router is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.router.save(self.state_path)
