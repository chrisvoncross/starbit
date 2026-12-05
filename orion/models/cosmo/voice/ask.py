"""Der Kandidat. Adresse und Name kommen von außen. Die Antwort tritt nicht in die Grammatik ein."""

from __future__ import annotations

import json
import os
from urllib.request import Request, urlopen


def propose(prompt: str, post=None, url: str | None = None, model: str | None = None) -> tuple[str, str, str] | None:
    address = url or os.environ.get("COSMO_LLM_URL", "")
    name = model or os.environ.get("COSMO_LLM_MODEL", "")
    if not address or not name:
        raise ValueError("the address and the model name come from outside")
    send = post or _post
    reply = send(address, {"model": name, "messages": [{"role": "user", "content": prompt}]})
    return _read(str(reply))


def _post(address: str, payload: dict) -> str:
    data = json.dumps(payload).encode()
    request = Request(address, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode())
    return body["choices"][0]["message"]["content"]


def _read(reply: str) -> tuple[str, str, str] | None:
    if reply.startswith("sentence "):
        return ("sentence", "", reply.split(" ", 1)[1].strip())
    if reply.startswith("body "):
        head, _, source = reply.partition("\n")
        name = head.split(" ", 1)[1].strip()
        if not name or not source:
            return None
        return ("body", name, source)
    return None
