'''ChEMBL being down must not stop the app from starting.

`chembl_webresource_client.new_client` (and `.utils`) fetch the API schema from EBI
*while being imported*, so a top-level import of either turned a ChEMBL outage into
an app that would not start. They are reached through `backend.utils.chembl_client`
now; these tests cut the network and check that every importer still imports, that
first use raises `ChEMBLUnavailableError`, and that the client recovers once
ChEMBL is back.
'''

from __future__ import annotations

import importlib
import sys
import types

IMPORTERS = [
    "backend.kgg.api_utils",
    "backend.utils.chemical_annotator.chembl_utils",
    "backend.utils.chemical_annotator.misc_utils",
    "core.tools.knowledge_graph_tools",
]
CHEMBL_MODULES = ["chembl_webresource_client.new_client", "chembl_webresource_client.utils"]


def _fresh(monkey_requests_get):
    '''Re-import the wrapper and its importers with `requests.get` replaced.'''
    import requests

    original = requests.get
    requests.get = monkey_requests_get
    for name in [*CHEMBL_MODULES, "backend.utils.chembl_client", *IMPORTERS]:
        sys.modules.pop(name, None)
    return requests, original


def _down(*args, **kwargs):
    import requests

    raise requests.ConnectionError("simulated: ChEMBL unreachable")


def test_importers_load_while_chembl_is_down():
    requests, original = _fresh(_down)
    try:
        for name in IMPORTERS:
            importlib.import_module(name)
        for name in CHEMBL_MODULES:
            assert name not in sys.modules, f"{name} was imported (and hit the network) at startup"
    finally:
        requests.get = original


def test_first_use_raises_a_named_error_and_then_recovers():
    requests, original = _fresh(_down)
    try:
        chembl_client = importlib.import_module("backend.utils.chembl_client")
        chembl_client.RETRY_COOLDOWN_SECONDS = 0
        chembl_utils = importlib.import_module("backend.utils.chemical_annotator.chembl_utils")

        try:
            chembl_utils.molecule.filter(chembl_id="CHEMBL25")
        except chembl_client.ChEMBLUnavailableError as exc:
            assert "simulated" in str(exc)
        else:
            raise AssertionError("a ChEMBL call succeeded with the network down")

        # ChEMBL comes back: the next use builds the client instead of staying broken.
        fake_new_client = types.SimpleNamespace(molecule=types.SimpleNamespace(filter=lambda **kw: ["ok"]))
        sys.modules["chembl_webresource_client.new_client"] = types.SimpleNamespace(new_client=fake_new_client)
        assert chembl_utils.molecule.filter(chembl_id="CHEMBL25") == ["ok"]
    finally:
        requests.get = original
        for name in [*CHEMBL_MODULES, "backend.utils.chembl_client", *IMPORTERS]:
            sys.modules.pop(name, None)


def test_failure_is_remembered_during_the_cooldown():
    requests, original = _fresh(_down)
    try:
        chembl_client = importlib.import_module("backend.utils.chembl_client")
        calls = []

        def loader():
            calls.append(1)
            raise ConnectionError("down")

        lazy = chembl_client._LazyClient("probe", loader)
        for _ in range(3):
            try:
                lazy.anything
            except chembl_client.ChEMBLUnavailableError:
                pass
        assert len(calls) == 1, "a known-down ChEMBL was retried inside the cooldown"
    finally:
        requests.get = original
        sys.modules.pop("backend.utils.chembl_client", None)
