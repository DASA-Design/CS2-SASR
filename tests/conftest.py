# -*- coding: utf-8 -*-
"""
Module conftest.py
==================

Shared pytest fixtures for the test tree. Fixtures are lazy and scoped so files that do not depend on them pay no runtime cost.

Dimensional / PyDASA fixtures:

    - `method_cfg`: session-scoped JSON load of the dimensional method config.
    - `schema`: module-scoped PyDASA `Schema` built from the method config FDUs.
"""
# native python modules
from __future__ import annotations

import json
from pathlib import Path

# data types
from typing import Any, Dict

# testing framework
import pytest

# pydasa library
from pydasa.dimensional.vaschy import Schema

# local modules
from src.dimensional import build_schema


_ROOT = Path(__file__).resolve().parents[1]
_METHOD_DIM = _ROOT / "data" / "config" / "method" / "dimensional.json"


# ---- Dimensional / PyDASA fixtures ----

@pytest.fixture(scope="session")
def method_cfg() -> Dict[str, Any]:
    """*method_cfg()* `data/config/method/dimensional.json` parsed once per session."""
    return json.loads(_METHOD_DIM.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def schema(method_cfg: Dict[str, Any]) -> Schema:
    """*schema()* PyDASA `Schema` built from `method_cfg["fdus"]`, module-cached."""
    return build_schema(method_cfg["fdus"])
