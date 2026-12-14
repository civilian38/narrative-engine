"""Registry of all 10 benchmark scenario packs."""

from __future__ import annotations

from benchmarks.scenarios.pack_01 import PACK_01
from benchmarks.scenarios.pack_02 import PACK_02
from benchmarks.scenarios.pack_03 import PACK_03
from benchmarks.scenarios.pack_04 import PACK_04
from benchmarks.scenarios.pack_05 import PACK_05
from benchmarks.scenarios.pack_06 import PACK_06
from benchmarks.scenarios.pack_07 import PACK_07
from benchmarks.scenarios.pack_08 import PACK_08
from benchmarks.scenarios.pack_09 import PACK_09
from benchmarks.scenarios.pack_10 import PACK_10
from benchmarks.scenarios.types import (
    ScenarioCharacterSpec,
    ScenarioDialogueSpec,
    ScenarioPack,
    ScenarioTurnSpec,
    validate_scenario_pack,
)

ALL_SCENARIO_PACKS: tuple[ScenarioPack, ...] = (
    PACK_01,
    PACK_02,
    PACK_03,
    PACK_04,
    PACK_05,
    PACK_06,
    PACK_07,
    PACK_08,
    PACK_09,
    PACK_10,
)

SCENARIO_PACKS_BY_ID: dict[str, ScenarioPack] = {
    pack.pack_id: pack for pack in ALL_SCENARIO_PACKS
}

__all__ = [
    "ALL_SCENARIO_PACKS",
    "SCENARIO_PACKS_BY_ID",
    "ScenarioCharacterSpec",
    "ScenarioDialogueSpec",
    "ScenarioPack",
    "ScenarioTurnSpec",
    "validate_scenario_pack",
]
