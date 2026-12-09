from types import SimpleNamespace
from unittest.mock import Mock

import pygame

from game import Game
from simulation import OUTCOME_ABORTED


def test_x_aborts_an_active_mission(monkeypatch):
    game = Game.__new__(Game)
    game.renderer = None
    game.sim = SimpleNamespace(
        mission=object(),
        mission_summary=None,
        end_mission=Mock(),
    )
    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x)],
    )

    game.handle_events()

    game.sim.end_mission.assert_called_once_with(OUTCOME_ABORTED, "Mission aborted.")


def test_x_does_not_replace_an_existing_mission_result(monkeypatch):
    game = Game.__new__(Game)
    game.renderer = None
    game.sim = SimpleNamespace(
        mission=object(),
        mission_summary={"result": "MISSION SUCCESS"},
        end_mission=Mock(),
    )
    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x)],
    )

    game.handle_events()

    game.sim.end_mission.assert_not_called()
