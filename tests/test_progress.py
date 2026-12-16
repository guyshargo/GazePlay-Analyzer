from __future__ import annotations

import pytest

from gazeplay.pipeline import Progress


def test_overall_progress_uses_completed_work_units_not_fixed_stage_weights():
    progress = Progress()
    progress.start("load")
    progress.step("load")
    progress.set_plan({"load": 1, "objects": 1, "room": 100, "gaze": 100, "report": 101})
    progress.complete("load")

    assert progress.overall() == pytest.approx(1 / 303)

    progress.start("room")
    progress.update(0.5)
    assert progress.stage_fraction() == pytest.approx(0.5)
    assert progress.overall() == pytest.approx(51 / 303)


def test_progress_steps_are_capped_at_the_planned_total():
    progress = Progress()
    progress.set_plan({"load": 2, "objects": 1})
    progress.start("load")
    progress.step()
    progress.step()
    progress.step()

    assert progress.stage_fraction() == pytest.approx(1.0)
    assert progress.overall() == pytest.approx(2 / 3)
