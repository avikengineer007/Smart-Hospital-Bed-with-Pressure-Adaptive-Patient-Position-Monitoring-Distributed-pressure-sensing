"""Tests for Phase 5: Dashboard API, state, caregiver override, and clinician config."""

from fastapi.testclient import TestClient
from src.config import BedConfig
from src.dashboard import DashboardState, create_app


def test_dashboard_endpoints():
    cfg = BedConfig()
    state = DashboardState(cfg)
    app = create_app(state)
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200
    assert "Smart Hospital Bed" in r.text

    s = client.get("/api/state")
    assert s.status_code == 200
    data = s.json()
    assert len(data["heatmap"]) == 16
    assert len(data["cell_pressures_kpa"]) == 4

    ov = client.post("/api/override", json={"active": True})
    assert ov.status_code == 200
    assert ov.json()["caregiver_override"] is True

    cfg_res = client.post(
        "/api/config",
        json={"reposition_alert_s": 45.0, "zone_high_pressure_threshold": 0.7},
    )
    assert cfg_res.status_code == 200
    assert cfg.clinician.reposition_alert_s == 45.0
