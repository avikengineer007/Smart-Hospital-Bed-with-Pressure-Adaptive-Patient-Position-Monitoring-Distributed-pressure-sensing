"""Phase 5: FastAPI dashboard with 16x16 heatmap, history, alerts, and caregiver override."""

from collections import deque
from dataclasses import asdict
from typing import Any, Deque, Dict, List
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.config import BedConfig, Position
from src.controller import AlertState, ControllerMode


class DashboardState:
    """In-memory state shared between the control loop and FastAPI."""

    def __init__(self, config: BedConfig) -> None:
        self.cfg = config
        self.heatmap: List[List[float]] = [[0.0] * config.cols for _ in range(config.rows)]
        self.cell_pressures_kpa: List[float] = [12.0] * config.num_cells
        self.zone_load_time_s: List[float] = [0.0] * config.num_cells
        self.position: str = Position.EMPTY.value
        self.confidence: float = 1.0
        self.mode: str = ControllerMode.NORMAL.value
        self.alerts: Dict[str, Any] = asdict(AlertState())
        self.caregiver_override: bool = False
        self.history: Deque[Dict[str, Any]] = deque(maxlen=100)


class OverrideRequest(BaseModel):
    active: bool


class ClinicianConfigRequest(BaseModel):
    reposition_alert_s: float
    zone_high_pressure_threshold: float


def create_app(state: DashboardState) -> FastAPI:
    app = FastAPI(title="Smart Hospital Bed Prototype Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return """<!DOCTYPE html>
<html>
<head>
  <title>Smart Hospital Bed Prototype</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    .grid { display: flex; gap: 24px; flex-wrap: wrap; }
    .card { background: #1e293b; padding: 16px; border-radius: 10px; min-width: 300px; }
    canvas { border: 1px solid #475569; border-radius: 6px; image-rendering: pixelated; }
    button { padding: 10px 16px; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
    .stop { background: #ef4444; color: white; }
    .resume { background: #22c55e; color: white; }
    .alert { color: #fca5a5; font-weight: 600; }
  </style>
</head>
<body>
  <h2>Smart Hospital Bed — Prototype Dashboard (Not a Certified Medical Device)</h2>
  <div class="grid">
    <div class="card">
      <h3>16x16 Pressure Heatmap</h3>
      <canvas id="hm" width="320" height="320"></canvas>
    </div>
    <div class="card">
      <h3>Status &amp; Alerts</h3>
      <p>Position (Advisory): <b id="pos">-</b> (<span id="conf">-</span>)</p>
      <p>Controller Mode: <b id="mode">-</b></p>
      <p>Air Cells (kPa): <b id="cells">-</b></p>
      <p>Zone Load Timers (s): <b id="timers">-</b></p>
      <div id="alerts" class="alert"></div>
      <br/>
      <button class="stop" onclick="setOverride(true)">CAREGIVER STOP / OVERRIDE</button>
      <button class="resume" onclick="setOverride(false)">Resume Auto</button>
    </div>
  </div>
  <script>
    async function setOverride(active) {
      await fetch('/api/override', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({active})
      });
    }
    async function refresh() {
      const r = await fetch('/api/state');
      const d = await r.json();
      document.getElementById('pos').textContent = d.position;
      document.getElementById('conf').textContent = (d.confidence * 100).toFixed(1) + '%';
      document.getElementById('mode').textContent = d.mode;
      document.getElementById('cells').textContent = d.cell_pressures_kpa.map(v => v.toFixed(1)).join(', ');
      document.getElementById('timers').textContent = d.zone_load_time_s.map(v => v.toFixed(1)).join(', ');
      document.getElementById('alerts').textContent = (d.alerts.messages || []).join(' | ');
      const ctx = document.getElementById('hm').getContext('2d');
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 16; c++) {
          const v = Math.min(1, Math.max(0, d.heatmap[r][c]));
          const red = Math.floor(v * 255);
          const blue = Math.floor((1 - v) * 180);
          ctx.fillStyle = `rgb(${red}, 40, ${blue})`;
          ctx.fillRect(c * 20, r * 20, 20, 20);
        }
      }
    }
    setInterval(refresh, 250);
    refresh();
  </script>
</body>
</html>"""

    @app.get("/api/state")
    def get_state() -> Dict[str, Any]:
        return {
            "heatmap": state.heatmap,
            "cell_pressures_kpa": state.cell_pressures_kpa,
            "zone_load_time_s": state.zone_load_time_s,
            "position": state.position,
            "confidence": state.confidence,
            "mode": state.mode,
            "alerts": state.alerts,
            "caregiver_override": state.caregiver_override,
            "history_count": len(state.history),
        }

    @app.post("/api/override")
    def set_override(req: OverrideRequest) -> Dict[str, Any]:
        state.caregiver_override = req.active
        return {"caregiver_override": state.caregiver_override}

    @app.post("/api/config")
    def update_config(req: ClinicianConfigRequest) -> Dict[str, Any]:
        state.cfg.clinician.reposition_alert_s = req.reposition_alert_s
        state.cfg.clinician.zone_high_pressure_threshold = req.zone_high_pressure_threshold
        return {
            "reposition_alert_s": state.cfg.clinician.reposition_alert_s,
            "zone_high_pressure_threshold": state.cfg.clinician.zone_high_pressure_threshold,
        }

    return app
