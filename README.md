# Smart Hospital Bed with Pressure-Adaptive Position Monitoring

> **Disclaimer:** This is an assistive medical **prototype, not a certified medical device**. Hardware-dependent firmware (`firmware/esp32_bed_controller.ino`) is **UNVERIFIED** until physical assembly and bench testing.

## Structure
- `src/config.py`: Clinician-configurable thresholds and non-negotiable safety limits.
- `src/simulator.py`: 16×16 pressure map simulator, 4-cell pneumatic physics, and fault injection.
- `src/sensor.py`: ≥10 Hz scanning, de-ghosting, dead-cell interpolation, EMA filtering, and calibration.
- `src/classifier.py`: Feature-based RandomForest vs. Small 2D CNN with person-level train/test split.
- `src/controller.py`: Deterministic safety & actuator FSM (ML is advisory only).
- `src/dashboard.py`: FastAPI live dashboard (heatmap, alerts, caregiver override).
- `src/main.py`: End-to-end integration & acceptance demo.
- `firmware/esp32_bed_controller.ino`: ESP32 C++ firmware sketch (**UNVERIFIED**).

## Quick Start
```bash
pip install -r requirements.txt
pytest -v
python -m src.main
```
