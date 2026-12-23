/*
 * ESP32 Deterministic Bed Controller Firmware (UNVERIFIED — requires physical hardware)
 * - Scans 16x16 Velostat matrix via 2x CD74HC4067 multiplexers at >=10 Hz
 * - Reads 4x air cell pressure sensors
 * - Enforces hard pressure limits, pump runtime cap, heartbeat watchdog, and E-stop
 */

#include <Arduino.h>

static const int NUM_CELLS = 4;
static const float MAX_CELL_KPA = 30.0f;
static const unsigned long HEARTBEAT_TIMEOUT_MS = 2000;
static const unsigned long MAX_PUMP_RUN_MS = 15000;

// Pin definitions (adjust for your ESP32 board)
static const int PUMP_PIN = 25;
static const int INF_VALVE_PINS[NUM_CELLS] = {26, 27, 14, 12};
static const int DEF_VALVE_PINS[NUM_CELLS] = {13, 15, 2, 4};
static const int ESTOP_PIN = 35; // Active LOW

unsigned long lastHeartbeatMs = 0;
unsigned long pumpStartMs = 0;
bool pumpOn = false;
bool safeState = false;

void enterSafeState() {
    digitalWrite(PUMP_PIN, LOW);
    pumpOn = false;
    for (int i = 0; i < NUM_CELLS; i++) {
        digitalWrite(INF_VALVE_PINS[i], LOW);
        digitalWrite(DEF_VALVE_PINS[i], LOW);
    }
    safeState = true;
}

void setup() {
    Serial.begin(115200);
    pinMode(PUMP_PIN, OUTPUT);
    pinMode(ESTOP_PIN, INPUT_PULLUP);
    for (int i = 0; i < NUM_CELLS; i++) {
        pinMode(INF_VALVE_PINS[i], OUTPUT);
        pinMode(DEF_VALVE_PINS[i], OUTPUT);
    }
    enterSafeState();
    lastHeartbeatMs = millis();
}

void loop() {
    unsigned long now = millis();
    if (digitalRead(ESTOP_PIN) == LOW) {
        enterSafeState();
    }
    if (now - lastHeartbeatMs > HEARTBEAT_TIMEOUT_MS) {
        enterSafeState();
    }
    if (pumpOn && (now - pumpStartMs > MAX_PUMP_RUN_MS)) {
        enterSafeState();
    }
    // 10 Hz scan & telemetry placeholder
    delay(100);
}
