# Agentic Autonomous Drone Mission Control

Sistema di pianificazione e controllo autonomo per UAV basato su **PX4 SITL**, **Gazebo Harmonic**, **MAVSDK**, **FastMCP** e agenti **LangGraph / Ollama**, protetto da un **Safety Controller deterministico** pre-esecuzione.

---

## Architettura del Sistema

1. **Mission Planner Agent (LangGraph + Ollama):** Traduce obiettivi in linguaggio naturale in una sequenza strutturata di waypoint e azioni.
2. **Tool Layer (FastMCP):** Espone le primitive di telemetria e navigazione tramite Model Context Protocol.
3. **Deterministic Safety Controller:** Intercetta ogni comando prima dell'invio a MAVSDK e verifica geofence, No-Fly Zone, collisioni con edifici, quota e batteria residua.
4. **Execution & Simulation (MAVSDK + PX4 SITL + Gazebo Harmonic):** Esegue la missione nel mondo 3D custom `industrial_site`.

---

## Struttura del Repository

```text
drone-mission-control/
├── config/
│   └── esempio.env              # Template delle variabili d'ambiente
├── results/                     # Log di missione e metriche di valutazione
├── sim/
│   └── industrial_site.sdf      # Mondo Gazebo custom (perimetro 70x70m, edifici, No-Fly Zone)
├── src/
│   ├── agents/                  # Grafi LangGraph e prompt di pianificazione
│   ├── mcp_server/              # Server FastMCP e tool MAVSDK
│   ├── safety/
│   │   └── controller.py        # Validatore deterministico pre-esecuzione
│   └── utils/
│       └── basic_flight_test.py # Script di test volo base MAVSDK
├── tests/                       # Unit test e scenari di test avversari
├── .gitignore
├── pyproject.toml
├── README.md
├── requirements-lock.txt
└── uv.lock

Setup del Progetto (uv)
Bash

git clone [https://github.com/](https://github.com/)<tuo-username>/drone-mission-control.git
cd drone-mission-control
uv sync
cp config/esempio.env .env

Avvio della Simulazione (Ubuntu 24.04)

    Terminale 1 — PX4 SITL + Server fisico Gazebo:
    Bash

    cd ~/Documenti/PX4-Autopilot
    HEADLESS=1 PX4_GZ_WORLD=industrial_site PX4_GZ_MODEL_POSE="0,0,0.2,0,0,0" \
    GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:~/Documenti/drone-mission-control/sim \
    make px4_sitl gz_x500

    Terminale 2 — Interfaccia grafica 3D Gazebo (OGRE 1):
    Bash

    gz sim -g --render-engine ogre

    Terminale 3 — Test di volo base MAVSDK:
    Bash

    cd ~/Documenti/drone-mission-control
    uv run python src/utils/basic_flight_test.py

