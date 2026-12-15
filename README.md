# NEUROSHIFT

### Predictive Intelligence for Hybrid Vehicle Energy Management

An experimental hybrid electric vehicle energy management
system integrating machine learning, Model Predictive
Control (MPC), vehicle simulation and embedded hardware.

Developed for ENERGYTHON 2026 at graVITas, VIT.

---


## Dashboard Preview

### NEUROSHIFT Command Center

![NEUROSHIFT Dashboard](docs/screenshots/dashboard-overview.png)

### Predictive Intelligence

Recorded wheel demand and 15-second forecast bounds
generated using constrained Ridge regression.

![Predictive MPC](docs/screenshots/predictive-mpc.png)

### Controller Performance Comparison

Comparison of Rule-Based EMS V2 and Predictive MPC V6
across 20 simulated driving cycles.

![Controller Comparison](docs/screenshots/controller-comparison.png)

> Screenshots represent recorded simulation playback,
> not real-world vehicle validation.

---

## Overview

NEUROSHIFT explores predictive energy management for
hybrid electric vehicles by forecasting future wheel-power
demand and using predictive control to improve power
tracking and battery state-of-charge management.

The project combines machine learning, mathematical
modelling, control systems and full-stack software
engineering in an integrated research prototype.

## System Architecture

```mermaid
flowchart TD
    A[Driving Cycle Data] --> B[Vehicle Simulation]
    B --> C[Feature Engineering]
    C --> D[Ridge Regression Predictor]
    D --> E[15-Second Power Forecast]
    E --> F[Predictive MPC Controller]
    F --> G[Hybrid Powertrain Simulation]
    G --> H[Engine Power]
    G --> I[Motor Power]
    G --> J[Battery SOC]
    G --> K[FastAPI Backend]
    K --> L[React Dashboard]
    K --> M[Hardware Interface]
```

## Core Features

- Multi-cycle vehicle and powertrain simulation
- Machine learning-based wheel-power forecasting
- Ridge Regression and Random Forest benchmarking
- 15-second multi-step prediction horizon
- Model Predictive Control for energy management
- Rule-based controller comparison
- Battery state-of-charge analysis
- Controller latency benchmarking
- React visualization dashboard
- FastAPI backend and hardware interface

## Machine Learning

The prediction pipeline uses seven input features:

- Vehicle speed
- Acceleration
- Current wheel-power demand
- Previous power demand
- Power demand change
- Speed change
- Battery state of charge

The final predictor metadata records 20 driving cycles,
with 16 allocated to training and four to testing.

The final prediction dataset contains 2,100 records.

### Multi-Cycle Prediction Benchmark

| Model | MAE (kW) | RMSE (kW) |
|---|---:|---:|
| Persistence Baseline | 19.88 | 32.01 |
| Random Forest | 13.57 | 21.91 |
| Ridge Regression | 13.21 | 20.90 |

Ridge Regression achieved approximately **33.6% lower
MAE** than the persistence baseline in this benchmark.

Ridge Regression was selected as the final predictor.

## Predictive Energy Management

The predictive MPC controller was developed to explore
power allocation and battery charge management in a
simulated hybrid powertrain.

### Controller Benchmark

| Metric | Rule-Based EMS V2 | Predictive MPC V6 |
|---|---:|---:|
| Mean Tracking Error | 0.1081 kW | 0.0453 kW |
| Peak Tracking Error | 28.38 kW | 1.00 kW |
| Final Battery SOC | 37.70% | 61.25% |
| Minimum Battery SOC | 34.54% | 56.99% |
| Charge-Balanced Fuel | 1.752 L | 1.765 L |

### Key Results

- 58.1% reduction in mean power tracking error
- 96.5% reduction in peak power tracking error
- Improved battery charge management in simulation
- Mean MPC decision time of approximately 11.35 ms

All results represent recorded simulation benchmarks,
not performance measurements from a real vehicle.

The predictive controller did not demonstrate reduced
charge-balanced fuel consumption in this benchmark.

## Experimental Visualizations

### Battery State of Charge

![SOC Comparison](results/v6_soc_comparison.png)

### Power Tracking

![Power Tracking](results/v6_power_tracking.png)

### Power Distribution

![Power Split](results/v6_power_split.png)

### Computational Latency

![Latency](results/v6_latency.png)

## Technology Stack

| Layer | Technologies |
|---|---|
| Machine Learning | Python, Scikit-learn, Joblib |
| Numerical Computing | NumPy, Pandas, SciPy |
| Control Systems | Model Predictive Control |
| Visualization | Matplotlib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | React, JavaScript, Vite |
| Embedded Prototype | ESP32 |
| Version Control | Git, GitHub |

## Repository Structure

```text
NEUROSHIFT/
├── backend/
├── dashboard/
│   └── frontend/
├── data/
├── ems/
├── prediction/
├── results/
├── simulation/
├── benchmark_energy.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Local Development

The original development environment used Python 3.14.7
and Node.js 24.20.0.

### Python Environment

From the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

### Frontend

```bash
cd dashboard/frontend
npm ci
npm run dev
```

### Backend

From the repository root, the proposed launch command is:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Clean-environment installation and startup verification
are pending for the initial public release.

## Model Artifacts

Serialized machine learning models are intentionally
excluded from Git version control.

Relevant training scripts include:

- prediction/train_final_predictor.py
- prediction/train_final_rf.py
- prediction/constrained_ridge.py

The model regeneration workflow will be verified and
documented before the stable public release.

## Limitations

- Current performance results are simulation-based.
- Real-world vehicle validation has not been conducted.
- Fuel efficiency improvements have not been established.
- Hardware firmware is not yet included in this repository.
- Production deployment and automated testing remain pending.

## Development Roadmap

- [ ] Reproducible model training pipeline
- [ ] Improved forecasting algorithms
- [ ] Enhanced MPC optimization
- [ ] Automated unit and integration testing
- [ ] Improved simulation fidelity
- [ ] Modular backend architecture
- [ ] Hardware firmware documentation
- [ ] Continuous integration pipeline
- [ ] Public demonstration deployment

## Project Background

Developed and demonstrated at ENERGYTHON 2026,
graVITas, VIT, by a five-member student team.

**Team Lead and Primary Developer:** Sarath Srinivaas B

Contributor credits will be finalized before public release.

## Project Status

Experimental engineering prototype under active development.


---

## V6.1 - Interactive Controller Comparison

The dashboard now supports switching between two recorded
controller benchmark datasets:

- Predictive MPC V6
- Rule-Based EMS V2

Each dataset contains 2,400 simulation samples across
20 driving cycles.

### Interactive Features

- Controller selection
- Start, pause and reset simulation playback
- Dynamic powertrain telemetry
- Battery state-of-charge visualization
- Software ECU monitoring
- Controller performance comparison
- MPC optimization telemetry

### Benchmark Comparison

| Metric | Rule-Based V2 | Predictive MPC V6 |
|---|---:|---:|
| Mean tracking error | 0.1081 kW | 0.0453 kW |
| Peak tracking error | 28.3845 kW | 0.9997 kW |
| Final battery SOC | 37.70% | 61.25% |
| Minimum battery SOC | 34.54% | 56.99% |
| Charge-balanced fuel | 1.7521 L | 1.7646 L |

The dashboard replays recorded simulation results.
It does not execute real-time vehicle control or claim
real-world vehicle validation.

### Local Security

- Localhost-only development servers
- Same-origin Vite API proxy
- Trusted-host validation
- Browser origin validation
- Control-request protection
- Software-only ECU interface
- Sensitive files excluded from version control

These protections are intended for local development
and are not a substitute for production authentication.

