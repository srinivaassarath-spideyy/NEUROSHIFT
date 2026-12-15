import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API_URL = "/api/status";

const fallbackStats = {
  speed: 0, demand: 0, soc: 0, ice: 0, motor: 0, regen: 0,
  predictedPeak: null, predictedMin: null, targetSoc: 60, tracking: 0,
  predictionLatency: null, decisionLatency: null, minimumSoc: null,
  mode: "UNKNOWN",
};
const fmt = (value, digits = 2, unit = "") =>
  value == null || !Number.isFinite(Number(value)) ? "N/A" : `${Number(value).toFixed(digits)}${unit}`;

function App() {
  const [controller, setController] = useState("mpc");
  const predictive = controller === "mpc";
  const [benchmarks, setBenchmarks] = useState(null);
  const [history, setHistory] = useState([]);
  const [totalCycles, setTotalCycles] = useState(20);
  const [simulationComplete, setSimulationComplete] = useState(false);
  const busy = useRef(false);
  const revision = useRef(0);
  const [stats, setStats] = useState(fallbackStats);
  const [hardware, setHardware] = useState({
    device: "ESP32-ECU-MOCK",
    online: false,
    type: "SOFTWARE_MOCK",
    ice: false,
    motor: false,
    regen: false,
    fallback: false,
    mode: "UNKNOWN",
    source: "NEUROSHIFT",
    last_command_timestamp: null,
  });
  const [apiOnline, setApiOnline] = useState(false);
  const [lastUpdated, setLastUpdated] = useState(null);
  const [simulationRunning, setSimulationRunning] = useState(false);
  const [simulationProgress, setSimulationProgress] = useState(0);
  const [simulationCycle, setSimulationCycle] = useState(1);
  const [simulationTime, setSimulationTime] = useState(0);
  const [simulationAction, setSimulationAction] = useState("");
  const [controlError, setControlError] = useState("");

  const energyFlow = useMemo(() => {
    if (stats.demand < -0.05 || stats.regen > 0.05) {
      return {
        state: "REGENERATIVE",
        direction: "reverse",
        ice: false,
        motor: false,
        regen: true,
        battery: true,
        description:
          "Braking energy is being recovered into the battery.",
      };
    }

    if (stats.motor > 0.05 && stats.ice > 0.05) {
      return {
        state: "HYBRID PROPULSION",
        direction: "forward",
        ice: true,
        motor: true,
        regen: false,
        battery: true,
        description:
          "ICE and electric motor are jointly supplying wheel demand.",
      };
    }

    if (stats.motor > 0.05) {
      return {
        state: "ELECTRIC ASSIST",
        direction: "forward",
        ice: false,
        motor: true,
        regen: false,
        battery: true,
        description:
          "Battery-powered motor assistance is supplying the drivetrain.",
      };
    }

    if (stats.ice > 0.05) {
      return {
        state: "ICE PROPULSION",
        direction: "forward",
        ice: true,
        motor: false,
        regen: false,
        battery: false,
        description:
          "Internal combustion engine is supplying the drivetrain.",
      };
    }

    return {
      state: "IDLE",
      direction: "none",
      ice: false,
      motor: false,
      regen: false,
      battery: false,
      description: "Powertrain is currently idle.",
    };
  }, [stats]);


  function applyTelemetry(data) {
    if (data.controller !== "mpc" && data.controller !== "baseline") {
      throw new Error("Start the updated NEUROSHIFT v6.1 backend");
    }
    setController(data.controller);
    setStats({
      speed: Number(data.vehicle_speed_kmh), demand: Number(data.wheel_demand_kw),
      soc: Number(data.battery_soc_percent), ice: Number(data.ice_power_kw),
      motor: Number(data.motor_power_kw), regen: Number(data.regen_power_kw),
      predictedPeak: data.predicted_peak_kw, predictedMin: data.predicted_min_kw,
      targetSoc: Number(data.target_soc_percent), tracking: Number(data.tracking_error_kw),
      predictionLatency: data.prediction_latency_ms, decisionLatency: data.decision_latency_ms,
      minimumSoc: data.minimum_simulated_soc_percent, mode: data.mode,
      segments: [data.segment_1_fraction, data.segment_2_fraction, data.segment_3_fraction],
      projectedSoc: data.projected_terminal_soc_percent,
      horizonFuel: data.horizon_fuel_l, optimizationCost: data.optimization_cost,
    });
    setHistory(data.history ?? []);
    setBenchmarks(data.benchmarks ?? null);
    setSimulationRunning(Boolean(data.running));
    setSimulationComplete(Boolean(data.simulation_complete));
    setSimulationProgress(Number(data.progress_percent ?? 0));
    setSimulationCycle(Number(data.cycle ?? 1));
    setTotalCycles(Number(data.total_cycles ?? 20));
    setSimulationTime(Number(data.time_s ?? 0));
    if (data.hardware) setHardware(data.hardware);
    setApiOnline(true);
    setLastUpdated(new Date());
  }

  useEffect(() => {
    let mounted = true;
    let timer;
    const abort = new AbortController();
    async function poll() {
      const ticket = revision.current;
      try {
        if (busy.current) return;
        const response = await fetch(API_URL, { signal: abort.signal, cache: "no-store" });
        if (!response.ok) throw new Error(`API returned ${response.status}`);
        const data = await response.json();
        if (mounted && !busy.current && ticket === revision.current) applyTelemetry(data);
      } catch (error) {
        if (mounted && !busy.current && ticket === revision.current) {
          setApiOnline(false);
          setHardware(previous => ({ ...previous, online: false }));
          console.error("NEUROSHIFT API connection failed:", error);
        }
      } finally {
        if (mounted) timer = setTimeout(poll, 1000);
      }
    }
    poll();
    return () => { mounted = false; clearTimeout(timer); abort.abort(); };
  }, []);

  const powerAllocation = useMemo(() => {
    const demand = Number(stats.demand) || 0;
    const ice = Math.max(0, Number(stats.ice) || 0);
    const motor = Math.max(0, Number(stats.motor) || 0);
    const regen = Math.max(0, Number(stats.regen) || 0);

    const propulsionTotal = ice + motor;

    if (demand > 0.05 && propulsionTotal > 0.01) {
      return {
        ice: Math.min(100, (ice / propulsionTotal) * 100),
        motor: Math.min(100, (motor / propulsionTotal) * 100),
        regen: 0,
      };
    }

    if (demand < -0.05 && regen > 0.01) {
      return {
        ice: 0,
        motor: 0,
        regen: 100,
      };
    }

    return {
      ice: 0,
      motor: 0,
      regen: 0,
    };
  }, [stats]);

  const sendSimulationCommand = async (command, selected) => {
    if (!apiOnline || busy.current) return;
    busy.current = true;
    revision.current += 1;
    setControlError("");
    setSimulationAction(command === "controller" ? "SWITCHING CONTROLLER" : command.toUpperCase());
    try {
      const response = await fetch(`/api/control/${command}`, {
        method: "POST",
        headers: { "X-Neuroshift-Local": "1", ...(selected ? { "Content-Type": "application/json" } : {}) },
        ...(selected ? { body: JSON.stringify({ controller: selected }) } : {}),
      });
      if (!response.ok) throw new Error(`Control request failed: ${response.status}`);
      applyTelemetry(await response.json());
    } catch (error) {
      console.error("NEUROSHIFT control failed:", error);
      setControlError("Control request failed. Check the local API.");
    } finally {
      busy.current = false;
      setSimulationAction("");
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <div className="brand-row">
            <div className="brand-mark">N</div>

            <div>
              <h1 className="brand-name">NEUROSHIFT</h1>
              <p className="brand-subtitle">
                Predictive Hybrid Energy Management
              </p>
            </div>
          </div>
        </div>

        <div className="system-status">
          <span
            className={`status-dot ${
              apiOnline ? "online" : "offline"
            }`}
          />

          {apiOnline
            ? "SYSTEM ONLINE"
            : "API DISCONNECTED"}
        </div>
      </header>

      <main className="dashboard">
        <section className="hero">
          <div>
            <span className="eyebrow">
              AUTOMOTIVE ENERGY COMMAND CENTER
            </span>

            <h2>Predict before you react.</h2>

            <p>
              NEUROSHIFT forecasts upcoming power demand
              and proactively coordinates ICE, electric
              motor and regenerative braking.
            </p>
          </div>

          <div className="mode-control">
            <span className="mode-label">ACTIVE CONTROLLER</span>
            <div className="mode-switch">
              <button className={predictive ? "active" : ""} aria-pressed={predictive}
                disabled={!apiOnline || Boolean(simulationAction)}
                onClick={() => sendSimulationCommand("controller", "mpc")}>PREDICTIVE MPC</button>
              <button className={!predictive ? "active baseline" : ""} aria-pressed={!predictive}
                disabled={!apiOnline || Boolean(simulationAction)}
                onClick={() => sendSimulationCommand("controller", "baseline")}>RULE BASED</button>
            </div>
            <small>Recorded simulation · switching resets playback</small>
          </div>
        </section>

        <section className="simulation-control panel">
          <div className="simulation-control-header">
            <div>
              <span className="eyebrow">
                SIMULATION CONTROL
              </span>
              <h3>{predictive ? "V6 Predictive MPC Playback" : "V2 Rule-Based EMS Playback"}</h3>
            </div>

            <div className="simulation-status">
              <span
                className={`status-dot ${
                  simulationRunning ? "online" : "offline"
                }`}
              />
              <span>
                {simulationComplete ? "COMPLETE" : simulationRunning ? "RUNNING" : "PAUSED"}
              </span>
            </div>
          </div>

          <div className="simulation-control-body">
            <div className="simulation-info">
              <div>
                <span>CYCLE</span>
                <strong>
                  {String(simulationCycle).padStart(2, "0")} / {totalCycles}
                </strong>
              </div>

              <div>
                <span>SIMULATION TIME</span>
                <strong>
                  {simulationTime.toFixed(0)} s
                </strong>
              </div>

              <div>
                <span>PROGRESS</span>
                <strong>
                  {simulationProgress.toFixed(1)}%
                </strong>
              </div>
            </div>

            <div className="simulation-actions">
              <button
                className="simulation-button start"
                onClick={() =>
                  sendSimulationCommand("start")
                }
                disabled={!apiOnline || Boolean(simulationAction) || simulationRunning}
              >
                ▶ START
              </button>

              <button
                className="simulation-button pause"
                onClick={() =>
                  sendSimulationCommand("pause")
                }
                disabled={!apiOnline || Boolean(simulationAction) || !simulationRunning}
              >
                ⏸ PAUSE
              </button>

              <button
                className="simulation-button reset"
                onClick={() =>
                  sendSimulationCommand("reset")
                }
                disabled={!apiOnline || Boolean(simulationAction)}
              >
                ↻ RESET
              </button>
            </div>
          </div>

          <div className="simulation-progress">
            <div
              className="simulation-progress-bar"
              style={{
                width: `${Math.min(
                  100,
                  Math.max(0, simulationProgress)
                )}%`,
              }}
            />
          </div>

          {simulationAction && (
            <div className="simulation-command">
              EXECUTING {simulationAction}...
            </div>
          )}
          {controlError && (
            <p className="control-error" role="alert">{controlError}</p>
          )}
        </section>

        <section className="metric-grid">
          <MetricCard
            label="VEHICLE SPEED"
            value={stats.speed.toFixed(1)}
            unit="km/h"
          />

          <MetricCard
            label="CURRENT DEMAND"
            value={stats.demand.toFixed(1)}
            unit="kW"
          />

          <MetricCard
            label="BATTERY SOC"
            value={stats.soc.toFixed(2)}
            unit="%"
          />

          <MetricCard
            label={predictive ? "PREDICTED PEAK" : "CONTROLLER DECISION"}
            value={predictive ? fmt(stats.predictedPeak, 1) : fmt(stats.decisionLatency, 4)}
            unit={predictive ? "kW" : "ms"}
          />
        </section>

        <PlaybackChart history={history} predictive={predictive} online={apiOnline} stats={stats} />

        <section className="power-grid">
          <PowerCard
            title="ICE POWER"
            value={stats.ice.toFixed(2)}
            unit="kW"
            subtitle="Internal combustion engine"
          />

          <PowerCard
            title="MOTOR ASSIST"
            value={stats.motor.toFixed(2)}
            unit="kW"
            subtitle="Electric propulsion"
          />

          <PowerCard
            title="REGENERATION"
            value={stats.regen.toFixed(2)}
            unit="kW"
            subtitle="Energy recovery"
          />
        </section>

        <section
  className={`panel digital-twin twin-flow-${energyFlow.direction}`}
>
          <div className="panel-heading">
            <div>
              <span className="eyebrow">
                DIGITAL TWIN
              </span>
              <h3>Hybrid Powertrain State</h3>
            </div>

            <span className="live-badge">
              {apiOnline ? "BENCHMARK REPLAY STATE" : "OFFLINE"}
            </span>
          </div>

          <div className="twin-live-metrics">
            <div>
              <span>WHEEL DEMAND</span>
              <strong>
                {Math.abs(Number(stats.demand)).toFixed(2)}
                <small> kW</small>
              </strong>
            </div>

            <div>
              <span>ICE OUTPUT</span>
              <strong>
                {Number(stats.ice).toFixed(2)}
                <small> kW</small>
              </strong>
            </div>

            <div>
              <span>MOTOR OUTPUT</span>
              <strong>
                {Number(stats.motor).toFixed(2)}
                <small> kW</small>
              </strong>
            </div>

            <div>
              <span>BATTERY SoC</span>
              <strong>
                {Number(stats.soc).toFixed(2)}
                <small>%</small>
              </strong>
            </div>
          </div>

          <div className={`twin-energy-indicator ${energyFlow.direction}`}>
            <span className="flow-track">
              <i />
              <i />
              <i />
              <i />
              <i />
            </span>

            <strong>{energyFlow.state}</strong>

            <span className="flow-track reverse-track">
              <i />
              <i />
              <i />
            </span>
          </div>

          <div className="twin-layout">

            <TwinNode
              label="ICE"
              value={stats.ice}
              unit="kW"
              detail="100 kW maximum"
              active={energyFlow.ice}
            />

            <TwinArrow
              active={energyFlow.ice}
              direction="right"
            />

            <TwinNode
              label="POWER BUS"
              value={Math.max(
                0,
                stats.ice + stats.motor
              )}
              unit="kW"
              detail="Drivetrain supply"
              active={
                energyFlow.ice ||
                energyFlow.motor
              }
            />

            <TwinArrow
              active={
                energyFlow.ice ||
                energyFlow.motor
              }
              direction="right"
            />

            <TwinNode
              label="WHEELS"
              value={Math.abs(stats.demand)}
              unit="kW"
              detail={
                stats.demand < -0.05
                  ? "Braking demand"
                  : "Traction demand"
              }
              active={Math.abs(stats.demand) > 0.05}
              reverse={stats.demand < -0.05}
            />

          </div>

          <div className="twin-lower">

            <div className="twin-energy-path">
              <div className="twin-vertical-line" />

              <TwinNode
                label="ELECTRIC MOTOR"
                value={stats.motor}
                unit="kW"
                detail="45 kW maximum"
                active={energyFlow.motor}
              />

              <TwinNode
                label="BATTERY"
                value={stats.soc}
                unit="%"
                detail="1.3 kWh usable"
                active={energyFlow.battery}
              />
            </div>

            <div className="twin-state">

              <div className="twin-state-row">
                <span>ENERGY FLOW</span>
                <strong>
                  {energyFlow.state}
                </strong>
              </div>

              <div className="twin-state-row">
                <span>BATTERY SOC</span>
                <strong>
                  {stats.soc.toFixed(2)}%
                </strong>
              </div>

              <div className="twin-state-row">
                <span>REGENERATION</span>
                <strong>
                  {stats.regen.toFixed(2)} kW
                </strong>
              </div>

              <div className="twin-state-row">
                <span>SoC REFERENCE</span>
                <strong>
                  {stats.targetSoc.toFixed(0)}%
                </strong>
              </div>

            </div>

          </div>

          <div className="twin-caption">
            Powertrain visualization derived from the selected recorded benchmark. This represents the software
            vehicle twin, not a physical vehicle powertrain.
          </div>
        </section>

        <section className="bottom-grid">
          <div className="panel decision-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">
                  CONTROLLER DECISION
                </span>
                <h3>Controller Decision</h3>
              </div>

              <span className="decision-chip">
                {apiOnline ? (predictive ? "MPC REPLAY" : "RULE BASED") : "OFFLINE"}
              </span>
            </div>

            <div className="decision-main">
              <div>
                <span>CURRENT DEMAND</span>
                <strong>
                  {stats.demand.toFixed(1)} kW
                </strong>
              </div>

              <div>
                <span>{predictive ? "PREDICTED PEAK" : "OPERATING MODE"}</span>
                <strong>{predictive ? fmt(stats.predictedPeak, 1, " kW") : stats.mode}</strong>
              </div>

              <div>
                <span>SoC REFERENCE</span>
                <strong>
                  {stats.targetSoc.toFixed(0)}%
                </strong>
              </div>
            </div>

            <div className="allocation-title">
              POWER ALLOCATION
            </div>

            <div className="allocation-bars">

              <div className="allocation-row">
                <div className="allocation-label">
                  <span>ICE</span>
                  <strong>
                    {powerAllocation.ice.toFixed(0)}%
                  </strong>
                </div>

                <div className="allocation-track">
                  <div
                    className="allocation-fill"
                    style={{
                      width: `${powerAllocation.ice}%`,
                    }}
                  />
                </div>
              </div>

              <div className="allocation-row">
                <div className="allocation-label">
                  <span>ELECTRIC MOTOR</span>
                  <strong>
                    {powerAllocation.motor.toFixed(0)}%
                  </strong>
                </div>

                <div className="allocation-track">
                  <div
                    className="allocation-fill"
                    style={{
                      width: `${powerAllocation.motor}%`,
                    }}
                  />
                </div>
              </div>

              <div className="allocation-row">
                <div className="allocation-label">
                  <span>REGENERATIVE</span>
                  <strong>
                    {powerAllocation.regen.toFixed(0)}%
                  </strong>
                </div>

                <div className="allocation-track">
                  <div
                    className="allocation-fill"
                    style={{
                      width: `${powerAllocation.regen}%`,
                    }}
                  />
                </div>
              </div>

            </div>

            <div className="decision-message">
              <span className="decision-icon">
                ↗
              </span>

              <div>
                <strong>
                  {stats.demand < -0.05 ? "Regenerative braking active" : predictive ? "Predictive controller replay" : "Rule-based controller replay"}
                </strong>

                <p>
                  {stats.demand < -0.05
                    ? "Recorded braking demand and energy recovery."
                    : predictive ? "Playback of recorded predictive control decisions." : "Playback of decisions made by the conventional rule-based controller; no future-demand forecast is used."}
                </p>
              </div>
            </div>
          </div>

          <div className="mpc-explain-section">
            {predictive ? <MPCExplainability stats={stats} /> : <BaselineExplainability stats={stats} />}
          </div>

          <div className="ecu-section">
            <ECUCommandPanel hardware={hardware} />
          </div>

          <div className="panel performance-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">
                  SYSTEM PERFORMANCE
                </span>

                <h3>Controller Telemetry</h3>
              </div>
            </div>

            <PerformanceRow
              label="Current tracking error"
              value={`${stats.tracking.toFixed(
                4
              )} kW`}
            />

            <PerformanceRow
              label="Prediction latency"
              value={fmt(stats.predictionLatency, 2, " ms")}
            />

            <PerformanceRow
              label="Controller decision latency"
              value={fmt(stats.decisionLatency, predictive ? 2 : 6, " ms")}
            />

            <PerformanceRow
              label="Minimum simulated SoC"
              value={fmt(stats.minimumSoc, 2, "%")}
            />

            <PerformanceRow
              label="API telemetry"
              value={
                apiOnline ? "CONNECTED" : "OFFLINE"
              }
            />
          </div>
        </section>

        <ControllerComparison benchmarks={benchmarks} controller={controller} />
      </main>

      <footer className="app-footer">
        <span>NEUROSHIFT v6.1</span>

        <span>
          Simulation + ECU Demonstrator Platform
        </span>

        <span>
          {lastUpdated
            ? `Telemetry ${lastUpdated.toLocaleTimeString()}`
            : "Development Benchmark"}
        </span>
      </footer>
    </div>
  );
}

function TwinNode({
  label,
  value,
  unit,
  detail,
  active = false,
  reverse = false,
}) {
  return (
    <div
      className={`twin-node ${
        active ? "active" : ""
      } ${reverse ? "reverse" : ""}`}
    >
      <span className="twin-node-label">
        {label}
      </span>

      <strong>
        {Number(value).toFixed(2)}
        <small>{unit}</small>
      </strong>

      <span className="twin-node-detail">
        {detail}
      </span>
    </div>
  );
}

function TwinArrow({
  active = false,
  direction = "right",
}) {
  return (
    <div
      className={`twin-arrow ${
        active ? "active" : ""
      } ${direction}`}
    >
      <span />
      <strong>
        {direction === "right" ? "→" : "←"}
      </strong>
    </div>
  );
}


function ECUState({ label, active, icon }) {
  return (
    <div className={`ecu-state ${active ? "ecu-active" : "ecu-standby"}`}>
      <div className="ecu-icon">{icon}</div>
      <div className="ecu-state-copy">
        <strong>{label}</strong>
        <span>{active ? "ACTIVE" : "STANDBY"}</span>
      </div>
      <div className="ecu-indicator" />
    </div>
  );
}

function MPCExplainability({ stats }) {
  return (
    <div className="panel mpc-explainability">
      <div className="panel-header"><div><div className="panel-kicker">DECISION INTELLIGENCE</div><h2>MPC DECISION ENGINE</h2></div><div className="mpc-status">RECORDED</div></div>
      <div className="mpc-explain-grid">
        <div><span>OPERATING MODE</span><strong className="mode-value">{stats.mode}</strong></div>
        <div><span>PROJECTED TERMINAL SoC</span><strong>{fmt(stats.projectedSoc, 2, "%")}</strong></div>
        <div><span>HORIZON FUEL</span><strong>{fmt(stats.horizonFuel, 5, " L")}</strong></div>
        <div><span>OPTIMIZATION COST</span><strong>{fmt(stats.optimizationCost, 4)}</strong></div>
      </div>
      <div className="mpc-search"><div className="mpc-search-title"><span>RECORDED MPC SEGMENT FRACTIONS</span></div>
        <div className="mpc-decision-summary">{(stats.segments ?? [null,null,null]).map((value, i) => <div key={i}><span>SEGMENT {i+1}</span><strong>{fmt(value, 3)}</strong></div>)}</div>
      </div>
      <p className="forecast-note">Recorded optimization telemetry from the V6 benchmark, not a new online optimization.</p>
    </div>
  );
}

function BaselineExplainability({ stats }) {
  return <div className="panel mpc-explainability">
    <div className="panel-header"><div><div className="panel-kicker">CONVENTIONAL CONTROLLER</div><h2>RULE-BASED EMS V2</h2></div><div className="mpc-status baseline">RECORDED</div></div>
    <div className="mpc-explain-grid">
      <div><span>OPERATING MODE</span><strong className="mode-value">{stats.mode}</strong></div>
      <div><span>DECISION LATENCY</span><strong>{fmt(stats.decisionLatency, 6, " ms")}</strong></div>
      <div><span>CURRENT DEMAND</span><strong>{fmt(stats.demand, 2, " kW")}</strong></div>
      <div><span>BATTERY SoC</span><strong>{fmt(stats.soc, 2, "%")}</strong></div>
    </div>
    <p className="forecast-note">No prediction stage or receding-horizon optimization in this baseline. Its recorded decisions are replayed directly.</p>
  </div>;
}

function PlaybackChart({ history, predictive, online, stats }) {
  const keys = predictive ? ["demand_kw", "predicted_peak_kw", "predicted_min_kw"] : ["demand_kw"];
  const colors = ["#35d8ff", "#ffc971", "#a4a8ff"];
  const labels = ["Wheel demand", "Forecast maximum", "Forecast minimum"];
  const values = history.flatMap(row => keys.map(key => ({ value: row[key] }))).filter(point => Number.isFinite(point.value));
  const bounds = getChartBounds(values);
  const x = sample => (15 - sample.seconds_ago) / 15 * 1000;
  return <section className="panel prediction-panel">
    <div className="panel-heading"><div><span className="eyebrow">{predictive ? "AI FORECAST EVIDENCE" : "RECORDED POWER DEMAND"}</span><h3>{predictive ? "Wheel Demand & 15-Second Forecast Bounds" : "Wheel Demand History"}</h3></div><span className="live-badge">{online ? "BENCHMARK PLAYBACK" : "OFFLINE"}</span></div>
    <div className="playback-legend">{keys.map((key,i) => <span key={key}><i style={{background:colors[i]}} />{labels[i]}</span>)}</div>
    <div className="chart">
      <div className="chart-grid">{getChartScale(bounds).map(value => <span key={value}>{value} kW</span>)}</div>
      <svg className="prediction-svg" viewBox="0 0 1000 300" preserveAspectRatio="none" role="img" aria-label="Recorded power demand and available forecast bounds over recent playback samples">
        <line className="chart-zero-line" x1="0" x2="1000" y1={chartY(0,bounds)} y2={chartY(0,bounds)} />
        {keys.map((key,i) => {
          const points = history.filter(row => Number.isFinite(row[key]));
          const d = points.map((row,j) => `${j ? "L" : "M"} ${x(row)} ${chartY(row[key],bounds)}`).join(" ");
          const last = points.at(-1);
          return <g key={key}><path d={d} fill="none" stroke={colors[i]} strokeWidth="2" vectorEffect="non-scaling-stroke" strokeDasharray={i ? "6 4" : undefined}/>{last && <circle cx={x(last)} cy={chartY(last[key],bounds)} r="3" fill={colors[i]} />}</g>;
        })}
      </svg>
      <div className="x-axis">{[-15,-12,-9,-6,-3,0].map(v => <span key={v}>{v === 0 ? "NOW" : `${v}s`}</span>)}</div>
      {history.length < 2 && <span className="chart-empty">Start playback to populate the history</span>}
    </div>
    <p className="forecast-note">{predictive ? "Each forecast bound is the recorded minimum or maximum for the next 15 seconds at that sample. Individual horizon points were not saved; no interpolated prediction is shown." : "Actual recorded wheel demand across the latest 16 playback samples. No AI forecast exists for the rule-based controller."}</p>
    <div className="forecast-footer">
      <div><span>FORECAST HORIZON</span><strong>{predictive ? "15 seconds" : "Not applicable"}</strong></div>
      <div><span>MODEL</span><strong>{predictive ? "Constrained Ridge" : "Rule-based EMS"}</strong></div>
      <div><span>RECORDED PREDICTION LATENCY</span><strong>{fmt(stats.predictionLatency, 2, " ms")}</strong></div>
      <div><span>RECORDED PREDICTION RANGE</span><strong>{predictive && stats.predictedMin != null && stats.predictedPeak != null ? `${fmt(stats.predictedMin,1)} to ${fmt(stats.predictedPeak,1)} kW` : "N/A"}</strong></div>
    </div>
  </section>;
}

function ControllerComparison({ benchmarks, controller }) {
  const rows = [
    ["Mean tracking error", "mean_tracking_error_kw", 4, " kW"],
    ["Peak tracking error", "maximum_tracking_error_kw", 4, " kW"],
    ["Final battery SoC", "final_soc_percent", 2, "%"],
    ["Minimum battery SoC", "minimum_soc_percent", 2, "%"],
    ["Charge-balanced fuel", "charge_balanced_fuel_l", 4, " L"],
    ["Mean prediction latency", "mean_prediction_time_ms", 4, " ms"],
    ["Mean decision latency", "mean_mpc_decision_time_ms", 6, " ms"],
  ];
  return <section className="panel comparison-panel">
    <div className="panel-heading"><div><span className="eyebrow">20-CYCLE BENCHMARK</span><h3>Controller Performance Comparison</h3></div><span className="live-badge">RECORDED RESULTS</span></div>
    {benchmarks ? <div className="comparison-table-wrap"><table className="comparison-table"><thead><tr><th scope="col">Metric</th><th scope="col" className={controller === "baseline" ? "selected-controller" : ""}>Rule-Based EMS V2</th><th scope="col" className={controller === "mpc" ? "selected-controller" : ""}>Predictive MPC V6</th></tr></thead><tbody>{rows.map(([label,key,digits,unit]) => <tr key={key}><th scope="row">{label}</th>{["baseline","mpc"].map(mode => <td key={mode} className={controller === mode ? "selected-controller" : ""}>{fmt(benchmarks[mode]?.[key],digits,unit)}</td>)}</tr>)}</tbody></table></div> : <p className="forecast-note">Benchmark summary unavailable until the local API connects.</p>}
    <p className="forecast-note">Simulation only. MPC improved power tracking and battery SoC in this benchmark; the rule-based controller used slightly less charge-balanced fuel and had lower decision latency.</p>
  </section>;
}

function ECUCommandPanel({ hardware }) {
  const online = Boolean(hardware?.online);

  return (
    <div className="panel ecu-panel">
      <div className="panel-header">
        <div>
          <div className="panel-kicker">ECU COMMAND INTERFACE</div>
          <h2>SOFTWARE ECU STATUS</h2>
        </div>

        <div className={`ecu-online-badge ${online ? "online" : "offline"}`}>
          <span />
          {online ? "ONLINE" : "OFFLINE"}
        </div>
      </div>

      <div className="ecu-device">
        <div>
          <span className="ecu-device-label">DEVICE</span>
          <strong>{hardware?.device || "ESP32-ECU-MOCK"}</strong>
        </div>

        <div>
          <span className="ecu-device-label">TYPE</span>
          <strong>{hardware?.type || "SOFTWARE_MOCK"}</strong>
        </div>
      </div>

      <div className="ecu-states">
        <ECUState label="ICE" active={Boolean(hardware?.ice)} icon="🔥" />
        <ECUState label="MOTOR" active={Boolean(hardware?.motor)} icon="⚡" />
        <ECUState label="REGEN" active={Boolean(hardware?.regen)} icon="↻" />
        <ECUState
          label="FALLBACK"
          active={Boolean(hardware?.fallback)}
          icon="!"
        />
      </div>

      <div className="ecu-command-details">
        <div>
          <span>ACTIVE MODE</span>
          <strong>{hardware?.mode || "UNKNOWN"}</strong>
        </div>

        <div>
          <span>COMMAND SOURCE</span>
          <strong>{hardware?.source || "NEUROSHIFT"}</strong>
        </div>
      </div>

      <div className="ecu-disclaimer">
        Software ECU interface for the NEUROSHIFT demonstrator. Physical ESP32
        actuation will be connected separately.
      </div>
    </div>
  );
}

function MetricCard({
  label,
  value,
  unit,
}) {
  return (
    <div className="metric-card">
      <span className="metric-label">{label}</span>
      <div className="metric-value">
        <strong>{value}</strong>
        <small>{unit}</small>
      </div>
      <span className="metric-accent" aria-hidden="true" />
    </div>
  );
}

function PowerCard({
  title,
  value,
  unit,
  subtitle,
}) {
  return (
    <div className="power-card panel">
      <span className="eyebrow">
        {title}
      </span>

      <div className="power-value">
        <strong>{value}</strong>

        <span>{unit}</span>
      </div>

      <p>{subtitle}</p>
    </div>
  );
}

function PerformanceRow({
  label,
  value,
}) {
  return (
    <div className="performance-row">
      <span>{label}</span>

      <strong>{value}</strong>
    </div>
  );
}

function getChartBounds(data) {
  // Stable default range; expand only if the replay exceeds it.
  const values = data.map((point) => point.value).filter(Number.isFinite);
  return {
    min: Math.min(-60, Math.floor(Math.min(0, ...values) / 20) * 20),
    max: Math.max(100, Math.ceil(Math.max(0, ...values) / 20) * 20),
  };
}

function getChartScale({ min, max }) {
  return Array.from({ length: 5 }, (_, i) =>
    Number((max - ((max - min) * i) / 4).toFixed(1))
  );
}

function chartY(value, { min, max }) {
  return 300 * (1 - (value - min) / (max - min));
}

export default App;
