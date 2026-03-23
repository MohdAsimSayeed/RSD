# main.py

import numpy as np

# Dynamics
from dynamics.disaster_model import DisasterModel
from dynamics.uav_dynamics import UAVDynamics
from dynamics.measurement_model import MeasurementModel

# Control
from control.cost_function import CostFunction
from control.riccati_solver import RiccatiSolver
from control.controller import Controller

# Mean-field
from mean_field.covariance_update import MeanFieldCovariance
from mean_field.mean_field_update import MeanField

# Distributed
from distributed.communication_graph import CommunicationGraph
from distributed.consensus import Consensus

# Baselines
from baselines.adam_ga import AdamGABaseline
from baselines.javed_clustering import JavedClusteringBaseline
from baselines.alawad_swarm import AlawadSwarmBaseline

# Simulation
from simulation.simulator import Simulator

# Evaluation
from evaluation.metrics import Metrics
from evaluation.summary_table import SummaryTable

# Visualization
from visualization.plot_coverage import PlotCoverage
from visualization.plot_energy import PlotEnergy
from visualization.plot_path_length import PlotPathLength
from visualization.plot_connectivity import PlotConnectivity
from visualization.plot_robustness import PlotRobustness
from visualization.plot_radar import PlotRadar
from visualization.plot_improvement import PlotImprovement


def main():

    # -----------------------------
    # CONFIGURATION
    # -----------------------------
    config = {
        "T": 50,
        "num_uavs": 10,
        "state_dim": 1,
        "grid_size": 50,
        "E0": 100.0
    }

    # System matrices (example)
    A = np.eye(1)
    B = np.eye(1)
    Q = np.eye(1)
    R = np.eye(1)
    W = 0.1 * np.eye(1)

    theta = 0.5

    # -----------------------------
    # INITIALIZE MODULES
    # -----------------------------
    disaster_model = DisasterModel(A, W)
    uav_dynamics = UAVDynamics(A, B, W, alpha=0.1, beta=0.01, E_min=0.0)
    measurement_model = MeasurementModel(R)

    cost_function = CostFunction(
        {"lambda1":1, "lambda2":1, "lambda3":1, "lambda4":1},
        theta
    )

    riccati_solver = RiccatiSolver(A, B, Q, R, W, theta, config["T"])
    controller = Controller()

    mean_field_cov = MeanFieldCovariance(A, B, W)
    mean_field = MeanField(Q, R)

    graph = CommunicationGraph(communication_radius=2.0)
    consensus = Consensus(gamma=0.1)

    # Baselines
    adam = AdamGABaseline()
    javed = JavedClusteringBaseline()
    alawad = AlawadSwarmBaseline()

    config["adam"] = adam
    config["javed"] = javed
    config["alawad"] = alawad

    simulator = Simulator(
        disaster_model,
        uav_dynamics,
        measurement_model,
        controller,
        riccati_solver,
        mean_field_cov,
        consensus,
        graph,
        cost_function,
        config
    )

    metrics = Metrics(config["grid_size"])
    summary = SummaryTable()

    # -----------------------------
    # RUN ALL METHODS
    # -----------------------------
    methods = ["proposed", "adam", "javed", "alawad"]

    results_history = {}
    results_metrics = {}

    for method in methods:
        print(f"Running {method}...")

        history = simulator.run(method=method)
        results_history[method] = history

        results_metrics[method] = metrics.compute_all(history, graph)

    # -----------------------------
    # GENERATE SUMMARY TABLE
    # -----------------------------
    df = summary.generate(results_metrics)
    summary.save(df)

    # -----------------------------
    # PLOTS
    # -----------------------------
    PlotCoverage(config["grid_size"]).plot(results_history)
    PlotEnergy().plot(results_history)
    PlotPathLength().plot(results_history)
    PlotConnectivity(graph).plot(results_history)

    PlotRadar().plot(results_metrics)
    PlotImprovement().plot(df)

    print("\nAll simulations completed successfully.")


if __name__ == "__main__":
    main()