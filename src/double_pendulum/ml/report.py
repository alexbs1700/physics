"""Tables, figures and animation of the model comparison."""

import argparse
import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.figure import Figure

from double_pendulum.animation import compute_bob_positions
from double_pendulum.config import PROJECT_ROOT, load_config
from double_pendulum.figures import AQUA, BLUE, INK, ORANGE, SECONDARY_INK, STYLE
from double_pendulum.ml.evaluate import (
    compute_observed_quantile,
    compute_separation,
    find_prediction_horizon,
    load_evaluated_trajectories,
    load_selected_models,
    rollout,
)
from double_pendulum.ml.features import load_split_states

# Label, color and whether the model was trained with the energy penalty.
MODEL_STYLES = {
    "Persistence": ("Persistence", SECONDARY_INK, False),
    "xgboost": ("XGBoost", ORANGE, False),
    "xgboost_energy": ("XGBoost + energy loss", ORANGE, True),
    "mlp": ("MLP", BLUE, False),
    "mlp_energy": ("MLP + energy loss", BLUE, True),
    "hnn": ("HNN", AQUA, False),
    "hnn_energy": ("HNN + energy loss", AQUA, True),
    "Exact equations": ("Exact equations + RK4", INK, False),
}
ENERGY_GROUPS = {
    "low": "Low energy",
    "high": "High energy",
    "extrapolation": "Extrapolation",
}
COMPARED_PAIRS = [
    ("hnn", "mlp"),
    ("mlp_energy", "mlp"),
    ("hnn_energy", "hnn"),
    ("xgboost_energy", "xgboost"),
]


def compute_paired_differences(
    df_metrics: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Compare pairs of models on the same trajectories.

    Horizons are capped at the simulated time and averaged over the seeds. The interval
    reflects the variation between trajectories, not between seeds.

    Args:
        df_metrics: Metrics saved by `evaluate`.
        config: Full project configuration.

    Returns:
        Mean difference of the horizon [s] of each pair and energy group, with its 95 %
        bootstrap confidence interval.
    """
    report = config["ml"]["report"]
    random_generator = np.random.default_rng(report["bootstrap_seed"])
    df_capped = df_metrics.assign(
        horizon=df_metrics["horizon"].clip(upper=config["integration"]["duration"])
    )
    df_horizons = df_capped.pivot_table(
        index=["energy_group", "trajectory_id"], columns="model", values="horizon"
    )
    rows = []
    for model, baseline in COMPARED_PAIRS:
        differences = df_horizons[model] - df_horizons[baseline]
        for energy_group, values in differences.groupby("energy_group"):
            resamples = random_generator.choice(
                values.to_numpy(), (report["bootstrap_count"], len(values))
            )
            low, high = np.quantile(resamples.mean(axis=1), [0.025, 0.975])
            rows.append(
                {
                    "comparison": f"{model} - {baseline}",
                    "energy_group": energy_group,
                    "mean_difference": values.mean(),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def create_horizon_figure(df_metrics: pd.DataFrame, duration: float) -> Figure:
    """Plot the median and quartiles of the horizon of each model and group.

    Args:
        df_metrics: Metrics saved by `evaluate`.
        duration: Simulated time [s].

    Returns:
        Figure with one panel per energy group.
    """
    energy_groups = [
        name for name in ENERGY_GROUPS if name in set(df_metrics.energy_group)
    ]
    models = [name for name in MODEL_STYLES if name in set(df_metrics["model"])][::-1]
    figure, axes_by_group = plt.subplots(
        1, len(energy_groups), figsize=(11, 3.8), sharey=True, layout="constrained"
    )
    for axes, energy_group in zip(axes_by_group, energy_groups, strict=True):
        df_group = df_metrics[df_metrics["energy_group"] == energy_group]
        for position, model in enumerate(models):
            horizons = df_group.loc[df_group["model"] == model, "horizon"]
            q1, median, q3 = (
                min(compute_observed_quantile(horizons, quantile), duration)
                for quantile in (0.25, 0.5, 0.75)
            )
            _, color, has_penalty = MODEL_STYLES[model]
            axes.plot([q1, q3], [position] * 2, color=color, linewidth=3, alpha=0.45)
            axes.plot(
                median,
                position,
                "o",
                color=color,
                markerfacecolor="white" if has_penalty else color,
                markeredgewidth=2,
                markersize=8,
            )
            label = f"> {duration:g}" if median >= duration else f"{median:.2f}"
            axes.annotate(
                label,
                (median, position),
                xytext=(0, 7),
                textcoords="offset points",
                ha="right" if median > duration / 2 else "left",
                fontsize="small",
            )
        axes.set(
            title=ENERGY_GROUPS[energy_group],
            xlabel="Prediction horizon [s]",
            xlim=(-0.3, duration + 0.4),
            ylim=(-0.6, len(models) - 0.3),
        )
        axes.grid(axis="y", visible=False)
    axes_by_group[0].set_yticks(
        range(len(models)), [MODEL_STYLES[model][0] for model in models]
    )
    return figure


def create_curves_figure(
    df_curves: pd.DataFrame, column: str, label: str, delta_max: float | None = None
) -> Figure:
    """Plot one median quantity against time for each model and group.

    Args:
        df_curves: Curves saved by `evaluate`.
        column: `separation` or `energy_drift`.
        label: Label of the vertical axis.
        delta_max: Tolerable error to mark [-], if any.

    Returns:
        Figure with one panel per energy group. Networks show the median of the seeds.
    """
    energy_groups = [
        name for name in ENERGY_GROUPS if name in set(df_curves.energy_group)
    ]
    figure, axes_by_group = plt.subplots(
        1, len(energy_groups), figsize=(11, 4), sharey=True, layout="constrained"
    )
    df_medians = df_curves.groupby(["energy_group", "model", "time"])[column].median()
    for axes, energy_group in zip(axes_by_group, energy_groups, strict=True):
        for model, (name, color, has_penalty) in MODEL_STYLES.items():
            # Persistence has no drift, which a logarithmic axis cannot show.
            is_hidden = column == "energy_drift" and model == "Persistence"
            if (energy_group, model) not in df_medians or is_hidden:
                continue
            curve = df_medians.loc[energy_group, model]
            axes.semilogy(
                curve.index[1:],
                curve.to_numpy()[1:],
                color=color,
                linestyle="--" if has_penalty else "-",
                label=name,
            )
        if delta_max is not None:
            axes.axhline(delta_max, color=SECONDARY_INK, linestyle=":")
        axes.set(
            title=ENERGY_GROUPS[energy_group],
            xlabel="Time [s]",
            xlim=(0, curve.index[-1]),
        )
    axes_by_group[0].set_ylabel(label)
    figure.legend(
        *axes_by_group[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=4,
    )
    return figure


def load_ablation(config: dict[str, Any]) -> pd.DataFrame:
    """Load the validation scores of every energy penalty.

    Args:
        config: Full project configuration.

    Returns:
        One row per model, `lambda_energy` and seed. Zero is the model without penalty.
    """
    output_directory = PROJECT_ROOT / config["ml"]["output_directory"]
    tables = []
    for model in config["ml"]["search"]:
        df_base = pd.read_parquet(output_directory / f"runs_{model}.parquet")
        df_energy = pd.read_parquet(output_directory / f"runs_{model}_energy.parquet")
        df_model = pd.concat([df_base[df_base["selected"]], df_energy])
        tables.append(df_model.assign(model=model))
    df_ablation = pd.concat(tables, ignore_index=True)
    return df_ablation.assign(
        lambda_energy=[
            json.loads(settings).get("lambda_energy", 0.0)
            for settings in df_ablation["settings"]
        ]
    )


def create_ablation_figure(df_ablation: pd.DataFrame) -> Figure:
    """Plot the effect of the energy penalty on validation.

    Args:
        df_ablation: Output of `load_ablation`.

    Returns:
        Figure with one column per model. The dots are seeds and the line is their mean.
    """
    models = [name for name in MODEL_STYLES if name in set(df_ablation["model"])]
    rows = [
        ("mean_horizon", "Mean horizon [s]"),
        ("energy_drift", "Median energy drift [-]"),
    ]
    figure, axes_grid = plt.subplots(
        len(rows), len(models), figsize=(10, 5.6), sharex=True, layout="constrained"
    )
    for column, model in enumerate(models):
        name, color, _ = MODEL_STYLES[model]
        df_model = df_ablation[df_ablation["model"] == model]
        for row, (metric, label) in enumerate(rows):
            axes = axes_grid[row, column]
            values_by_lambda = df_model.groupby("lambda_energy")[metric]
            axes.plot(values_by_lambda.mean().to_numpy(), color=color)
            for position, (_, values) in enumerate(values_by_lambda):
                axes.plot([position] * len(values), values, "o", color=color, alpha=0.6)
            axes.set_ylim(0, 1.1 * df_model[metric].max())
            axes.set_xticks(
                range(len(values_by_lambda)),
                [f"{key:g}" for key, _ in values_by_lambda],
            )
            if column == 0:
                axes.set_ylabel(label)
        axes_grid[0, column].set_title(name)
        axes_grid[-1, column].set_xlabel(r"$\lambda_{energy}$")
    return figure


def choose_representative_trajectory(
    df_metrics: pd.DataFrame, models: list[str], duration: float
) -> int:
    """Choose the high energy trajectory with the median mean horizon.

    Args:
        df_metrics: Metrics saved by `evaluate`.
        models: Models whose capped horizons are averaged.
        duration: Simulated time [s].

    Returns:
        Identifier of the trajectory.
    """
    is_used = df_metrics["model"].isin(models) & (df_metrics["energy_group"] == "high")
    df_used = df_metrics[is_used]
    df_used = df_used.assign(horizon=df_used["horizon"].clip(upper=duration))
    # Average the seeds first, so that every model has the same weight.
    mean_horizons = (
        df_used.groupby(["trajectory_id", "model"])["horizon"]
        .mean()
        .groupby("trajectory_id")
        .mean()
        .sort_values()
    )
    return int(mean_horizons.index[(len(mean_horizons) - 1) // 2])


def create_comparison_animation(
    trajectory_id: int, models: list[str], split: str, config: dict[str, Any]
) -> FuncAnimation:
    """Animate each model over the reference simulation, from the same start.

    Args:
        trajectory_id: Trajectory of the split to show.
        models: Names of the models, one per panel. Networks use their first seed.
        split: validation or test.
        config: Full project configuration.

    Returns:
        Animation with the reference in gray and the model in color.
    """
    physics, animation = config["physics"], config["animation"]
    sampling_interval = config["integration"]["sampling_interval"]
    step = config["ml"]["rollout_step"]
    trajectory_ids = load_evaluated_trajectories(config, split)["trajectory_id"]
    reference = load_split_states(config, split)[trajectory_ids == trajectory_id]
    sample_times = np.arange(reference.shape[1]) * sampling_interval
    first_seed = config["ml"]["training"]["seeds"][0]
    functions = {
        name: function
        for name, seed, function in load_selected_models(config)
        if seed == first_seed
    }

    figure, axes_by_model = plt.subplots(
        1, len(models), figsize=(9.6, 3.7), layout="constrained"
    )
    reference_positions = compute_bob_positions(reference[0].T, physics)
    artists = []
    for axes, model in zip(axes_by_model, models, strict=True):
        predicted = rollout(
            functions[model],
            reference[:, 0],
            step,
            round(sampling_interval / step),
            len(sample_times),
        )
        (horizon,) = find_prediction_horizon(
            compute_separation(predicted, reference, physics),
            sample_times,
            config["lyapunov"]["delta_max"],
        )
        axis_limit = 1.1 * (physics["l1"] + physics["l2"])
        axes.set(xlim=(-axis_limit, axis_limit), ylim=(-axis_limit, axis_limit))
        axes.set_aspect("equal")
        axes.axis("off")
        name, color, _ = MODEL_STYLES[model]
        axes.set_title(f"{name}: horizon {horizon:.1f} s")
        for positions, line_color, width in (
            (reference_positions, "#b0b0b0", 4),
            (compute_bob_positions(predicted[0].T, physics), color, 2),
        ):
            (trail,) = axes.plot(
                [], [], color=line_color, alpha=0.5, linewidth=width / 2
            )
            (rods,) = axes.plot([], [], "o-", color=line_color, linewidth=width)
            artists.append((positions, rods, trail))
    time_label = figure.supxlabel("", fontsize="medium")
    trail_samples = round(animation["trail_duration"] / sampling_interval)

    def draw_frame(sample_index: int) -> list:
        visible = slice(max(0, sample_index - trail_samples), sample_index + 1)
        for (x, y), rods, trail in artists:
            rods.set_data(x[:, sample_index], y[:, sample_index])
            trail.set_data(x[2, visible], y[2, visible])
        time_label.set_text(
            f"Reference simulation in gray, t = {sample_times[sample_index]:.1f} s"
        )
        return [time_label]

    stride = round(1 / (animation["fps"] * sampling_interval))
    return FuncAnimation(figure, draw_frame, frames=range(0, len(sample_times), stride))


def main() -> None:
    """Create the figures, the animation and the paired comparison of one split."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    split = parser.parse_args().split
    config = load_config()
    output_directory = PROJECT_ROOT / config["ml"]["output_directory"]
    figure_directory = PROJECT_ROOT / config["figures"]["output_directory"]
    duration = config["integration"]["duration"]
    df_metrics = pd.read_parquet(output_directory / f"{split}_metrics.parquet")
    df_curves = pd.read_parquet(output_directory / f"{split}_curves.parquet")
    print(compute_paired_differences(df_metrics, config).round(2).to_string())

    # The Agg backend renders without a display.
    plt.switch_backend("agg")
    plt.rcParams.update(STYLE)
    figures = {
        "ml_horizon": create_horizon_figure(df_metrics, duration),
        "ml_error": create_curves_figure(
            df_curves,
            "separation",
            r"Median error $\delta$ [-]",
            config["lyapunov"]["delta_max"],
        ),
        "ml_energy_drift": create_curves_figure(
            df_curves, "energy_drift", "Median relative energy drift [-]"
        ),
        "ml_lambda_energy": create_ablation_figure(load_ablation(config)),
    }
    for name, figure in figures.items():
        figure.savefig(figure_directory / f"{name}.png", dpi=config["figures"]["dpi"])

    animated_models = ["xgboost", "mlp", "hnn"]
    trajectory_id = choose_representative_trajectory(
        df_metrics, animated_models, duration
    )
    print(f"Animated trajectory: {trajectory_id}")
    create_comparison_animation(trajectory_id, animated_models, split, config).save(
        PROJECT_ROOT / config["ml"]["report"]["animation_path"],
        writer=PillowWriter(config["animation"]["fps"]),
    )


if __name__ == "__main__":
    main()
