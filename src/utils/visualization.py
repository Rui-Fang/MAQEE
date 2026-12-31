"""
Unified Quantization Visualization Module for MAQEE.

Generates interactive HTML reports using Plotly to visualize:
1. Per-layer quantization error (SQNR)
2. Exit head error distribution and accuracy
3. Histogram distributions (activation/weight)
4. Bitwidth allocation and BOPs analysis
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    _HAS_PLOTLY = True
except ImportError:
    _HAS_PLOTLY = False


@dataclass
class LayerMetrics:
    """Metrics for a single encoder layer."""

    layer_idx: int
    sqnr_db: float = 0.0
    w_bits: int = 4
    a_bits: int = 4
    exit_count: int = 0
    exit_accuracy: float = 0.0
    activation_range: Tuple[float, float] = (0.0, 1.0)


@dataclass
class ExitHeadMetrics:
    """Metrics for an exit head."""

    exit_idx: int
    position: int  # layer index where this exit is attached
    accuracy: float = 0.0
    confidence_mean: float = 0.0
    confidence_std: float = 0.0
    exit_ratio: float = 0.0  # fraction of samples exiting here
    ce_loss: float = 0.0


@dataclass
class QuantVisualizationData:
    """Container for all visualization data."""

    stage_name: str = ""
    timestamp: str = ""
    model_name: str = ""
    phase: str = "after_train"  # 'before_train' or 'after_train'

    layer_metrics: List[LayerMetrics] = field(default_factory=list)

    exit_metrics: List[ExitHeadMetrics] = field(default_factory=list)

    overall_sqnr_db: float = 0.0
    overall_accuracy: float = 0.0
    avg_exit_layer: float = 0.0
    avg_bops: float = 0.0
    target_accuracy: float = 0.0

    activation_histograms: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    weight_histograms: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    exit_thresholds: List[float] = field(default_factory=list)
    bitwidth_distribution: List[int] = field(default_factory=list)

    simulation_results: Dict[str, List[float]] = field(default_factory=dict)

    exit_decision_accuracy: float = 0.0
    per_exit_decision_accuracy: List[float] = field(default_factory=list)
    oracle_exit_layer_mean: float = 0.0
    oracle_accuracy: float = 0.0
    oracle_avg_bops: float = 0.0

    exit_decision_accuracy_gt: float = 0.0
    oracle_exit_layer_mean_gt: float = 0.0
    oracle_accuracy_gt: float = 0.0
    oracle_avg_bops_gt: float = 0.0

    eda_oracle_target_name: str = ""

    teacher_accuracy: float = 0.0

    comparison_data: Optional["QuantVisualizationData"] = None


class QuantVisualizationReport:
    """Generates interactive HTML visualization reports using Plotly."""

    def __init__(self, data: QuantVisualizationData):
        if not _HAS_PLOTLY:
            raise ImportError("Plotly is required for visualization. Install with: pip install plotly")
        self.data = data

    def _create_sqnr_comparison(self) -> go.Figure:
        """Create per-layer SQNR comparison (before vs after training) in same chart."""
        before_data = self.data.comparison_data
        after_data = self.data

        has_before = before_data is not None and before_data.layer_metrics
        has_after = after_data.layer_metrics

        if not has_before and not has_after:
            fig = go.Figure()
            fig.add_annotation(text="No SQNR data available", showarrow=False, font=dict(size=16))
            return fig

        fig = go.Figure()

        if has_before:
            layers_before = [f"L{m.layer_idx}" for m in before_data.layer_metrics]
            sqnr_before = [m.sqnr_db for m in before_data.layer_metrics]
            fig.add_trace(
                go.Bar(
                    name="Before Train",
                    x=layers_before,
                    y=sqnr_before,
                    marker_color="#E74C3C",
                    opacity=0.7,
                    text=[f"{v:.1f}" for v in sqnr_before],
                    textposition="outside",
                    hovertemplate="Layer %{x}<br>Before: %{y:.2f} dB<extra></extra>",
                )
            )

        if has_after:
            layers_after = [f"L{m.layer_idx}" for m in after_data.layer_metrics]
            sqnr_after = [m.sqnr_db for m in after_data.layer_metrics]
            w_bits = [m.w_bits for m in after_data.layer_metrics]
            fig.add_trace(
                go.Bar(
                    name="After Train",
                    x=layers_after,
                    y=sqnr_after,
                    marker_color="#27AE60",
                    opacity=0.7,
                    text=[f"{v:.1f}" for v in sqnr_after],
                    textposition="outside",
                    hovertemplate="Layer %{x}<br>After: %{y:.2f} dB<br>W-bits: %{customdata}<extra></extra>",
                    customdata=w_bits,
                )
            )

        fig.update_layout(
            title=dict(text="Per-Layer SQNR Comparison (Before vs After Training)", font=dict(size=18)),
            xaxis_title="Encoder Layer",
            yaxis_title="SQNR (dB)",
            barmode="group",
            height=400,
            margin=dict(t=60, b=40, l=60, r=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return fig

    def _create_sqnr_heatmap(self) -> go.Figure:
        """Create per-layer SQNR visualization as bar chart with heatmap coloring."""
        if not self.data.layer_metrics:
            fig = go.Figure()
            fig.add_annotation(text="No SQNR data available", showarrow=False, font=dict(size=16))
            return fig

        layers = [f"L{m.layer_idx}" for m in self.data.layer_metrics]
        sqnr_values = [m.sqnr_db for m in self.data.layer_metrics]
        w_bits = [m.w_bits for m in self.data.layer_metrics]

        colors = sqnr_values

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=layers,
                y=sqnr_values,
                marker=dict(
                    color=colors,
                    colorscale="RdYlGn",
                    showscale=True,
                    colorbar=dict(title="SQNR (dB)"),
                ),
                text=[f"{v:.1f}dB<br>{b}bit" for v, b in zip(sqnr_values, w_bits, strict=True)],
                textposition="outside",
                hovertemplate="Layer %{x}<br>SQNR: %{y:.2f} dB<br>W-bits: %{customdata}<extra></extra>",
                customdata=w_bits,
            )
        )

        fig.update_layout(
            title=dict(text="Per-Layer Quantization Error (SQNR)", font=dict(size=18)),
            xaxis_title="Encoder Layer",
            yaxis_title="SQNR (dB)",
            height=400,
            margin=dict(t=60, b=40, l=60, r=40),
        )

        return fig

    def _create_accuracy_comparison(self) -> go.Figure:
        """Create accuracy comparison before vs after training."""
        before_data = self.data.comparison_data
        after_data = self.data

        has_before = before_data is not None

        categories = ["Accuracy (%)", "Avg Exit Layer", "Avg BOPs (1e9)"]
        before_values = []
        after_values = []

        if has_before:
            before_values = [
                before_data.overall_accuracy * 100,
                before_data.avg_exit_layer,
                before_data.avg_bops / 1e9 if before_data.avg_bops else 0,
            ]
        else:
            before_values = [0, 0, 0]

        after_values = [
            after_data.overall_accuracy * 100,
            after_data.avg_exit_layer,
            after_data.avg_bops / 1e9 if after_data.avg_bops else 0,
        ]

        fig = go.Figure()

        if has_before:
            fig.add_trace(
                go.Bar(
                    name="Before Train",
                    x=categories,
                    y=before_values,
                    marker_color="#E74C3C",
                    text=[f"{v:.2f}" for v in before_values],
                    textposition="outside",
                )
            )

        fig.add_trace(
            go.Bar(
                name="After Train",
                x=categories,
                y=after_values,
                marker_color="#27AE60",
                text=[f"{v:.2f}" for v in after_values],
                textposition="outside",
            )
        )

        fig.update_layout(
            title=dict(text="Metrics Comparison (Before vs After Training)", font=dict(size=18)),
            barmode="group",
            height=350,
            margin=dict(t=60, b=40, l=60, r=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return fig

    def _create_exit_distribution(self) -> go.Figure:
        """Create exit head distribution visualization."""
        if not self.data.exit_metrics:
            fig = go.Figure()
            fig.add_annotation(text="No exit head data available", showarrow=False, font=dict(size=16))
            return fig

        positions = [f"Exit@L{m.position}" for m in self.data.exit_metrics]
        exit_ratios = [m.exit_ratio * 100 for m in self.data.exit_metrics]
        accuracies = [m.accuracy * 100 for m in self.data.exit_metrics]
        confidences = [m.confidence_mean for m in self.data.exit_metrics]

        # Exit-decision accuracy is head-specific (no final layer decision).
        per_decision = self.data.per_exit_decision_accuracy or []
        has_decision = len(per_decision) > 0
        decision_positions = positions[: len(per_decision)]
        decision_accuracies = [v * 100 if v <= 1 else v for v in per_decision]

        cols = 3 if has_decision else 2
        subplot_titles = (
            "Exit Distribution (%)",
            "Exit Head Accuracy (%)",
            "Exit Decision Acc (%)",
        )
        specs = (
            [[{"type": "domain"}, {"type": "xy"}, {"type": "xy"}]]
            if has_decision
            else [[{"type": "domain"}, {"type": "xy"}]]
        )

        fig = make_subplots(
            rows=1,
            cols=cols,
            subplot_titles=subplot_titles[:cols],
            horizontal_spacing=0.10,
            specs=specs,
        )

        fig.add_trace(
            go.Pie(
                labels=positions,
                values=exit_ratios,
                hole=0.4,
                textinfo="label+percent",
                hovertemplate="%{label}<br>Exit ratio: %{value:.1f}%<extra></extra>",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Bar(
                x=positions,
                y=accuracies,
                marker=dict(color=confidences, colorscale="Viridis", showscale=True, colorbar=dict(title="Confidence")),
                text=[f"{a:.1f}%" for a in accuracies],
                textposition="outside",
                hovertemplate="%{x}<br>Accuracy: %{y:.2f}%<br>Confidence: %{customdata:.3f}<extra></extra>",
                customdata=confidences,
            ),
            row=1,
            col=2,
        )

        if has_decision:
            fig.add_trace(
                go.Bar(
                    x=decision_positions,
                    y=decision_accuracies,
                    marker_color="#1B9E77",
                    text=[f"{a:.1f}%" for a in decision_accuracies],
                    textposition="outside",
                    hovertemplate="%{x}<br>Decision Acc: %{y:.2f}%<extra></extra>",
                    name="Exit Decision Acc",
                ),
                row=1,
                col=3,
            )

        fig.update_layout(
            title=dict(text="Exit Head Analysis", font=dict(size=18)),
            height=420,
            margin=dict(t=80, b=40, l=60, r=40),
            showlegend=False,
        )

        return fig

    def _create_accuracy_vs_layer_curve(self) -> go.Figure:
        """Create accuracy vs average exit layer curve from simulation results."""
        sim = self.data.simulation_results
        if not sim or "avg_exit_layers" not in sim or "accuracies" not in sim:
            fig = go.Figure()
            fig.add_annotation(text="No simulation data available", showarrow=False, font=dict(size=16))
            return fig

        before_sim = None
        if self.data.comparison_data is not None:
            cand = self.data.comparison_data.simulation_results
            if cand and "avg_exit_layers" in cand and "accuracies" in cand:
                before_sim = cand

        exit_layers = sim["avg_exit_layers"]
        accuracies = [a * 100 if a <= 1 else a for a in sim["accuracies"]]
        bops = sim.get("average_bops", [])

        if before_sim is not None:
            before_exit_layers = before_sim["avg_exit_layers"]
            before_accuracies = [a * 100 if a <= 1 else a for a in before_sim["accuracies"]]
            before_bops = before_sim.get("average_bops", [])

        before_label = "Before"
        after_label = "After"
        if self.data.comparison_data is not None:
            before_phase = str(getattr(self.data.comparison_data, "phase", "") or "")
            after_phase = str(getattr(self.data, "phase", "") or "")
            if before_phase == "pre_threshold" and after_phase == "threshold_compare":
                before_label = "Before Threshold Search"
                after_label = "After Threshold Search"
            elif before_phase == "before_train" and after_phase == "after_train":
                before_label = "Before Train"
                after_label = "After Train"

        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Accuracy vs. Avg Exit Layer", "Accuracy vs. BOPs"),
            horizontal_spacing=0.1,
        )

        if before_sim is not None:
            fig.add_trace(
                go.Scatter(
                    x=before_exit_layers,
                    y=before_accuracies,
                    mode="lines+markers",
                    name=before_label,
                    line=dict(color="#95A5A6", width=2, dash="dash"),
                    marker=dict(size=6),
                    hovertemplate="Exit Layer: %{x:.2f}<br>Accuracy: %{y:.2f}%<extra></extra>",
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=exit_layers,
                y=accuracies,
                mode="lines+markers",
                name=after_label,
                line=dict(color="#2E86AB", width=2),
                marker=dict(size=6),
                hovertemplate="Exit Layer: %{x:.2f}<br>Accuracy: %{y:.2f}%<extra></extra>",
            ),
            row=1,
            col=1,
        )

        if self.data.oracle_exit_layer_mean > 0.0:
            # The marker combines oracle depth with teacher accuracy.
            if self.data.teacher_accuracy > 0.0:
                oracle_y = self.data.teacher_accuracy * 100
                oracle_y_label = "Teacher Acc"
            else:
                oracle_y = (
                    self.data.oracle_accuracy * 100 if self.data.oracle_accuracy <= 1 else self.data.oracle_accuracy
                )
                oracle_y_label = "Oracle Acc"
            fig.add_trace(
                go.Scatter(
                    x=[self.data.oracle_exit_layer_mean],
                    y=[oracle_y],
                    mode="markers",
                    name="Oracle",
                    marker=dict(size=12, symbol="star", color="#FF7F0E"),
                    hovertemplate=f"Oracle Exit Layer: %{{x:.2f}}<br>{oracle_y_label}: %{{y:.2f}}%<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if self.data.target_accuracy > 0:
            target = self.data.target_accuracy * 100 if self.data.target_accuracy <= 1 else self.data.target_accuracy
            fig.add_hline(
                y=target, line_dash="dash", line_color="red", annotation_text=f"Target: {target:.1f}%", row=1, col=1
            )

        if before_sim is not None and before_bops:
            fig.add_trace(
                go.Scatter(
                    x=before_bops,
                    y=before_accuracies,
                    mode="lines+markers",
                    name=before_label,
                    line=dict(color="#95A5A6", width=2, dash="dash"),
                    marker=dict(size=6),
                    hovertemplate="BOPs: %{x:.2e}<br>Accuracy: %{y:.2f}%<extra></extra>",
                ),
                row=1,
                col=2,
            )

        if bops:
            fig.add_trace(
                go.Scatter(
                    x=bops,
                    y=accuracies,
                    mode="lines+markers",
                    name=after_label,
                    line=dict(color="#A23B72", width=2),
                    marker=dict(size=6),
                    hovertemplate="BOPs: %{x:.2e}<br>Accuracy: %{y:.2f}%<extra></extra>",
                ),
                row=1,
                col=2,
            )

            if self.data.oracle_avg_bops > 0.0:
                if self.data.teacher_accuracy > 0.0:
                    oracle_y = self.data.teacher_accuracy * 100
                    oracle_y_label = "Teacher Acc"
                else:
                    oracle_y = (
                        self.data.oracle_accuracy * 100 if self.data.oracle_accuracy <= 1 else self.data.oracle_accuracy
                    )
                    oracle_y_label = "Oracle Acc"
                fig.add_trace(
                    go.Scatter(
                        x=[self.data.oracle_avg_bops],
                        y=[oracle_y],
                        mode="markers",
                        name="Oracle",
                        marker=dict(size=12, symbol="star", color="#FF7F0E"),
                        hovertemplate=f"Oracle BOPs: %{{x:.2e}}<br>{oracle_y_label}: %{{y:.2f}}%<extra></extra>",
                    ),
                    row=1,
                    col=2,
                )

        fig.update_xaxes(title_text="Average Exit Layer", row=1, col=1)
        fig.update_xaxes(title_text="BOPs", row=1, col=2)
        fig.update_yaxes(title_text="Accuracy (%)", row=1, col=1)
        fig.update_yaxes(title_text="Accuracy (%)", row=1, col=2)

        fig.update_layout(
            title=dict(text="Exit Simulation Results", font=dict(size=18)),
            height=400,
            margin=dict(t=80, b=40, l=60, r=40),
            showlegend=before_sim is not None,
        )

        return fig

    def _create_bitwidth_allocation(self) -> go.Figure:
        """Create bitwidth allocation visualization."""
        if not self.data.bitwidth_distribution:
            fig = go.Figure()
            fig.add_annotation(text="No bitwidth data available", showarrow=False, font=dict(size=16))
            return fig

        layers = list(range(len(self.data.bitwidth_distribution)))
        bits = self.data.bitwidth_distribution

        color_map = {2: "#E74C3C", 3: "#F39C12", 4: "#3498DB", 5: "#27AE60", 6: "#9B59B6"}
        colors = [color_map.get(b, "#95A5A6") for b in bits]

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=[f"L{i}" for i in layers],
                y=bits,
                marker=dict(color=colors),
                text=[f"{b}bit" for b in bits],
                textposition="inside",
                hovertemplate="Layer %{x}<br>Bitwidth: %{y} bits<extra></extra>",
            )
        )

        avg_bits = np.mean(bits)
        fig.add_hline(
            y=avg_bits, line_dash="dash", line_color="gray", annotation_text=f"Avg: {avg_bits:.2f} bits", row=1, col=1
        )

        fig.update_layout(
            title=dict(text="Layer-wise Bitwidth Allocation (MPQ)", font=dict(size=18)),
            xaxis_title="Encoder Layer",
            yaxis_title="Weight Bits",
            yaxis=dict(range=[0, max(bits) + 1]),
            height=350,
            margin=dict(t=60, b=40, l=60, r=40),
        )

        return fig

    def _create_histogram_gallery(self) -> go.Figure:
        """Create activation/weight histogram viewer with dropdown selection."""
        act_hists = self.data.activation_histograms
        weight_hists = self.data.weight_histograms

        if not act_hists and not weight_hists:
            fig = go.Figure()
            fig.add_annotation(text="No histogram data available", showarrow=False, font=dict(size=16))
            return fig

        def _centers_and_counts(entry: Dict[str, Any]) -> Tuple[List[float], List[float]]:
            edges = entry.get("bin_edges", [])
            counts = entry.get("counts", [])
            if not edges or not counts or len(edges) != len(counts) + 1:
                return [], []
            centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]
            return centers, counts

        def _to_pct(y: List[float]) -> List[float]:
            if not y:
                return []
            s = float(np.sum(y))
            if s <= 0.0:
                return [0.0 for _ in y]
            return [float(v) / s * 100.0 for v in y]

        def _split_ab_prefix(
            h: Dict[str, Dict[str, Any]],
        ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
            a: Dict[str, Dict[str, Any]] = {}
            b: Dict[str, Dict[str, Any]] = {}
            other: Dict[str, Dict[str, Any]] = {}
            for k, v in h.items():
                if k.startswith("A::"):
                    a[k[len("A::") :]] = v
                elif k.startswith("B::"):
                    b[k[len("B::") :]] = v
                else:
                    other[k] = v
            return a, b, other

        selections: List[Dict[str, Any]] = []

        act_a, act_b, act_other = _split_ab_prefix(act_hists)
        w_a, w_b, w_other = _split_ab_prefix(weight_hists)

        if act_a and act_b:
            for key in sorted(set(act_a.keys()) & set(act_b.keys())):
                x1, y1 = _centers_and_counts(act_a[key])
                x2, y2 = _centers_and_counts(act_b[key])
                selections.append(
                    {
                        "label": f"A vs B | Activation | {key}",
                        "x1": x1,
                        "y1": _to_pct(y1),
                        "name1": "A",
                        "color1": "#3498DB",
                        "x2": x2,
                        "y2": _to_pct(y2),
                        "name2": "B",
                        "color2": "#E74C3C",
                        "show2": True,
                    }
                )

        if w_a and w_b:
            for key in sorted(set(w_a.keys()) & set(w_b.keys())):
                x1, y1 = _centers_and_counts(w_a[key])
                x2, y2 = _centers_and_counts(w_b[key])
                selections.append(
                    {
                        "label": f"A vs B | Weight | {key}",
                        "x1": x1,
                        "y1": _to_pct(y1),
                        "name1": "A",
                        "color1": "#3498DB",
                        "x2": x2,
                        "y2": _to_pct(y2),
                        "name2": "B",
                        "color2": "#E74C3C",
                        "show2": True,
                    }
                )

        act_base_to_groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for k, v in act_other.items():
            if k.endswith("__exit_here"):
                base = k[: -len("__exit_here")]
                act_base_to_groups.setdefault(base, {})["exit_here"] = v
            elif k.endswith("__continue"):
                base = k[: -len("__continue")]
                act_base_to_groups.setdefault(base, {})["continue"] = v
            else:
                act_base_to_groups.setdefault(k, {})["all"] = v

        for base in sorted(act_base_to_groups.keys()):
            groups = act_base_to_groups[base]
            if "exit_here" in groups or "continue" in groups:
                x1, y1 = _centers_and_counts(groups.get("exit_here", {}))
                x2, y2 = _centers_and_counts(groups.get("continue", {}))
                selections.append(
                    {
                        "label": f"Activation | {base} | exit_here vs continue",
                        "x1": x1,
                        "y1": _to_pct(y1),
                        "name1": "Exit-here",
                        "color1": "#1B9E77",
                        "x2": x2,
                        "y2": _to_pct(y2),
                        "name2": "Continue",
                        "color2": "#D95F02",
                        "show2": True,
                    }
                )
            if "all" in groups:
                x1, y1 = _centers_and_counts(groups["all"])
                selections.append(
                    {
                        "label": f"Activation | {base} | all",
                        "x1": x1,
                        "y1": _to_pct(y1),
                        "name1": "Activation",
                        "color1": "#3498DB",
                        "x2": [],
                        "y2": [],
                        "name2": "",
                        "color2": "#D95F02",
                        "show2": False,
                    }
                )

        for key in sorted(w_other.keys()):
            x1, y1 = _centers_and_counts(w_other[key])
            selections.append(
                {
                    "label": f"Weight | {key}",
                    "x1": x1,
                    "y1": _to_pct(y1),
                    "name1": "Weight",
                    "color1": "#E74C3C",
                    "x2": [],
                    "y2": [],
                    "name2": "",
                    "color2": "#D95F02",
                    "show2": False,
                }
            )

        if not selections:
            fig = go.Figure()
            fig.add_annotation(text="No histogram data available", showarrow=False, font=dict(size=16))
            return fig

        first = selections[0]
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=first["x1"],
                y=first["y1"],
                name=first["name1"],
                marker_color=first["color1"],
                opacity=0.75,
                hovertemplate="Value: %{x:.4g}<br>Percentage: %{y:.2f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=first["x2"],
                y=first["y2"],
                name=first["name2"],
                marker_color=first["color2"],
                opacity=0.55,
                hovertemplate="Value: %{x:.4g}<br>Percentage: %{y:.2f}%<extra></extra>",
                visible=bool(first["show2"]),
            )
        )

        buttons = []
        for sel in selections:
            title = f"Histogram Viewer — {sel['label']}"
            buttons.append(
                dict(
                    label=sel["label"],
                    method="update",
                    args=[
                        {
                            "x": [sel["x1"], sel["x2"]],
                            "y": [sel["y1"], sel["y2"]],
                            "name": [sel["name1"], sel["name2"]],
                            "marker.color": [sel["color1"], sel["color2"]],
                            "visible": [True, bool(sel["show2"])],
                        },
                        {"title": {"text": title, "font": {"size": 18}}},
                    ],
                )
            )

        fig.update_layout(
            title=dict(text=f"Histogram Viewer — {first['label']}", font=dict(size=18)),
            xaxis_title="Value",
            yaxis_title="Percentage (%)",
            barmode="overlay",
            height=560,
            margin=dict(t=95, b=50, l=60, r=40),
            showlegend=True,
            updatemenus=[
                dict(
                    type="dropdown",
                    x=0.0,
                    y=1.15,
                    xanchor="left",
                    yanchor="top",
                    buttons=buttons,
                    active=0,
                )
            ],
        )

        return fig

    def _create_summary_stats(self) -> str:
        """Create summary statistics HTML section."""
        d = self.data

        stats_html = f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{d.overall_sqnr_db:.2f} dB</div>
                <div class="stat-label">Overall SQNR</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.overall_accuracy * 100:.2f}%</div>
                <div class="stat-label">Accuracy</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.avg_exit_layer:.2f}</div>
                <div class="stat-label">Avg Exit Layer</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.avg_bops:.2e}</div>
                <div class="stat-label">Avg BOPs</div>
            </div>
        </div>
        """

        if d.exit_decision_accuracy > 0.0 or d.oracle_exit_layer_mean > 0.0 or d.oracle_accuracy > 0.0:
            target_name = d.eda_oracle_target_name or ""
            suffix = f" ({target_name})" if target_name else ""
            if target_name == "teacher":
                eda_label = f"Exit Decision Agreement{suffix}"
                oracle_label = f"Oracle Agreement{suffix}"
                oracle_layer_label = f"Oracle Exit Layer{suffix}"
            else:
                eda_label = f"Exit Decision Acc{suffix}"
                oracle_label = f"Oracle Acc{suffix}"
                oracle_layer_label = f"Oracle Exit Layer{suffix}"
            stats_html += f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{d.exit_decision_accuracy * 100:.2f}%</div>
                <div class="stat-label">{eda_label}</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.oracle_accuracy * 100:.2f}%</div>
                <div class="stat-label">{oracle_label}</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.oracle_exit_layer_mean:.2f}</div>
                <div class="stat-label">{oracle_layer_label}</div>
            </div>
        </div>
        """

            if target_name and target_name != "ground_truth":
                if d.exit_decision_accuracy_gt > 0.0 or d.oracle_exit_layer_mean_gt > 0.0 or d.oracle_accuracy_gt > 0.0:
                    stats_html += f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{d.exit_decision_accuracy_gt * 100:.2f}%</div>
                <div class="stat-label">Exit Decision Acc (GT)</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.oracle_accuracy_gt * 100:.2f}%</div>
                <div class="stat-label">Oracle Acc (GT)</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.oracle_exit_layer_mean_gt:.2f}</div>
                <div class="stat-label">Oracle Exit Layer (GT)</div>
            </div>
        </div>
        """

                if d.teacher_accuracy > 0.0:
                    stats_html += f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{d.teacher_accuracy * 100:.2f}%</div>
                <div class="stat-label">Teacher Acc (GT)</div>
            </div>
        </div>
        """

        if d.bitwidth_distribution:
            avg_bits = np.mean(d.bitwidth_distribution)
            stats_html += f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{avg_bits:.2f}</div>
                <div class="stat-label">Avg W-Bits</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(d.layer_metrics)}</div>
                <div class="stat-label"># Layers</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(d.exit_metrics)}</div>
                <div class="stat-label"># Exit Heads</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{d.target_accuracy * 100:.1f}%</div>
                <div class="stat-label">Target Accuracy</div>
            </div>
        </div>
        """

        return stats_html

    def generate_html(self, output_path: str) -> str:
        """Generate complete HTML report."""
        sqnr_fig = self._create_sqnr_heatmap()
        exit_fig = self._create_exit_distribution()
        sim_fig = self._create_accuracy_vs_layer_curve()
        bitwidth_fig = self._create_bitwidth_allocation()
        hist_fig = self._create_histogram_gallery()

        has_comparison = self.data.comparison_data is not None
        if has_comparison:
            sqnr_comparison_fig = self._create_sqnr_comparison()
            accuracy_comparison_fig = self._create_accuracy_comparison()
            sqnr_comparison_html = sqnr_comparison_fig.to_html(full_html=False, include_plotlyjs=False)
            accuracy_comparison_html = accuracy_comparison_fig.to_html(full_html=False, include_plotlyjs=False)
        else:
            sqnr_comparison_html = ""
            accuracy_comparison_html = ""

        sqnr_html = sqnr_fig.to_html(full_html=False, include_plotlyjs=False)
        exit_html = exit_fig.to_html(full_html=False, include_plotlyjs=False)
        sim_html = sim_fig.to_html(full_html=False, include_plotlyjs=False)
        bitwidth_html = bitwidth_fig.to_html(full_html=False, include_plotlyjs=False)
        hist_html = hist_fig.to_html(full_html=False, include_plotlyjs=False)

        summary_html = self._create_summary_stats()

        comparison_section = ""
        if has_comparison:
            comparison_section = f"""
        <section class="section">
            <h2>Before vs After Training Comparison</h2>
            <div class="plot-container">
                {sqnr_comparison_html}
            </div>
            <div class="plot-container">
                {accuracy_comparison_html}
            </div>
        </section>
        """

        if self.data.phase == "after_train":
            phase_label = "After Training"
        elif self.data.phase == "before_train":
            phase_label = "Before Training"
        else:
            phase_label = str(self.data.phase).replace("_", " ").strip().title() or "(Unknown Phase)"

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MAQEE Quantization Report - {self.data.stage_name}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --primary: #2E86AB;
            --secondary: #A23B72;
            --success: #27AE60;
            --warning: #F39C12;
            --danger: #E74C3C;
            --bg: #F8F9FA;
            --card-bg: #FFFFFF;
            --text: #2C3E50;
            --text-muted: #6C757D;
            --border: #DEE2E6;
        }}
        
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.6;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 24px;
        }}
        
        header {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            padding: 32px 24px;
            margin-bottom: 24px;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        
        header h1 {{
            font-size: 28px;
            font-weight: 600;
            margin-bottom: 8px;
        }}
        
        header .meta {{
            font-size: 14px;
            opacity: 0.9;
        }}
        
        .section {{
            background: var(--card-bg);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            border: 1px solid var(--border);
        }}
        
        .section h2 {{
            font-size: 18px;
            font-weight: 600;
            margin-bottom: 16px;
            color: var(--text);
            border-bottom: 2px solid var(--primary);
            padding-bottom: 8px;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 16px;
            margin-bottom: 16px;
        }}
        
        .stat-card {{
            background: linear-gradient(135deg, #f8f9fa, #e9ecef);
            border-radius: 8px;
            padding: 16px;
            text-align: center;
            border: 1px solid var(--border);
        }}
        
        .stat-value {{
            font-size: 24px;
            font-weight: 700;
            color: var(--primary);
        }}
        
        .stat-label {{
            font-size: 12px;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-top: 4px;
        }}
        
        .plot-container {{
            width: 100%;
            min-height: 350px;
        }}
        
        footer {{
            text-align: center;
            padding: 16px;
            color: var(--text-muted);
            font-size: 12px;
        }}
        
        @media (max-width: 768px) {{
            .container {{ padding: 12px; }}
            header {{ padding: 20px 16px; }}
            header h1 {{ font-size: 22px; }}
            .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>MAQEE Quantization Report</h1>
            <div class="meta">
                <strong>Stage:</strong> {self.data.stage_name} &nbsp;|&nbsp;
                <strong>Phase:</strong> {phase_label} &nbsp;|&nbsp;
                <strong>Model:</strong> {self.data.model_name} &nbsp;|&nbsp;
                <strong>Generated:</strong> {self.data.timestamp}
            </div>
        </header>
        
        <section class="section">
            <h2>Summary Statistics</h2>
            {summary_html}
        </section>
        
        {comparison_section}
        
        <section class="section">
            <h2>Per-Layer Quantization Error (SQNR)</h2>
            <div class="plot-container">
                {sqnr_html}
            </div>
        </section>
        
        <section class="section">
            <h2>Exit Head Analysis</h2>
            <div class="plot-container">
                {exit_html}
            </div>
        </section>
        
        <section class="section">
            <h2>Simulation Results</h2>
            <div class="plot-container">
                {sim_html}
            </div>
        </section>
        
        <section class="section">
            <h2>Bitwidth Allocation</h2>
            <div class="plot-container">
                {bitwidth_html}
            </div>
        </section>
        
        <section class="section">
            <h2>Histogram Gallery</h2>
            <div class="plot-container">
                {hist_html}
            </div>
        </section>
        
        <footer>
            Generated by MAQEE Visualization System | 
            <a href="https://github.com/Rui-Fang/MAQEE" style="color: var(--primary);">GitHub</a>
        </footer>
    </div>
</body>
</html>
"""

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return output_path


def collect_visualization_data(
    trainer,
    stage_name: str,
    sqnr_metrics: Optional[Dict[str, float]] = None,
    simulation_results: Optional[Dict[str, Any]] = None,
    bitwidth_distribution: Optional[List[int]] = None,
    target_accuracy: float = 0.0,
    phase: str = "after_train",
    histogram_data: Optional[Dict[str, Dict[str, Any]]] = None,
) -> QuantVisualizationData:
    """
    Collect visualization data from trainer and metrics.

    Args:
        trainer: HighwayTrainer instance
        stage_name: Name of the current quantization stage
        sqnr_metrics: Dict from evaluate_layerwise_sqnr
        simulation_results: Dict from simulate_and_plot
        bitwidth_distribution: List of per-layer weight bits
        target_accuracy: Target accuracy threshold
        phase: 'before_train' or 'after_train'
        histogram_data: Dict from QuantHistogramCollector.get_histogram_data()

    Returns:
        QuantVisualizationData populated with metrics
    """
    data = QuantVisualizationData(
        stage_name=stage_name,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        model_name=getattr(trainer.model, "model_type", "Unknown"),
        target_accuracy=target_accuracy,
        phase=phase,
    )

    model = trainer.model

    if sqnr_metrics:
        num_layers = 0
        for key in sqnr_metrics.keys():
            if "encoder_layer_" in key and "_sqnr_db" in key:
                try:
                    layer_idx = int(key.split("encoder_layer_")[1].split("_")[0])
                    num_layers = max(num_layers, layer_idx + 1)
                except (ValueError, IndexError):
                    continue

        for i in range(num_layers):
            w_bits = bitwidth_distribution[i] if bitwidth_distribution and i < len(bitwidth_distribution) else 4
            sqnr_key = f"eval_sqnr_layerwise_encoder_layer_{i}_sqnr_db"
            sqnr_val = sqnr_metrics.get(sqnr_key, 0.0)

            data.layer_metrics.append(
                LayerMetrics(
                    layer_idx=i,
                    sqnr_db=sqnr_val,
                    w_bits=w_bits,
                    a_bits=4,
                )
            )

    if hasattr(trainer, "per_exit_accuracies") and trainer.per_exit_accuracies:
        per_exit_accs = trainer.per_exit_accuracies
        per_exit_confs = getattr(trainer, "per_exit_confidences", [0.8] * len(per_exit_accs))
        exit_positions = getattr(trainer, "exit_layer_positions", list(range(1, len(per_exit_accs) + 1)))
        exit_at_dict = getattr(trainer, "default_exit_at_dict", {})
        total_samples = sum(exit_at_dict.values()) if exit_at_dict else 1

        for idx, pos in enumerate(exit_positions):
            exit_count = exit_at_dict.get(pos, 0)
            exit_ratio = exit_count / total_samples if total_samples > 0 else 0
            accuracy = per_exit_accs[idx] if idx < len(per_exit_accs) else 0.0
            confidence = per_exit_confs[idx] if idx < len(per_exit_confs) else 0.8

            data.exit_metrics.append(
                ExitHeadMetrics(
                    exit_idx=idx,
                    position=pos,
                    exit_ratio=exit_ratio,
                    accuracy=accuracy,
                    confidence_mean=confidence,
                )
            )
    elif hasattr(trainer, "default_exit_at_dict") and trainer.default_exit_at_dict:
        exit_at_dict = trainer.default_exit_at_dict
        total_samples = sum(exit_at_dict.values())

        exit_positions = []
        if hasattr(model, "main_model") and hasattr(model.main_model, "encoder"):
            encoder = model.main_model.encoder
            if hasattr(encoder, "position_exits"):
                exit_positions = sorted(encoder.position_exits.keys())

        if not exit_positions:
            exit_positions = list(exit_at_dict.keys())

        for idx, pos in enumerate(exit_positions):
            exit_count = exit_at_dict.get(pos, 0)
            exit_ratio = exit_count / total_samples if total_samples > 0 else 0

            data.exit_metrics.append(
                ExitHeadMetrics(
                    exit_idx=idx,
                    position=pos,
                    exit_ratio=exit_ratio,
                    accuracy=getattr(trainer, "default_exit_acc", 0.0),
                    confidence_mean=0.8,
                )
            )

    if simulation_results:

        def _to_list(v):
            if v is None:
                return []
            if isinstance(v, torch.Tensor):
                return v.cpu().tolist()
            if hasattr(v, "tolist"):
                return v.tolist()
            if isinstance(v, (list, tuple)):
                return list(v)
            return []

        data.simulation_results = {
            "avg_exit_layers": _to_list(simulation_results.get("avg_exit_layers")),
            "accuracies": _to_list(simulation_results.get("accuracies")),
            "average_bops": _to_list(simulation_results.get("average_bops")),
            "thresholds": _to_list(simulation_results.get("thresholds")),
        }

        data.overall_accuracy = getattr(trainer, "default_exit_acc", 0.0)
        data.avg_exit_layer = getattr(trainer, "default_exit_at", torch.tensor([0.0])).float().mean().item()
        data.avg_bops = getattr(trainer, "default_avg_bops", 0.0)

    data.exit_decision_accuracy = float(getattr(trainer, "exit_decision_accuracy", 0.0) or 0.0)
    per_eda = getattr(trainer, "per_exit_decision_accuracy", None)
    if isinstance(per_eda, (list, tuple)):
        data.per_exit_decision_accuracy = [float(x) for x in per_eda]
    data.oracle_exit_layer_mean = float(getattr(trainer, "oracle_exit_layer_mean", 0.0) or 0.0)
    data.oracle_accuracy = float(getattr(trainer, "oracle_accuracy", 0.0) or 0.0)
    data.oracle_avg_bops = float(getattr(trainer, "oracle_avg_bops", 0.0) or 0.0)

    data.exit_decision_accuracy_gt = float(getattr(trainer, "exit_decision_accuracy_gt", 0.0) or 0.0)
    data.oracle_exit_layer_mean_gt = float(getattr(trainer, "oracle_exit_layer_mean_gt", 0.0) or 0.0)
    data.oracle_accuracy_gt = float(getattr(trainer, "oracle_accuracy_gt", 0.0) or 0.0)
    data.oracle_avg_bops_gt = float(getattr(trainer, "oracle_avg_bops_gt", 0.0) or 0.0)
    data.eda_oracle_target_name = str(getattr(trainer, "eda_oracle_target_name", "") or "")
    data.teacher_accuracy = float(getattr(trainer, "teacher_accuracy", 0.0) or 0.0)

    if bitwidth_distribution:
        data.bitwidth_distribution = bitwidth_distribution

    if hasattr(model, "exit_threshold"):
        thresh = model.exit_threshold
        if isinstance(thresh, torch.Tensor):
            data.exit_thresholds = thresh.tolist()
        elif isinstance(thresh, (list, tuple)):
            data.exit_thresholds = list(thresh)

    if histogram_data:
        for key, hist_info in histogram_data.items():
            hist_type = hist_info.get("type", "activation")
            if hist_type == "activation":
                data.activation_histograms[key] = {
                    "bin_edges": hist_info.get("bin_edges", []),
                    "counts": hist_info.get("counts", []),
                }
            else:
                data.weight_histograms[key] = {
                    "bin_edges": hist_info.get("bin_edges", []),
                    "counts": hist_info.get("counts", []),
                }

    return data


def generate_quant_report(
    trainer,
    output_dir: str,
    stage_name: str,
    sqnr_metrics: Optional[Dict[str, float]] = None,
    simulation_results: Optional[Dict[str, Any]] = None,
    bitwidth_distribution: Optional[List[int]] = None,
    target_accuracy: float = 0.0,
    phase: str = "after_train",
    before_train_data: Optional[QuantVisualizationData] = None,
    histogram_data: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """
    Main entry point: collect data and generate HTML report.

    Args:
        trainer: HighwayTrainer instance
        output_dir: Directory to save the report
        stage_name: Name of the current stage
        sqnr_metrics: SQNR metrics dict
        simulation_results: Simulation results dict
        bitwidth_distribution: Per-layer bitwidths
        target_accuracy: Target accuracy
        phase: 'before_train' or 'after_train'
        before_train_data: Optional data from before training for comparison
        histogram_data: Dict from QuantHistogramCollector.get_histogram_data()

    Returns:
        Path to generated HTML file
    """
    if not _HAS_PLOTLY:
        from loguru import logger

        logger.warning("Plotly not installed, skipping visualization report generation.")
        return ""

    if histogram_data is None:
        histogram_data = {}
        model = trainer.model
        act_collector = None
        try:
            from utils.quant_monitor import QuantHistogramCollector, collect_weight_histogram_data

            act_collector = QuantHistogramCollector(
                max_batches=16, sample_rate=0.1, float_bins=64, group_mode="exit_head"
            )
            act_collector.attach(model)
            model.eval()
            eval_dataloader = trainer.get_eval_dataloader()
            warned_missing_pixel_values = False
            with torch.no_grad():
                for batch_idx, inputs in enumerate(eval_dataloader):
                    if batch_idx >= act_collector.max_batches:
                        break
                    pixel_values = inputs.get("pixel_values")
                    if pixel_values is None:
                        if not warned_missing_pixel_values:
                            from loguru import logger

                            logger.warning(
                                "Histogram auto-collection: batch has no pixel_values; skipping. "
                                "This may lead to empty/partial activation histograms. keys={} ",
                                list(inputs.keys()),
                            )
                            warned_missing_pixel_values = True
                        continue
                    try:
                        _ = model(pixel_values.to(model.device), return_exit_outputs=True)
                    except TypeError as e:
                        from loguru import logger

                        logger.warning(
                            "Model forward does not support return_exit_outputs=True; falling back to plain forward. "
                            "This may disable exit_here/continue histogram grouping. model={} error={} ",
                            type(model).__name__,
                            str(e),
                        )
                        _ = model(pixel_values.to(model.device))
            act_hist = act_collector.get_histogram_data()
            n_exit_here = sum(1 for k in act_hist.keys() if k.endswith("__exit_here"))
            n_continue = sum(1 for k in act_hist.keys() if k.endswith("__continue"))
            from loguru import logger

            logger.info(
                "Histogram auto-collection: activation_hists={} exit_here={} continue={} ",
                len(act_hist),
                n_exit_here,
                n_continue,
            )
            if n_exit_here == 0 and n_continue == 0 and len(act_hist) > 0:
                sample_keys = list(act_hist.keys())[:12]
                n_highway = sum(1 for k in act_hist.keys() if "highway" in k)
                n_encoder_layer = sum(1 for k in act_hist.keys() if "encoder_layer_" in k or "encoder_layers_" in k)
                logger.warning(
                    "Histogram auto-collection: no '__exit_here/__continue' keys were produced. "
                    "Sample keys (first 12)={} | contains_highway={} contains_encoder_layer={} ",
                    sample_keys,
                    int(n_highway),
                    int(n_encoder_layer),
            )
            histogram_data.update(act_hist)

            histogram_data.update(collect_weight_histogram_data(model, float_bins=64, sample_rate=0.02))
        except Exception as e:
            from loguru import logger

            logger.warning(
                "Histogram auto-collection failed; report will be generated without histograms. error={}",
                str(e),
            )
            histogram_data = None
        finally:
            if act_collector is not None:
                try:
                    act_collector.detach()
                except Exception as exc:
                    from loguru import logger

                    logger.debug("Failed to detach histogram collector. error={}", str(exc))

    data = collect_visualization_data(
        trainer=trainer,
        stage_name=stage_name,
        sqnr_metrics=sqnr_metrics,
        simulation_results=simulation_results,
        bitwidth_distribution=bitwidth_distribution,
        target_accuracy=target_accuracy,
        phase=phase,
        histogram_data=histogram_data,
    )

    if before_train_data is not None:
        data.comparison_data = before_train_data

    report = QuantVisualizationReport(data)
    output_path = os.path.join(output_dir, "visualization", f"{stage_name}_{phase}_report.html")
    report.generate_html(output_path)

    from loguru import logger

    logger.info(f"Generated visualization report: {output_path}")

    return output_path
