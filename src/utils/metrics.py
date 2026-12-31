import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import interpolate


def _accuracy(predictions, references):
    predictions = np.asarray(predictions)
    references = np.asarray(references)
    if references.size == 0:
        return {"accuracy": 0.0}
    return {"accuracy": float(np.mean(predictions == references))}


class _AccuracyMetric:
    def compute(self, predictions, references):
        return _accuracy(predictions, references)


def get_accuracy_metric():
    return _AccuracyMetric()


def acc_metrics(p):
    if isinstance(p.predictions, tuple):
        logits = p.predictions[0] if len(p.predictions) > 0 else p.predictions
    else:
        logits = p.predictions
    return _accuracy(predictions=np.argmax(logits, axis=1), references=p.label_ids)


def compute_metrics(p):
    metric = get_accuracy_metric()
    if isinstance(p.predictions, tuple):
        logits = p.predictions[0] if len(p.predictions) > 0 else p.predictions
    else:
        logits = p.predictions

    preds = np.argmax(logits, axis=1)
    result = metric.compute(predictions=preds, references=p.label_ids)

    if hasattr(p, "metrics_prefix") and p.metrics_prefix:
        result = {f"{p.metrics_prefix}_{k}": v for k, v in result.items()}

    return result


def compute_metrics_with_exits(p, num_exits=1):
    metric = get_accuracy_metric()
    result = {}

    main_preds = np.argmax(p.predictions[0], axis=1)
    result["accuracy"] = metric.compute(predictions=main_preds, references=p.label_ids)["accuracy"]

    for i in range(num_exits):
        if i + 1 < len(p.predictions):
            exit_preds = np.argmax(p.predictions[i + 1], axis=1)
            exit_accuracy = metric.compute(predictions=exit_preds, references=p.label_ids)["accuracy"]
            result[f"exit_{i + 1}_accuracy"] = exit_accuracy

    return result


def plot_curve(
    x_values,
    y_values,
    x_label: str,
    plot_title: str,
    save_path: str,
    y_label: str = "Accuracy",
    xlim: tuple = None,
    ylim: tuple = None,
    log_x_axis: bool = False,
):
    original_x = np.array(x_values)
    original_y = np.array(y_values)

    if original_x.size == 0 or original_y.size == 0:
        return [], []

    sorted_indices = np.argsort(original_x)
    x_sorted = original_x[sorted_indices]
    y_sorted = original_y[sorted_indices]

    unique_x_for_interp, unique_indices = np.unique(x_sorted, return_index=True)
    unique_y_for_interp = y_sorted[unique_indices]

    if len(unique_x_for_interp) == 0:
        return [], []

    x_interp, y_interp = None, None

    if len(unique_x_for_interp) == 1:
        x_interp = np.array([unique_x_for_interp[0]])
        y_interp = np.array([unique_y_for_interp[0]])
    else:
        if len(unique_x_for_interp) <= 3:
            f_interp = interpolate.interp1d(
                unique_x_for_interp, unique_y_for_interp, kind="linear", fill_value="extrapolate"
            )
        else:
            f_interp = interpolate.pchip(unique_x_for_interp, unique_y_for_interp)

        x_interp = np.linspace(unique_x_for_interp.min(), unique_x_for_interp.max(), num=1000, endpoint=True)
        y_interp = f_interp(x_interp)

    sns.set(style="whitegrid")
    plt.figure(figsize=(10, 6))

    if log_x_axis:
        plt.semilogx(x_interp, y_interp, "-", linewidth=2)
        plt.grid(True, which="both", ls="-")
    else:
        plt.plot(x_interp, y_interp, "-", linewidth=2)
        plt.grid(True)

    plt.scatter(original_x, original_y, color="red", s=10)

    if xlim:
        plt.xlim(*xlim)
    if ylim:
        plt.ylim(*ylim)

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(plot_title)

    plt.savefig(save_path)
    plt.close()

    return x_interp.tolist(), y_interp.tolist()
