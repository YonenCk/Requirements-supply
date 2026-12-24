

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
STOCKS = ("amazon", "apple", "intel", "microsoft")
VARIABLES = (
    "Open", "High", "Low", "Close", "Volume", "rsi", "macd",
    "macd_signal", "vix", "daily_sentiment_score",
)
FEATURES = [f"{variable}_{stock}" for variable in VARIABLES for stock in STOCKS]
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
EPOCHS = 50
BATCH_SIZE = 16


def load_panel(path):
    """Preserve the historical 40-column input order and one-day sequence."""
    data = pd.read_csv(path, parse_dates=["date"])
    dates = data["date"]
    if not dates.is_monotonic_increasing or not dates.is_unique or dates.isna().any():
        raise ValueError("Expected one row per trading date in chronological order.")
    features = data[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("Input features must be finite.")
    targets = {}
    for stock in STOCKS:
        labels = data[f"{stock}_target"].to_numpy(dtype=np.float32)
        if not np.array_equal(labels[:-1], np.diff(data[f"Close_{stock}"]) > 0):
            raise ValueError(f"Next-day labels disagree with closing prices for {stock}.")
        targets[stock] = labels

    train_end = int(len(data) * TRAIN_FRACTION)
    validation_end = int(len(data) * (TRAIN_FRACTION + VALIDATION_FRACTION))
    partitions = (slice(0, train_end), slice(train_end, validation_end), slice(validation_end, None))
    for label, part in zip(("Training", "Validation", "Test"), partitions):
        days = dates.iloc[part]
        print(f"{label}: {len(days)} dates, {days.iloc[0]:%Y-%m-%d} to {days.iloc[-1]:%Y-%m-%d}")
    return features[:, None, :], targets, dates, partitions


def standardize(features, train_set, directory):
    """Fit one z-score transform per feature on training dates only."""
    training = features[train_set, 0, :]
    mean = training.mean(axis=0)
    std = training.std(axis=0, ddof=0)
    scale = np.where(std == 0, 1.0, std)
    scaled = ((features - mean) / scale).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Non-finite values after standardization.")
    pd.DataFrame({"feature": FEATURES, "mean": mean, "std": std, "scale": scale}).to_csv(
        directory / "scaler.csv", index=False
    )
    return scaled


def build_model():
    inputs = keras.Input(shape=(1, len(FEATURES)))
    hidden = keras.layers.Bidirectional(keras.layers.LSTM(32, return_sequences=True))(inputs)
    hidden = keras.layers.LSTM(16)(hidden)
    hidden = keras.layers.Dropout(0.1)(hidden)
    outputs = [keras.layers.Dense(1, activation="sigmoid", name=s)(hidden) for s in STOCKS]
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics={s: classification_metrics() for s in STOCKS},
    )
    return model


def classification_metrics():
    return ["accuracy", keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="recall"),
            keras.metrics.Precision(name="precision")]


def plot_history(history, stock, prefix, accuracy, directory):
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric in zip(axes, ("loss", "accuracy")):
        ax.plot(epochs, history[prefix + metric], label="Training")
        ax.plot(epochs, history["val_" + prefix + metric], "--", label="Validation")
        if metric == "accuracy":
            ax.axhline(accuracy, color="green", linestyle=":", label=f"Test: {accuracy:.3f}")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=f"{stock.title()} {metric}")
        ax.legend()
    fig.savefig(directory / f"{stock}_training.png", dpi=180)
    plt.close(fig)


def train(features, targets, dates, partitions, directory, tensorboard):
    train_set, val_set, test_set = partitions
    name = "joint"
    model = build_model()
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            directory / f"{name}_best.keras", monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.6, patience=5, min_lr=1e-4
        ),
    ]
    if tensorboard:
        callbacks.append(keras.callbacks.TensorBoard(log_dir=str(directory / "logs" / name),
                                                     histogram_freq=1))

    def labels(part):
        return [targets[s][part] for s in STOCKS]

    history = model.fit(
        features[train_set], labels(train_set),
        validation_data=(features[val_set], labels(val_set)),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2,
    ).history
    pd.DataFrame(history).to_csv(directory / f"{name}_history.csv", index=False)
    # The original protocol evaluates the last epoch, independently of the best checkpoint.
    model.save(directory / f"{name}_final.keras")
    probabilities = model(features[test_set], training=False)
    predictions = []
    for company, output in zip(STOCKS, probabilities):
        predictions.append(pd.DataFrame({
            "date": dates.iloc[test_set].to_numpy(),
            "stock": company,
            "actual": targets[company][test_set],
            "probability": output.numpy().ravel(),
            "prediction": (output.numpy().ravel() > 0.5).astype(int),
        }))
    # The last stored label cannot be checked without the following trading day's close.
    verified = slice(test_set.start, len(dates) - 1)
    scores = []
    for scope, part in (("verified", verified), ("original", test_set)):
        metrics = model.evaluate(features[part], labels(part), verbose=0, return_dict=True)
        for company in STOCKS:
            prefix = company + "_"
            row = {"stock": company, "scope": scope, "dates": len(dates.iloc[part])}
            for key in ("accuracy", "auc", "precision", "recall"):
                row[key] = metrics[prefix + key]
            scores.append(row)
            if scope == "verified":
                plot_history(history, company, prefix, row["accuracy"], directory)
    return model, pd.concat(predictions), pd.DataFrame(scores)


def plot_correlations(path, directory):
    data = pd.read_csv(path)
    for stock in STOCKS:
        values = data[[f"{key}_{stock}" for key in VARIABLES] + [f"{stock}_target"]]
        corr = values.corr().to_numpy()
        labels = [*VARIABLES, "target"]
        fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(f"{stock.title()} correlations")
        for (i, j), value in np.ndenumerate(corr):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.7 else "black")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.savefig(directory / f"{stock}_correlations.png", dpi=180)
        plt.close(fig)


def explain(model, training, test, directory):
    """Explain the first 20 test dates relative to the first 50 training dates."""
    import shap

    background = training[:50, 0, :]
    samples = test[:20, 0, :]
    for stock in STOCKS:
        head = keras.Model(model.input, model.get_layer(stock).output)

        def predict(values):
            return head(values[:, None, :], training=False).numpy().ravel()

        explainer = shap.KernelExplainer(predict, background)
        values = np.asarray(explainer.shap_values(samples, nsamples=100))
        pd.DataFrame(values, columns=FEATURES).to_csv(directory / f"{stock}_shap.csv", index=False)
        shap.summary_plot(values, samples, feature_names=FEATURES, show=False)
        plt.savefig(directory / f"{stock}_shap.png", dpi=180, bbox_inches="tight")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "final_merged_to_wide_cleaned.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "bilstm_results_zscore_602020")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--shap", action="store_true", help="Run Kernel SHAP for all four outputs.")
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    directory = args.output / "joint" / f"seed_{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    features, targets, dates, partitions = load_panel(args.data)
    features = standardize(features, partitions[0], directory)
    model, predictions, scores = train(features, targets, dates, partitions, directory, args.tensorboard)
    predictions["verified"] = predictions.date < dates.iloc[-1]
    predictions.to_csv(directory / "predictions.csv", index=False)
    scores.to_csv(directory / "metrics.csv", index=False)
    print(scores.to_string(index=False))
    print(f"Results: {directory}")
    plot_correlations(args.data, directory)
    if args.shap:
        explain(model, features[partitions[0]], features[partitions[2]], directory)


if __name__ == "__main__":
    main()
