import gc
from pathlib import Path
import time
import csv
from config import get_models
import random
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping 
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import categorical_crossentropy
from tensorflow.keras.metrics import categorical_accuracy
import tensorflow as tf
import numpy as np
from collections import defaultdict
import config as config
import tools as mytools
import model_factory as factory
from sklearn.model_selection import train_test_split
from utility import plot_iq_constellations, save_classification_report_and_cm

from fixed_prepare_data import PrepareData
tf.keras.mixed_precision.set_global_policy('float32')

NUM_CLASSES = 3
TRAIN_VAL_SPLIT = 1 / 9  # 80-10-10 overall when combined with 90-10 train/test split
#FINETUNE_PERCENTS = tuple(range(10, 81, 10))
FINETUNE_PERCENTS = [1,5,10,20,30,40,50,60,70,80]
RANDOM_SEED = 123


def summarize_history_metrics(history):
    history_dict = history.history if hasattr(history, "history") else {}
    if not history_dict:
        return {
            "train_accuracy": float("nan"),
            "train_loss": float("nan"),
            "val_accuracy": float("nan"),
            "val_loss": float("nan"),
            "best_epoch": -1,
        }

    train_acc_key = "categorical_accuracy" if "categorical_accuracy" in history_dict else None
    if train_acc_key is None:
        for k in history_dict:
            if "accuracy" in k and not k.startswith("val_"):
                train_acc_key = k
                break

    val_acc_key = "val_categorical_accuracy" if "val_categorical_accuracy" in history_dict else None
    if val_acc_key is None:
        for k in history_dict:
            if k.startswith("val_") and "accuracy" in k:
                val_acc_key = k
                break

    val_loss_key = "val_loss" if "val_loss" in history_dict else None
    train_loss_key = "loss" if "loss" in history_dict else None

    if val_acc_key is not None and len(history_dict[val_acc_key]) > 0:
        best_epoch = int(np.argmax(history_dict[val_acc_key]))
    elif val_loss_key is not None and len(history_dict[val_loss_key]) > 0:
        best_epoch = int(np.argmin(history_dict[val_loss_key]))
    else:
        best_epoch = len(next(iter(history_dict.values()))) - 1

    return {
        "train_accuracy": float(history_dict[train_acc_key][best_epoch]) if train_acc_key else float("nan"),
        "train_loss": float(history_dict[train_loss_key][best_epoch]) if train_loss_key else float("nan"),
        "val_accuracy": float(history_dict[val_acc_key][best_epoch]) if val_acc_key else float("nan"),
        "val_loss": float(history_dict[val_loss_key][best_epoch]) if val_loss_key else float("nan"),
        "best_epoch": best_epoch,
    }


def print_rich_metrics_table(baseline_metrics: dict, tune_results: list[dict]):
    rows = [baseline_metrics] + tune_results
    title = "Baseline + Finetuned Metrics (Tune Test Split)"

    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title=title)
        table.add_column("Model")
        table.add_column("Finetune %", justify="right")
        table.add_column("Train Acc", justify="right")
        table.add_column("Train Loss", justify="right")
        table.add_column("Val Acc", justify="right")
        table.add_column("Val Loss", justify="right")
        table.add_column("Tune Test Acc", justify="right")
        table.add_column("Tune Test Loss", justify="right")

        for row in rows:
            table.add_row(
                row["model_label"],
                str(row["percent"]),
                f"{row['train_accuracy']:.4f}",
                f"{row['train_loss']:.4f}",
                f"{row['val_accuracy']:.4f}",
                f"{row['val_loss']:.4f}",
                f"{row['test_accuracy']:.4f}",
                f"{row['test_loss']:.4f}",
            )

        Console().print(table)
    except Exception:
        print(title)
        print("Model | Finetune % | Train Acc | Train Loss | Val Acc | Val Loss | Tune Test Acc | Tune Test Loss")
        for row in rows:
            print(
                f"{row['model_label']} | {row['percent']} | "
                f"{row['train_accuracy']:.4f} | {row['train_loss']:.4f} | "
                f"{row['val_accuracy']:.4f} | {row['val_loss']:.4f} | "
                f"{row['test_accuracy']:.4f} | {row['test_loss']:.4f}"
            )


def reshapeData(data):
    sample_size = data.shape[0]
    data = data.reshape(sample_size, 1, data.shape[1], 2)
    return data


def shuffleData(X, y):
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
    assert (X.shape[0] == y.shape[0])

    # pair up
    tupList = []
    for i in range(y.shape[0]):
        if 2 == len(X.shape):
            tmp_tuple = (X[i, :], y[i])
        elif 1 == len(X.shape):
            tmp_tuple = (X[i], y[i])
        elif 3 == len(X.shape):
            tmp_tuple = (X[i, :, :], y[i])
        else:
            raise ValueError('data shape {} not supported yet'.format(X.shape))
        tupList.append(tmp_tuple)

    random.shuffle(tupList)
    X, y = [], []
    for i in range(len(tupList)):
        X.append(tupList[i][0])
        y.append(tupList[i][1])

    X = np.array(X)
    y = np.array(y)
    return X, y


class TunableModel():
    def __init__(self,  _args, base_model_path: Path):
        base_model_path.mkdir(parents=True, exist_ok=True)

        self.orig_model_path = base_model_path.joinpath("vanilla.keras") 
        self.orig_weights_path = base_model_path.joinpath("vanilla.weights.h5")
        self.base_model_path = base_model_path

        self.batch_size = _args.batch_size
        self.train_epochs = _args.epochs

        self.tuneEpochs = 30
        self.count = 0

        # NOTE: Ryan: THis is a necesary evil due to how models are created
        self.args = _args


    def create_model(self):

        _model = factory.create_model(self.args)

        metric_list = [categorical_accuracy]

        optimizer = AdamW(
            learning_rate=self.args.learning_rate,
            weight_decay=1e-4,
        )

        _model.compile(loss=categorical_crossentropy, optimizer=optimizer, metrics=metric_list)
        return _model

    def train(self, x_train, y_train, x_test, y_test, report_dir: Path ):
        """
        """

        _model = self.create_model()
        print('Fitting model...')
        checkpointer = ModelCheckpoint(filepath=str(self.orig_weights_path.absolute()),
                                       monitor='val_categorical_accuracy', 
                                       save_best_only=True,
                                       mode='max',
                                       save_weights_only=True)

        early_stopper = EarlyStopping(monitor='val_categorical_accuracy', mode='max', patience=10)
        call_back_list = [checkpointer, early_stopper]
        start = time.time()

        train_x, val_x, train_y, val_y = train_test_split(x_train, y_train, test_size=TRAIN_VAL_SPLIT, shuffle=True, random_state=RANDOM_SEED)

        history = _model.fit(train_x, train_y,
                             batch_size=self.batch_size,
                             epochs=self.train_epochs,
                             callbacks=call_back_list,
                             validation_data=(val_x, val_y),
                             shuffle=True)

        end = time.time()
        time_last = end - start

        print('Testing with best model...')
        _model.load_weights(self.orig_weights_path)
        _model.save(self.orig_model_path)
        score, acc = _model.evaluate(x_test, y_test, batch_size=self.batch_size)

        save_classification_report_and_cm(
            _model,
            x_train,
            y_train,
            report_dir,
            class_names=["Loc1", "Loc2", "Loc3"],
            report_filename="vanill_train_classification_report.txt",
        )
        save_classification_report_and_cm(
            _model,
            x_test,
            y_test,
            report_dir,
            class_names=["Loc1", "Loc2", "Loc3"],
            report_filename="vanilla_test_classification_report.txt",
        )
        fit_summary = summarize_history_metrics(history)
        return acc, score, time_last, fit_summary

    def tune_the_model(self, x_train, y_train, x_val, y_val, tuned_weights_path: Path, tuned_model_path: Path):

        old_model = load_model(self.orig_model_path, compile=False)
        new_model = self.create_model()

        lay_num = len(new_model.layers) - 3
        for l1, l2 in zip(new_model.layers[:lay_num], old_model.layers[:lay_num]):
            l1.set_weights(l2.get_weights())
            l1.trainable = False

        print('Fitting model...')
        checkpointer = ModelCheckpoint(filepath=str(tuned_weights_path.absolute()),
                                       monitor='val_categorical_accuracy',
                                       save_best_only=True,
                                       mode='max',
                                       save_weights_only=True)
        early_stopper = EarlyStopping(monitor='val_categorical_accuracy', mode='max', patience=10)
        call_back_list = [checkpointer, early_stopper]

        history = new_model.fit(x_train, y_train,
                                batch_size=self.batch_size,
                                epochs=self.tuneEpochs,
                                callbacks=call_back_list,
                                validation_data=(x_val, y_val))

        new_model.load_weights(tuned_weights_path)
        new_model.save(tuned_model_path)

        fit_summary = summarize_history_metrics(history)
        return new_model, fit_summary

    def test_close(self, new_model, x_test, y_test, report_dir: Path, report_filename: str):
        from utility import class_ranks
        self.count += 1

        print('Testing with best model...')
        score, acc  = new_model.evaluate(x_test, y_test, batch_size=self.batch_size)
        predicted_labels = new_model.predict(x_test)
        self.args.finetune_predicted_labels, self.args.finetune_true_labels = predicted_labels, y_test

        y = list()
        for i in y_test:
            y.append(np.argmax(i))
        ranks = class_ranks(new_model, x_test, y, self.args.class_size, preds=None)

        self.args.finetune_channel_rank = np.array(ranks)
        self.args.finetune_accuracy,  self.args.finetune_score = acc, score

        save_classification_report_and_cm(
            new_model,
            x_test,
            y_test,
            report_dir,
            class_names=["Loc1", "Loc2", "Loc3"],
            report_filename=report_filename,
        )

        return acc, score 

    def tune(self, x_train_pool, y_train_pool, x_val, y_val, x_test, y_test, report_dir: Path, full_finetune_size: int):
        self.input_shape = self.args.input_shape

        x_train_pool = np.asarray(x_train_pool)
        y_train_pool = np.asarray(y_train_pool)
        shuffled_idx = np.random.default_rng(RANDOM_SEED).permutation(x_train_pool.shape[0])
        x_train_pool = x_train_pool[shuffled_idx]
        y_train_pool = y_train_pool[shuffled_idx]

        tune_results = []

        for percent in FINETUNE_PERCENTS:
            subset_size = int(round((percent / 100.0) * full_finetune_size))
            subset_size = min(x_train_pool.shape[0], max(1, subset_size))
            subset_x = x_train_pool[:subset_size]
            subset_y = y_train_pool[:subset_size]

            tuned_model_path = self.base_model_path.joinpath(f"tuned_{percent:02d}pct.keras")
            tuned_weights_path = self.base_model_path.joinpath(f"tuned_{percent:02d}pct.weights.h5")

            print('----------------------------------')
            print(f"Fine-tuning model with {percent}% of finetune dataset ({subset_size} samples)")
            print('----------------------------------')
            tune_start = time.time()
            new_model, fit_summary = self.tune_the_model(subset_x, subset_y, x_val, y_val, tuned_weights_path, tuned_model_path)
            tune_time_sec = time.time() - tune_start
            report_filename = f"finetune_{percent:02d}pct_test_classification_report.txt"
            acc, loss = self.test_close(new_model, x_test, y_test, report_dir, report_filename)

            tune_results.append({
                "model_label": f"finetuned_{percent:02d}pct",
                "percent": percent,
                "train_samples": subset_size,
                "sample_number": subset_size,
                "tune_time_sec": float(tune_time_sec),
                "train_accuracy": fit_summary["train_accuracy"],
                "train_loss": fit_summary["train_loss"],
                "val_accuracy": fit_summary["val_accuracy"],
                "val_loss": fit_summary["val_loss"],
                "test_accuracy": float(acc),
                "test_loss": float(loss),
                "model_path": str(tuned_model_path),
                "report_path": str(report_dir.joinpath(report_filename)),
            })

        return tune_results

    def evaluate_baseline_on_subset(self, x_subset, y_subset):
        model = self.create_model()
        model.load_weights(self.orig_weights_path)
        score, acc = model.evaluate(x_subset, y_subset, batch_size=self.batch_size)
        return float(acc), float(score)


def save_aggregate_tune_results(report_dir: Path, baseline_metrics: dict, tune_results: list[dict]):
    report_path = report_dir.joinpath("finetune_sweep_aggregate_test_report.txt")
    csv_path = report_dir.joinpath("finetune_sweep_metrics.csv")
    plot_path = report_dir.joinpath("finetune_sweep_accuracy_loss.png")
    markdown_path = report_dir.joinpath("finetune_sweep_comparison.md")

    with report_path.open("w", encoding="utf-8") as f:
        f.write("Baseline evaluation on finetune test split (fixed 10%):\n")
        f.write(f"test_accuracy: {baseline_metrics['test_accuracy']:.6f}\n")
        f.write(f"test_loss: {baseline_metrics['test_loss']:.6f}\n")
        f.write(f"train_time_sec: {baseline_metrics['train_time_sec']:.2f}\n\n")
        f.write(
            "One-off baseline test accuracy on train dataset test subset: "
            f"{baseline_metrics['train_subset_test_accuracy']:.6f}\n\n"
        )
        f.write("Fine-tuned model sweep on fixed finetune test split:\n")
        for row in tune_results:
            f.write(
                f"{row['percent']:>2}% | samples={row['train_samples']} | "
                f"train_acc={row['train_accuracy']:.6f} | train_loss={row['train_loss']:.6f} | "
                f"val_acc={row['val_accuracy']:.6f} | val_loss={row['val_loss']:.6f} | "
                f"test_acc={row['test_accuracy']:.6f} | test_loss={row['test_loss']:.6f} | "
                f"model={row['model_path']} | report={row['report_path']}\n"
            )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model_label",
                "percent",
                "train_samples",
                "sample_number",
                "tune_time_sec",
                "train_accuracy",
                "train_loss",
                "val_accuracy",
                "val_loss",
                "test_accuracy",
                "test_loss",
                "model_path",
                "report_path",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "model_label": baseline_metrics["model_label"],
            "percent": baseline_metrics["percent"],
            "train_samples": baseline_metrics["train_samples"],
            "sample_number": baseline_metrics["sample_number"],
            "tune_time_sec": baseline_metrics["tune_time_sec"],
            "train_accuracy": baseline_metrics["train_accuracy"],
            "train_loss": baseline_metrics["train_loss"],
            "val_accuracy": baseline_metrics["val_accuracy"],
            "val_loss": baseline_metrics["val_loss"],
            "test_accuracy": baseline_metrics["test_accuracy"],
            "test_loss": baseline_metrics["test_loss"],
            "model_path": baseline_metrics["model_path"],
            "report_path": baseline_metrics["report_path"],
        })
        writer.writerows(tune_results)

    with markdown_path.open("w", encoding="utf-8") as f:
        f.write("# Finetune Comparison Report\n\n")
        f.write("Baseline and finetuned models evaluated on the same fixed 10% tune test split.\n\n")
        f.write(
            "One-off baseline accuracy on train dataset test subset: "
            f"{baseline_metrics['train_subset_test_accuracy']:.6f}\n\n"
        )
        f.write("| Model | Finetune % | Sample Number | TuneTime (sec) | Train Acc | Train Loss | Val Acc | Val Loss | Tune Test Acc | Tune Test Loss |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")

        baseline_row = (
            f"| {baseline_metrics['model_label']} | {baseline_metrics['percent']} | {baseline_metrics['sample_number']} | "
            f"{baseline_metrics['tune_time_sec']:.2f} | "
            f"{baseline_metrics['train_accuracy']:.6f} | {baseline_metrics['train_loss']:.6f} | "
            f"{baseline_metrics['val_accuracy']:.6f} | {baseline_metrics['val_loss']:.6f} | "
            f"{baseline_metrics['test_accuracy']:.6f} | {baseline_metrics['test_loss']:.6f} |\n"
        )
        f.write(baseline_row)

        for row in tune_results:
            f.write(
                f"| {row['model_label']} | {row['percent']} | {row['sample_number']} | "
                f"{row['tune_time_sec']:.2f} | "
                f"{row['train_accuracy']:.6f} | {row['train_loss']:.6f} | "
                f"{row['val_accuracy']:.6f} | {row['val_loss']:.6f} | "
                f"{row['test_accuracy']:.6f} | {row['test_loss']:.6f} |\n"
            )

    print_rich_metrics_table(baseline_metrics, tune_results)
    print(
        'One-off baseline accuracy on "train" dataset test subset '
        f"(train split holdout): {baseline_metrics['train_subset_test_accuracy']:.6f}"
    )

    try:
        import matplotlib.pyplot as plt

        percents = [row["percent"] for row in tune_results]
        accuracies = [row["test_accuracy"] for row in tune_results]
        losses = [row["test_loss"] for row in tune_results]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(percents, accuracies, marker="o")
        ax1.set_title("Test Accuracy vs Finetune Percent")
        ax1.set_xlabel("Finetune Percent (%)")
        ax1.set_ylabel("Accuracy")
        ax1.grid(True, alpha=0.3)

        ax2.plot(percents, losses, marker="o", color="tab:red")
        ax2.set_title("Test Loss vs Finetune Percent")
        ax2.set_xlabel("Finetune Percent (%)")
        ax2.set_ylabel("Loss")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close(fig)
    except Exception as exc:
        print(f"Unable to create aggregate plot at {plot_path}: {exc}")

def load_data(cfg_args, normalize, split_ratio, input_dir, plot_out:Path | None = None):

    # PRepare dat is still pretty cursed
    pre_data = PrepareData(cfg_args)
    dataset = pre_data.load_data(split_ratio, normalize, input_dir)

    train_x = dataset.train_inp
    train_y = dataset.train_lbl
    test_x = dataset.test_inp
    test_y = dataset.test_lbl

    if plot_out is not None:
        plt = plot_iq_constellations(train_x, train_y) 
        plt.savefig(plot_out)

    if cfg_args.D2:
        input_shape = (train_x.shape[1], train_x.shape[2], train_x.shape[3])
    else:
        input_shape = (1, train_x.shape[1], train_x.shape[2])

    return train_x, train_y, test_x, test_y, input_shape, dataset


def main(_args):
    """
    A recamp impl.

    1. Train the base model on training dataset.
    2. Split finetune dataset into 80/10/10: pool/validation/test.
    3. Evaluate baseline and all finetuned models on the same fixed finetune 10% test split.
    4. Finetune eight models using 10%-80% of finetune data, in 10% increments.
    """
    output_dir = Path(_args.output_dir).joinpath(f"results_model_{_args.model}")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = output_dir.joinpath(_args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    base_model_path = output_dir.joinpath("checkpoints")
    _model = TunableModel(_args, base_model_path)

    print('----------------------------------')
    print(f"Training the original model on datatset {_args.train_dir}")
    print('----------------------------------')
    train_split = {'train': 0.9, 'test': 0.1}
    x_train, y_train, _train_holdout_x, _train_holdout_y, _args.input_shape, _ = load_data(_args, True, train_split, _args.train_dir)

    tune_split = {'train': 0.9, 'test': 0.1}
    x_tune_90, y_tune_90, x_tune_test, y_tune_test, _args.input_shape, _ = load_data(_args, True, tune_split, _args.tune_dir)

    x_tune_train_pool, x_tune_val, y_tune_train_pool, y_tune_val = train_test_split(
        x_tune_90,
        y_tune_90,
        test_size=TRAIN_VAL_SPLIT,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    full_finetune_size = x_tune_90.shape[0] + x_tune_test.shape[0]
    baseline_train_samples = int(x_train.shape[0])

    _args.class_size = NUM_CLASSES
    baseline_acc, baseline_loss, baseline_train_time, baseline_fit_summary = _model.train(x_train, y_train, x_tune_test, y_tune_test, report_dir)
    train_subset_acc, train_subset_loss = _model.evaluate_baseline_on_subset(_train_holdout_x, _train_holdout_y)

    del x_train, y_train, _train_holdout_x, _train_holdout_y

    _args.class_size = NUM_CLASSES
    tune_results = _model.tune(
        x_tune_train_pool,
        y_tune_train_pool,
        x_tune_val,
        y_tune_val,
        x_tune_test,
        y_tune_test,
        report_dir,
        full_finetune_size,
    )

    save_aggregate_tune_results(
        report_dir,
        baseline_metrics={
            "model_label": "baseline",
            "percent": 0,
            "train_samples": baseline_train_samples,
            "sample_number": 0,
            "tune_time_sec": 0.0,
            "train_accuracy": baseline_fit_summary["train_accuracy"],
            "train_loss": baseline_fit_summary["train_loss"],
            "val_accuracy": baseline_fit_summary["val_accuracy"],
            "val_loss": baseline_fit_summary["val_loss"],
            "test_accuracy": baseline_acc,
            "test_loss": baseline_loss,
            "train_time_sec": baseline_train_time,
            "train_subset_test_accuracy": train_subset_acc,
            "train_subset_test_loss": train_subset_loss,
            "model_path": str(_model.orig_model_path),
            "report_path": str(report_dir.joinpath("vanilla_test_classification_report.txt")),
        },
        tune_results=tune_results,
    )

    return

def test_distances(_args):

    #TODO: Ryan: Im being bad an hardcoding CHANGEME 
    #models = [ "resnet18", "resnet50"]

    for model in get_models():
        _args.model = model
        
        main(_args)
        gc.collect()
        tf.keras.backend.clear_session()
    return

if __name__ == "__main__":

    args, _ = config.get_args()

    args.class_size = NUM_CLASSES
    args.interpolate = False

    test_distances(args)
