import model_factory as factory
import config as config
import warnings
from utility import plot_iq_constellations, save_classification_report_and_cm 
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Any

from tensorflow.keras.optimizers import Adam, AdamW
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import categorical_crossentropy
from tensorflow.keras.metrics import categorical_accuracy 
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import tensorflow as tf

from fixed_prepare_data import PrepareData, DataSplits

#from back_fixed_prepare_data import PrepareData


import time
from dataclasses import dataclass


@dataclass
class ExperimentParams:
    checkpoint_dir : Path
    output_dir : Path
    model_dir : Path
    filter_method : str | None
    apply_filter : bool
    model : Any
    batch_size: int
    epochs: int
    val_split: float
    verbose: int = 0


#TODO: RYAN: I added this to clean up the scripts, once I figure out the correct 
#           types used in this progrtam I need to remove the Any type as thats 
#           bad practice
@dataclass
class Results:
    history: Any | None = None
    loss: Any | None = None
    acc: Any | None = None


def get_class_names(y_data):
    num_class = y_data.shape[1] if y_data.ndim > 1 else int(np.max(y_data)) + 1
    return [f"Loc{i + 1}" for i in range(num_class)]


def accumulate_ranks(preds, num_class, target):

    trace_num = preds.shape[0]
    rank = []
    scores = np.zeros(num_class)

    for i in range(trace_num):
        scores += preds[i]
        r = np.argsort(scores)[::-1]
        rank.append(np.where(r == target)[0][0])

    return rank


def class_ranks(model, testX, testY, num_class, preds=None):
    ranks = []
    testY = np.array(testY)

    print(f"text x shape: {testX.shape}")
    for i in range(num_class):
        ids = np.where(testY == i)
        if ids[0].size == 0:
            continue

        if preds is None:
            OneClsData = np.take(testX, ids, axis=0)
            print(f" ONE CLASS DATA shape: {OneClsData.shape}")

            OneClsData = np.squeeze(OneClsData, axis=0)
            print(f" ONE CLASS DATA shape post squeeze: {OneClsData.shape}")

            OneClsPreds = model.predict(OneClsData, verbose=1)
        else:
            OneClsPreds = np.take(preds, ids, axis=0)

        OneCls_rank = accumulate_ranks(np.squeeze(OneClsPreds), num_class, i)
        ranks.append(OneCls_rank)

    return ranks


def save_rank_plot(model, x_test, y_test, report_dir: Path, plot_filename: str, num_class, class_names=None):

    y_labels = np.argmax(y_test, axis=1)

    ranks = class_ranks(model, x_test, y_labels, num_class, preds=None)

    fig, ax = plt.subplots(figsize=(12, 7))
    plotted_means = []
    for class_idx, device_ranks in enumerate(ranks):
        if len(device_ranks) == 0:
            continue

        label = class_names[class_idx] if class_names is not None and class_idx < len(class_names) else f"Class {class_idx}"
        trace_idx = np.arange(1, len(device_ranks) + 1)
        mean_rank = float(np.mean(device_ranks))
        plotted_means.append(mean_rank)

        line, = ax.plot(
            trace_idx,
            device_ranks,
            linewidth=1.5,
            label=label,
        )
        ax.hlines(
            mean_rank,
            xmin=1,
            xmax=len(device_ranks),
            colors=line.get_color(),
            linestyles='--',
            linewidth=1.0,
            alpha=0.8,
        )

    if plotted_means:
        ax.plot([], [], color='black', linestyle='--', linewidth=1.0, label='Per-device mean')

    ax.set_xlim(1, max((len(device_ranks) for device_ranks in ranks if len(device_ranks) > 0), default=1))
    plt.yticks(np.arange(0, num_class + 1))
    ax.legend(title='Device', fontsize='small', ncol=2)
    ax.set_xlabel('No. of Test Traces')
    ax.set_ylabel('Rank')
    plt.tight_layout()
    plt.savefig(report_dir.joinpath(plot_filename))
    plt.close()


def evaluate_and_save_outputs(model, x_test, y_test, batch_size, verbose, report_dir: Path, report_filename: str):
    results = model.evaluate(
        x_test,
        y_test,
        batch_size=batch_size,
        verbose=verbose,
    )

    print(f"The results are: {results}")

    class_names = get_class_names(y_test)
    report_dir.mkdir(parents=True, exist_ok=True)
    save_classification_report_and_cm(
        model,
        x_test,
        y_test,
        report_dir,
        class_names=class_names,
        report_filename=report_filename,
    )
    save_rank_plot(
        model,
        x_test,
        y_test,
        report_dir,
        plot_filename="rank_plot.png",
        num_class=len(class_names),
        class_names=class_names,
    )

    return results

def begin_training(_args, train_y, train_x, x_test, y_test, settings:ExperimentParams, report_dir)->Results:

    results = Results()

    checkpoint_path = settings.checkpoint_dir.joinpath( f"best_model_{settings.model}.keras")

    check_pointer = ModelCheckpoint(filepath=str(checkpoint_path),
                                    monitor='val_categorical_accuracy',
                                    verbose=_args.verbose,
                                    save_best_only=True,
                                    mode='max')

    early_stopper = EarlyStopping(monitor='val_categorical_accuracy', mode='max', patience=10)

    cal_back_list = [check_pointer, early_stopper]

    #TODO: RYAN: update all things to use settings
    _args.model = settings.model
    print(f"_ARGS HAS: {_args.model}")
    model = factory.create_model(_args)

    #optimizer = Adam(learning_rate=_args.learning_rate)
    #optimizer = AdamW(learning_rate=_args.learning_rate)

    optimizer = AdamW(
        learning_rate=_args.learning_rate,
        weight_decay=1e-4,
    )

    model.compile(optimizer=optimizer, loss=categorical_crossentropy, metrics=[categorical_accuracy])

    # Print model summary
    model.summary()

    start_time = time.time()
    
    train_x, val_x, train_y, val_y = train_test_split(train_x, train_y, test_size=0.125, shuffle=True, random_state=123)

    print(f"Train x {train_x.shape}")
    print(f"Train y {train_y.shape}")

    print(f"Train x nan count on [:,:,:,0]: {np.sum(np.isnan(train_x[:,:,:,0]))} out of {train_x.shape[0]*train_x.shape[2]}")
    print(f"Train x nan count on [:,:,:,1]: {np.sum(np.isnan(train_x[:,:,:,1]))} out of {train_x.shape[0]*train_x.shape[2]}")
    print(f"Test x nan count: {np.sum(np.isnan(val_x))}")

    # compile the model
    results.history = model.fit(x=train_x, y=train_y, 
                              batch_size=settings.batch_size, 
                              epochs=settings.epochs,
                              verbose=_args.verbose,
                              callbacks=cal_back_list,
                              #validation_split=settings.val_split, 
                                #validation_split=0.125, 
                              validation_data=(val_x, val_y),
                              shuffle=True)

    end_time = time.time()
    execution_time = end_time - start_time
    print("Execution time for {} : {} seconds".format(_args.model, execution_time))

    #TODO: RYAN: Here they save the model trained models dir... but they don't just use the 
    #               best model checkpoint they sav the most recent... I'm going to just no 
    #               do this and reference the best cehckpoint as the model.
    # Save the trained model 
    #filename = os.path.join(trained_models_dir, _args.model)
    #save_path = "{}.keras".format(filename)
    #print("path and name to save the trained mode ", save_path)
    #model.save("{}.keras".format(filename), overwrite=True)

    #TODO: ADD THIS BACK! We should load the best model
    model.load_weights(checkpoint_path)
    print(f"Loaded model from {checkpoint_path}")

    # Test the model
    #results.loss, results.acc = model.evaluate(x_test, y_test, batch_size=_args.batch_size, 
    #                                                verbose=_args.verbose)

    #results= model.evaluate(train_x, train_y, 
    #                        batch_size=_args.batch_size, 
    #                        verbose=_args.verbose)

    #print(f"The results are: {results}")

    results = evaluate_and_save_outputs(
        model,
        x_test,
        y_test,
        batch_size=_args.batch_size,
        verbose=_args.verbose,
        report_dir=report_dir,
        report_filename="classification_report.txt",
    )

    #_args.predictions = predictions # This is used only if _args.valing is true...
    #_args.true_labels = y_val

    # Again neither of these are used.... there is no reason to have them
    #_args.evaluate = False
    #_args.predict = True

    #file_util.generate_files(_args)

    #print('predicted label', predictions)
    #print('True label', y_val)

    return results

def test(_args, x_test, y_test, settings:ExperimentParams, report_dir: Path)->Results:

    results = Results()

    checkpoint_path = settings.checkpoint_dir.joinpath( f"best_model_{settings.model}.keras")


    _args.model = settings.model
    model = load_model(checkpoint_path)
    # Print model summary
    model.summary()

    results = evaluate_and_save_outputs(
        model,
        x_test,
        y_test,
        batch_size=_args.batch_size,
        verbose=_args.verbose,
        report_dir=report_dir,
        report_filename="test_classification_report.txt",
    )

    return results





def load_data(cfg_args, normalize, split_ratio=None, input_dir=None):

    pre_data = PrepareData(cfg_args)

    if split_ratio is None:
        if cfg_args.train:
            split_ratio = {'train': 0.9,  'test': 0.1}
        else:
            split_ratio = {'train': 0.0,  'test': 1.0}

    data_dir = input_dir if input_dir is not None else (cfg_args.train_dir if cfg_args.train else cfg_args.test_dir)
    dataset = pre_data.load_data(split_ratio, normalize, data_dir)

    train_x = dataset.train_inp
    train_y = dataset.train_lbl
    test_x = dataset.test_inp
    test_y = dataset.test_lbl

    print(f"Labels: {np.unique(test_y.argmax(axis=1), return_counts=True)}")

    # normalize the data, with 2 std of the data. 

    # apply normalization to test data

    print(f"Label shape: {train_y.shape}")

    out  = Path(cfg_args.output_dir)
    out.mkdir(exist_ok=True)

    plot_x = train_x if train_x.shape[0] > 0 else test_x
    plot_y = train_y if train_y.shape[0] > 0 else test_y
    if plot_x.shape[0] > 0:
        plt = plot_iq_constellations(plot_x, plot_y)
        plt.savefig(Path(cfg_args.output_dir).joinpath('iq_constellations'))

    #TODO: Ryan: I implemented my own version of data normalization
    #$if cfg_args.normalize:
    #    train_x = pre_data.normalize_data(train_x)

    shape_source = train_x if train_x.shape[0] > 0 else test_x
    if cfg_args.D2:
        input_shape = (shape_source.shape[1], shape_source.shape[2], shape_source.shape[3])
    else:
        input_shape = (1, shape_source.shape[1], shape_source.shape[2])

    return train_x, train_y, test_x, test_y,  input_shape, dataset



def ryan_prepare_models():

    # RYAN: This is an absolute beast of arguments
    args, _ = config.get_args()

    # RYAN: I ahve set this to be vanilla
    filters = config.get_filter_methods()

    model_dir = Path("model_dir")

    #RYAN: TODO: I will be changin this I presume 
    #test_setup ="Same_Rx_Diff_Tx"

    # RYAN:TODO: Okay they had test_setup = "Same_Rx_Diff_Tx"
    # IN this folder there was mutile things, I will have to handle this many things.
    #args.root_dir ="~/Desktop/Indoor/Burnet/Channel_Response/{}/".format(test_setup)

    # TODO: Ryan: Here they just override the args... goodie 
    args.domain = "time_domain"
    args.training = True

    args.D2 = True
       # args.class_size = 3

    #args.activation = 'linear'
    #$args.activation = 'linear'

    args.activation = 'relu'
    #args.activation = 'linear'
    args.interpolate = False


    settings = ExperimentParams(
        checkpoint_dir=Path(""),
        output_dir=Path(""),
        model_dir=model_dir,
        filter_method=None,
        apply_filter=False,
        model=None,
        batch_size = args.batch_size,
        epochs = args.epochs,
        verbose=args.verbose,
        val_split=0.20,
    )


    models = config.get_models()
    warnings.warn("FROM RYAN - I AM OVERRIDEING THE MODELS THEY HARDCOEDDED IN MAIN !!!" )

    #models = ["resnet18", "resnet50", "transformer", "ae_classifier"]
    models = [ "resnet50"]
    #models = [ "resnet101"]

    #models = ["transformer", "ae_classifier"]
    #models = ["ae_classifier"]
    #models = ["transformer"]
    #models = ["resnet1d", "resnet18"]
    #models = ["resnet18"]
    #models = ["resnet18"]
    #models = ["resnet18", "resnet50"]
   # models = ["resnet50"]

    for f in filters:

        # Ryan: So now we are overriding more args.... hmmmmmm
        settings.filter_method = f

        if f == "Vanilla":
            settings.apply_filter = False

        if f != "Vanilla":
            settings.apply_filter = True

        if f == "Butterworth" or f == "Elliptic":
            args.filter_type = "Combined"

        #TODO: Ryan: This absolutey needs better setup...

        # RYAN: Interesting, each filter can get its own model 
        for model in models:

            print(f"WE ARE ON MODEL {model}")

            # Ah so this allows them to iterate over filters, with many models! 
            settings.model = model

            if args.train:
                data_split = {'train': 0.9, 'test': 0.1}
                data_dir = args.train_dir
            else:
                data_split = {'train': 0.0, 'test': 1.0}
                data_dir = args.test_dir

            train_x, train_y, x_test, y_test, input_shape, dataset = load_data(
                args,
                True,
                split_ratio=data_split,
                input_dir=data_dir,
            )

            # plot 

            # Orchestrate input shape
            args.input_shape = input_shape

            settings.output_dir = Path(args.output_dir).joinpath(f"results_model_{settings.model}")

            settings.output_dir.mkdir(parents=True, exist_ok=True)
            settings.checkpoint_dir = settings.output_dir.joinpath("checkpoint")

            print(f"Checkpoint dir: {settings.checkpoint_dir}")
            print(f"Settigns are: {settings}")


            if args.train == True:
                print("================================")
                print("TRAINNNING")
                print("================================")

                report_dir = settings.output_dir.joinpath(args.report_dir)
                res = begin_training(args, dataset.train_lbl, dataset.train_inp, dataset.test_inp, dataset.test_lbl, settings, report_dir)

                print(f"Train size: {train_x.shape}")
                print(f"Test size: {x_test.shape}")
                #print(f"Val size: {dataset.val_inp.shape}")
                print(f"Train type: {train_x.dtype}")
                print(f"The metrics of training were: {res}")
                print(f"The model is: {model}")
                print(f"The dataset used was: {args.root_dir}")
            else:
                print("================================")
                print("TESTINTTTTTTTTTTG")
                print("================================")
                report_dir = settings.output_dir.joinpath(args.report_dir)
                res = test(args, dataset.test_inp, dataset.test_lbl, settings, report_dir)
                print(f"The metrics of testing were: {res}")

    return




if __name__ == "__main__":
    ryan_prepare_models()
