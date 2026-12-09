
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from src import config
from src.model import build_model, unfreeze_for_finetune

# Folder names must be filesystem-safe; "Sea/Lake" -> "Sea_Lake" on disk.
FOLDER_NAME_FOR_CLASS = {cls: cls.replace("/", "_") for cls in config.CLASS_NAMES}


def _check_dataset(data_dir: Path) -> bool:
    missing = [
        cls for cls in config.CLASS_NAMES
        if not (data_dir / FOLDER_NAME_FOR_CLASS[cls]).is_dir()
    ]
    if missing:
        print(f"[train.py] Missing class folders under {data_dir}: {missing}")
        return False
    return True


def count_images_per_class(data_dir: Path) -> dict[str, int]:
    counts = {}
    for cls in config.CLASS_NAMES:
        folder = data_dir / FOLDER_NAME_FOR_CLASS[cls]
        counts[cls] = len(list(folder.glob("*"))) if folder.is_dir() else 0
    return counts


def compute_class_weight(train_dir: Path) -> dict[int, float]:
    """Inverse-frequency class weighting. With some classes (real SAR data,
    ~200+ images) vastly outnumbering others (a handful of real-but-scarce
    images for classes SEN12MS has no equivalent label for), unweighted
    training would essentially ignore the thin classes. Weight_i =
    total / (num_classes * count_i), the standard sklearn-style balanced
    weighting, clipped so a near-empty class can't blow up the loss scale."""
    counts = count_images_per_class(train_dir)
    total = sum(counts.values())
    n_classes = len(config.CLASS_NAMES)
    weights = {}
    for idx, cls in enumerate(config.CLASS_NAMES):
        c = max(counts[cls], 1)
        w = total / (n_classes * c)
        weights[idx] = float(min(w, 20.0))  # cap to avoid one image dominating the loss
    print("[train.py] Class weights (inverse-frequency, capped at 20x):")
    for idx, cls in enumerate(config.CLASS_NAMES):
        print(f"    {cls:12s}: {counts[cls]:4d} train images -> weight {weights[idx]:.2f}")
    return weights


def build_datasets(batch_size: int):
    train_dir = config.TRAIN_DIR
    val_dir = config.VAL_DIR

    if not _check_dataset(train_dir) or not _check_dataset(val_dir):
        print(
            "\nDataset not found in the expected layout. Populate:\n"
            f"  {train_dir}/<ClassName>/*.png\n"
            f"  {val_dir}/<ClassName>/*.png\n"
            f"using class folder names: {list(FOLDER_NAME_FOR_CLASS.values())}\n"
        )
        sys.exit(1)

    # class_names is passed explicitly (alphabetical folder order can differ
    # from config.CLASS_NAMES) so the softmax index order always matches
    # config.CLASS_NAMES / config.CLASS_COLORS.
    ordered_folder_names = [FOLDER_NAME_FOR_CLASS[c] for c in config.CLASS_NAMES]

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=ordered_folder_names,
        image_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=ordered_folder_names,
        image_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    # Apply ResNet50 preprocess_input inside the tf.data pipeline.
    from tensorflow.keras.applications.resnet50 import preprocess_input

    # Augmentation: flip/rotation (original) plus zoom/contrast (new) — more
    # of the backbone is trainable now (see unfreeze_for_finetune), which
    # raises overfitting risk on ~1k images, so a bit more augmentation
    # helps offset that without distorting the SAR backscatter signal too
    # aggressively (zoom/contrast ranges kept mild, 10%).
    augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ])

    def prep_train(x, y):
        x = augment(x, training=True)
        return preprocess_input(x), y

    def prep_val(x, y):
        return preprocess_input(x), y

    train_ds = train_ds.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(prep_val, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


def _make_callbacks(output_path: str):
    """Shared callback set for both stages.

    EarlyStopping patience raised 4 -> 6 so ReduceLROnPlateau (patience 2)
    gets at least one or two LR reductions' worth of room to keep improving
    val_loss before the run is cut off — with the old patience=4 and no LR
    schedule, training often stopped right as a lower LR would have helped.
    """
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(output_path, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet50 for 7-class SAR land-cover classification.")
    parser.add_argument("--epochs", type=int, default=25, help="Stage-1 (frozen backbone) epochs.")
    parser.add_argument("--finetune-epochs", type=int, default=15, help="Stage-2 (fine-tune) epochs.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="Stage-1 learning rate.")
    parser.add_argument("--finetune-lr", type=float, default=1e-5, help="Stage-2 learning rate.")
    parser.add_argument("--unfreeze-layers", type=int, default=100, help="Backbone layers to unfreeze in stage 2.")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--output", type=str, default=str(config.DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    train_ds, val_ds = build_datasets(args.batch_size)
    class_weight = compute_class_weight(config.TRAIN_DIR)

    loss = keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing)

    print("[train.py] Stage 1: training classification head with frozen ResNet50 backbone...")
    model = build_model(freeze_backbone=True)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=loss,
        metrics=["accuracy"],
    )
    model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs,
        callbacks=_make_callbacks(args.output), class_weight=class_weight,
    )

    if args.finetune_epochs > 0:
        print(f"[train.py] Stage 2: fine-tuning last {args.unfreeze_layers} backbone layers...")
        model = unfreeze_for_finetune(model, num_layers_from_end=args.unfreeze_layers)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.finetune_lr),
            loss=loss,
            metrics=["accuracy"],
        )
        model.fit(
            train_ds, validation_data=val_ds, epochs=args.finetune_epochs,
            callbacks=_make_callbacks(args.output), class_weight=class_weight,
        )

    model.save(args.output)
    print(f"[train.py] Saved fine-tuned model to {args.output}")
    print("[train.py] Restart the Flask app (python app.py) to pick up the newly trained model.")


if __name__ == "__main__":
    main()
