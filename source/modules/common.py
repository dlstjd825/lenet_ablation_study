import keras
from keras import layers
import tensorflow as tf
import numpy as np
import time
import os
import pandas as pd
import shutil


def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # padding 추가
    x_train = np.pad(x_train, ((0, 0), (2, 2), (2, 2)))
    x_test = np.pad(x_test, ((0, 0), (2, 2), (2, 2)))

    # 전처리
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    return x_train, y_train, x_test, y_test


def train_model(model, x_train, y_train):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )

    start = time.perf_counter()

    history = model.fit(
        x_train, y_train,
        epochs=30,
        batch_size=128,
        validation_split=1/12,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            )
        ]
    )

    training_time = time.perf_counter() - start

    return history, training_time


def evaluate_model(model, history, training_time, x_test, y_test):
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    h = history.history
    best_epoch = np.argmin(h["val_loss"])

    metrics = {
        "parameters": model.count_params(),
        "total_epochs": len(h["loss"]),
        "best_epoch": best_epoch + 1,
        "best_val_loss": h["val_loss"][best_epoch],
        "best_val_accuracy": h["val_accuracy"][best_epoch],
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "training_time": training_time,
        "time_per_epoch": training_time / len(h["loss"])
    }

    for key, value in metrics.items():
        print(f"{key}: {value}")

    return metrics


import matplotlib.pyplot as plt

def plot_history(history, model_name):
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    plt.figure(figsize=(12, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, h["accuracy"], label="Train")
    plt.plot(epochs, h["val_accuracy"], label="Validation")
    plt.title(f"{model_name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, h["loss"], label="Train")
    plt.plot(epochs, h["val_loss"], label="Validation")
    plt.title(f"{model_name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()


def save_results(model, history, metrics, model_name):
    os.makedirs("weights", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # 모델 가중치 저장
    model.save_weights(f"weights/{model_name}.weights.h5")

    # Epoch별 학습 기록 저장
    pd.DataFrame(history.history).to_csv(
        f"results/{model_name}_history.csv", index=False
    )

    # 최종 평가 지표 저장
    pd.DataFrame([metrics]).to_csv(
        f"results/{model_name}_metrics.csv", index=False
    )


def save_to_drive(model_name):
    from google.colab import drive

    if not os.path.isdir("/content/drive/MyDrive"):
        drive.mount("/content/drive")

    drive_path = f"/content/drive/MyDrive/LeNet/{model_name}"

    os.makedirs(f"{drive_path}/weights", exist_ok=True)
    os.makedirs(f"{drive_path}/results", exist_ok=True)

    # 해당 모델의 결과만 복사
    shutil.copy2(
        f"weights/{model_name}.weights.h5",
        f"{drive_path}/weights/"
    )

    shutil.copy2(
        f"results/{model_name}_history.csv",
        f"{drive_path}/results/"
    )

    shutil.copy2(
        f"results/{model_name}_metrics.csv",
        f"{drive_path}/results/"
    )

    print(f"Google Drive 저장 완료: {drive_path}")