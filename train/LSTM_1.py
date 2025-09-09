import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential #type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization #type: ignore
from tensorflow.keras.callbacks import Callback #type: ignore
from sklearn.preprocessing import StandardScaler
import joblib
from tensorflow.keras.optimizers import Adam #type: ignore
from tensorflow.keras.callbacks import EarlyStopping #type: ignore
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


train_csv = "features_dataset/train_metadata.csv"
test_csv = "features_dataset/test_metadata.csv"
feature_dir = "features_dataset"
log_file = "training_metrics-LSTM-1.csv"
model_file = "model/lstm_model-1.h5"

def load_data(csv_path, feature_dir, expected_shape=(64, 61)):
    X, y = [], []
    with open(csv_path, newline='') as file:
        reader = csv.DictReader(file)
        for row in reader:
            file_name = os.path.splitext(os.path.basename(row['file_path']))[0]
            file_path = os.path.join(feature_dir, row['label'], row['speaker'], file_name + ".npy")
            try:
                feat = np.load(file_path)
                if feat.shape == expected_shape:
                    X.append(feat)
                    y.append(row['label'])
                else:
                    print(f"Sai shape: {file_path}, shape={feat.shape}")
            except Exception as e:
                print(f"Lỗi file {file_path}: {e}")
    return np.array(X), np.array(y)


X_train, y_train = load_data(train_csv, feature_dir)
X_test, y_test = load_data(test_csv, feature_dir)


# Reshape: (samples, 64, 61) → (samples*64, 61)
X_train_2d = X_train.reshape(-1, X_train.shape[2])
X_test_2d = X_test.reshape(-1, X_test.shape[2])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_2d)
X_test_scaled = scaler.transform(X_test_2d)

# Chuyển lại shape gốc: (samples, 64, 61)
X_train = X_train_scaled.reshape(-1, 64, 61)
X_test = X_test_scaled.reshape(-1, 64, 61)

joblib.dump(scaler, "model/feature_scaler.pkl")

le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded = le.transform(y_test)

model = Sequential([

    LSTM(32, input_shape=(64, 61), return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    Dense(16, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
optimizer = Adam(learning_rate=0.0005)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

class MetricsLogger(Callback):
    def on_epoch_end(self, epoch, logs=None):
        y_pred = (self.model.predict(X_test) > 0.5).astype(int)
        f1 = f1_score(y_test_encoded, y_pred)
        print(f"Epoch {epoch+1}: val_acc={logs.get('val_accuracy'):.4f}, F1={f1:.4f}")

metrics_logger = MetricsLogger()

early_stopping = EarlyStopping(
    monitor='val_loss',       # theo dõi loss trên tập validation
    patience=5,               # nếu không cải thiện trong 5 epoch thì dừng
    restore_best_weights=True # khôi phục trọng số tốt nhất
)

history = model.fit(
    X_train, y_train_encoded,
    validation_data=(X_test, y_test_encoded),
    epochs=30,
    batch_size=16,
    callbacks=[metrics_logger, early_stopping],
    verbose=1
)

final_loss, final_acc = model.evaluate(X_test, y_test_encoded, verbose=0)
final_pred = (model.predict(X_test) > 0.5).astype(int)
final_f1 = f1_score(y_test_encoded, final_pred)
final_recall = recall_score(y_test_encoded, final_pred)
final_precision = precision_score(y_test_encoded, final_pred)

final_metrics = pd.DataFrame([{
    "loss": final_loss,
    "accuracy": final_acc,
    "f1_score": final_f1,
    "recall": final_recall,
    "precision": final_precision
}])
write_header = not os.path.exists(log_file)

final_metrics.to_csv(log_file, mode='a', index=False, header=write_header)
print(f"Metrics đã lưu vào: {log_file}")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Loss')
plt.grid(True)
plt.legend(['train','val'])

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Accuracy')
plt.grid(True)
plt.legend(['train','val'])

plt.tight_layout()

plt.savefig("LSTM_1.png", dpi=300)
plt.show()

cm = confusion_matrix(y_test_encoded, final_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(cmap='Blues', values_format='d')

plt.title("Confusion Matrix")
plt.grid(False)
plt.show()

model.save(model_file)
print(f"Mô hình đã lưu vào: {model_file}")
