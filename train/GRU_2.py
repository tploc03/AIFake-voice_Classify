import os, csv, numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import GRU, Dense, Dropout, Bidirectional  # type: ignore
from tensorflow.keras.callbacks import Callback, EarlyStopping  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore

train_csv = "features_dataset/train_metadata.csv"
test_csv  = "features_dataset/test_metadata.csv"
feature_dir = "features_dataset"
log_file  = "training_metrics-GRU-2.csv"
model_file = "model/gru_model-2.h5"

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
X_test,  y_test  = load_data(test_csv, feature_dir)

X_train_2d = X_train.reshape(-1, X_train.shape[2])
X_test_2d  = X_test.reshape(-1,  X_test.shape[2])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_2d)
X_test_scaled  = scaler.transform(X_test_2d)

X_train = X_train_scaled.reshape(-1, 64, 61)
X_test  = X_test_scaled.reshape(-1, 64, 61)

os.makedirs("model", exist_ok=True)
joblib.dump(scaler, "model/feature_scaler.pkl")

le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded  = le.transform(y_test)

model = Sequential([
    Bidirectional(
        GRU(32, return_sequences=True, dropout=0.3),
        input_shape=(64, 61)
    ),
    Bidirectional(
        GRU(16, return_sequences=False, dropout=0.3)
    ),
    Dense(16, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

class MetricsLogger(Callback):
    def on_epoch_end(self, epoch, logs=None):
        y_pred = (self.model.predict(X_test, verbose=0) > 0.5).astype(int)
        f1 = f1_score(y_test_encoded, y_pred)
        print(f"Epoch {epoch+1}: val_acc={logs.get('val_accuracy'):.4f}, F1={f1:.4f}")

metrics_logger = MetricsLogger()

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train, y_train_encoded,
    validation_data=(X_test, y_test_encoded),
    epochs=50,
    batch_size=32,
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
}]).to_csv(log_file, mode='a', index=False, header=not os.path.exists(log_file))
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

plt.savefig("GRU_2.png", dpi=300)
plt.show()


cm = confusion_matrix(y_test_encoded, final_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(cmap='Blues', values_format='d'); plt.title("Confusion Matrix")
plt.grid(False); plt.show()

model.save(model_file)
print(f"Mô hình đã lưu vào: {model_file}")
