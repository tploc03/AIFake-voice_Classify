import numpy as np
import librosa
from tensorflow.keras.models import load_model #type: ignore
import joblib
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = ['Arial', 'sans-serif']

file_path = "real.wav"
model = load_model("model/gru_model-2.h5")
scaler = joblib.load("model/feature_scaler.pkl")

def extract_features_for_predict(file_path, target_timesteps=64):
    y, sr = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    zcr = librosa.feature.zero_crossing_rate(y)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    feature = np.concatenate([mfcc, zcr, mel_db], axis=0).T  # (T, 61)

    if feature.shape[0] < target_timesteps:
        pad_width = target_timesteps - feature.shape[0]
        feature = np.pad(feature, ((0, pad_width), (0, 0)), mode='constant')
    else:
        feature = feature[:target_timesteps, :]

    return feature  # (64, 61)

X = extract_features_for_predict(file_path)

X_scaled = scaler.transform(X)

X_input = np.expand_dims(X_scaled, axis=0)  # shape (1, 64, 61)
prob = model.predict(X_input)[0]

if prob.shape == () or prob.shape[0] == 1:
    prob_spoof = float(prob) if prob.shape == () else float(prob[0])
    prob_real = 1 - prob_spoof
else:
    prob_real = prob[0]
    prob_spoof = prob[1]

label = "Spoof" if prob_spoof > 0.5 else "Real"

print(f"File: {file_path}")
print(f"Xác suất Real   : {prob_real:.4f} ({prob_real*100:.1f}%)")
print(f"Xác suất Spoof  : {prob_spoof:.4f} ({prob_spoof*100:.1f}%)")
print(f"Dự đoán         : {label}")

classes = ['Real', 'Spoof']
probs = [prob_real, prob_spoof]

colors = ['#4CAF50', '#FF5722']
edge_colors = ['#2E7D32', '#D84315']
text_colors = ['#1B5E20', '#BF360C']

fig, ax = plt.subplots(figsize=(10, 7), dpi=100, facecolor='white')

bars = ax.bar(classes, probs, 
              color=colors, 
              edgecolor=edge_colors, 
              linewidth=2.5,
              width=0.6,
              alpha=0.85)

for i, (bar, color) in enumerate(zip(bars, colors)):
    height = bar.get_height()
    width = bar.get_width()
    x = bar.get_x()
    
    for j in range(20):
        alpha = 0.1 - (j * 0.005)
        if alpha > 0:
            ax.bar(x, height * 0.05, 
                  width=width, 
                  bottom=height - (height * 0.05 * (j + 1)),
                  color='white', 
                  alpha=alpha,
                  edgecolor='none')

ax.set_ylim(0, 1.15)
ax.set_ylabel('Xác suất', fontsize=16, fontweight='600', color='#2C3E50', labelpad=15)

ax.set_xlabel('Phân loại', fontsize=16, fontweight='600', color='#2C3E50', labelpad=15)
ax.tick_params(axis='x', labelsize=15, colors='#34495E', pad=10)
ax.tick_params(axis='y', labelsize=13, colors='#34495E')

y_ticks = np.arange(0, 1.2, 0.2)
ax.set_yticks(y_ticks)
ax.set_yticklabels([f'{tick:.0%}' for tick in y_ticks])

title_main = f'Kết quả'
title_sub = f'File: {file_path} | Dự đoán: {label}'
ax.text(0.5, 1.08, title_main, 
        transform=ax.transAxes, 
        fontsize=18, fontweight='bold', 
        color='#2C3E50', 
        ha='center', va='center')
ax.text(0.5, 1.03, title_sub, 
        transform=ax.transAxes, 
        fontsize=14, fontweight='500', 
        color='#7F8C8D', 
        ha='center', va='center')

for bar, p, color, text_color in zip(bars, probs, colors, text_colors):
    height = bar.get_height()
    
    ax.text(bar.get_x() + bar.get_width()/2, 
            height + 0.06, 
            f'{p:.1%}', 
            ha='center', va='bottom', 
            fontsize=16, fontweight='bold', 
            color=text_color,
            bbox=dict(boxstyle='round,pad=0.5', 
                     facecolor='white', 
                     edgecolor=color,
                     linewidth=2,
                     alpha=0.9))
    
    ax.text(bar.get_x() + bar.get_width()/2, 
            height + 0.02, 
            f'{p:.3f}', 
            ha='center', va='bottom', 
            fontsize=11, fontweight='500', 
            color=text_color,
            alpha=0.8)

ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1, color='#BDC3C7')
ax.set_axisbelow(True)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.axhline(y=0, color='#34495E', linewidth=1.5)

legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor='#4CAF50', edgecolor='#2E7D32', alpha=0.85, label='Real Audio'),
    plt.Rectangle((0,0),1,1, facecolor='#FF5722', edgecolor='#D84315', alpha=0.85, label='Spoof Audio')
]
ax.legend(handles=legend_elements, 
          loc='upper right', 
          fontsize=12, 
          frameon=True,
          fancybox=True,
          shadow=True,
          framealpha=0.9)

plt.tight_layout()
plt.show()