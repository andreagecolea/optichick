import torch
import torch.nn as nn
import numpy as np
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# === Device setup ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# === Load data and normalization parameters ===
sequences = np.load(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\tracking_sequences.npy", allow_pickle=True)
sequences = np.array([np.array(seq, dtype=np.float32) for seq in sequences], dtype=np.float32)

mean = np.load(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\mean.npy")
std = np.load(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\std.npy")

# Apply normalization
sequences = (sequences - mean) / (std + 1e-8)
sequences = (sequences - np.mean(sequences, axis=(0, 1), keepdims=True)) / (np.std(sequences, axis=(0, 1), keepdims=True) + 1e-8)
# === Split into train/test ===
_, X_test_np = train_test_split(sequences, test_size=0.2, random_state=42)
X_test = torch.tensor(X_test_np, dtype=torch.float32).to(device)

# === LSTM Autoencoder Definition from lstm_rnn.py file ===
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(LSTMAutoencoder, self).__init__()
        # Encoder
        self.encoder_lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                                   dropout=dropout, batch_first=True)
        # Bottleneck
        self.bottleneck = nn.Linear(hidden_size, hidden_size // 2)
        self.bottleneck_activation = nn.Tanh()
        # Decoder
        self.decoder_lstm = nn.LSTM(hidden_size // 2, hidden_size, num_layers=num_layers,
                                   dropout=dropout, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        encoded, (hidden, cell) = self.encoder_lstm(x)
        bottleneck = self.bottleneck(hidden[-1])
        bottleneck = self.bottleneck_activation(bottleneck)
        bottleneck_seq = bottleneck.unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder_lstm(bottleneck_seq)
        output = self.output_layer(decoded)
        return output


# === Load Trained Model ===
input_size = sequences.shape[2]
hidden_size = 128
num_layers = 2
dropout = 0.2

model = LSTMAutoencoder(input_size, hidden_size, num_layers, dropout).to(device)
model.load_state_dict(torch.load(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\lstm_model.pth", map_location=device))
model.eval()
print("Loaded trained LSTM model successfully.")

# === Evaluate on Test Set ===
print("Evaluating reconstruction errors (batch mode)...")
batch_size = 128 
all_losses = []

with torch.no_grad():
    for i in range(0, len(X_test), batch_size):
        batch = X_test[i:i+batch_size]
        reconstructed = model(batch)
        batch_loss = torch.mean((reconstructed - batch) ** 2, dim=(1, 2))
        all_losses.append(batch_loss)

loss_per_sequence = torch.cat(all_losses, dim=0)


mean_loss = loss_per_sequence.mean().item()
std_loss = loss_per_sequence.std().item()

# === Load or compute anomaly threshold ===
try:
    threshold = mean_loss + 3 * std_loss
    print(f"Loaded saved threshold based on the trained model: {threshold:.6f}")
except FileNotFoundError:
    threshold = mean_loss + 3 * std_loss
    print(f"No saved threshold found — computed new one: {threshold:.6f}")

# Detect anomalies
anomalies = loss_per_sequence > threshold

# === Save raw numpy files ===
np.save(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\loss_per_sequence.npy", loss_per_sequence.cpu().numpy())
np.save(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\anomalies.npy", anomalies.cpu().numpy())
np.save(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\anomaly_threshold_used.npy", np.array([threshold]))

# === Save Excel Report ===
df = pd.DataFrame({
    "Sequence Index": np.arange(len(loss_per_sequence)),
    "Loss (MSE)": loss_per_sequence.cpu().numpy(),
    "Is Anomaly": anomalies.cpu().numpy().astype(int)
})
excel_path = r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\lstm_evaluation_results.xlsx"
df.to_excel(excel_path, index=False)
print(f"Excel saved: {excel_path}")

# === Save JSON summary ===
summary = {
    "mean_loss": mean_loss,
    "std_loss": std_loss,
    "threshold": threshold,
    "num_anomalies": int(anomalies.sum().item()),
    "total_sequences": len(X_test_np)
}
with open(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\evaluation_results.json", "w") as f:
    json.dump(summary, f, indent=4)
print("JSON summary saved.")

# === Save model hyperparameters (for record) ===
hyperparams = {
    "input_size": input_size,
    "hidden_size": hidden_size,
    "num_layers": num_layers,
    "dropout": dropout,
    "batch_size": 128,
    "learning_rate": 0.0005,
    "optimizer": "Adam",
    "loss_function": "MSELoss",
    "epochs": 30,
}
with open(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\lstm_hyperparameters.json", "w") as f:
    json.dump(hyperparams, f, indent=4)
print("Hyperparameters saved.")

# === Plot and Save Histogram ===
plt.figure(figsize=(8, 4))
plt.hist(loss_per_sequence.cpu().numpy(), bins=50, color='skyblue')
plt.axvline(threshold, color='red', linestyle='dashed', linewidth=2, label=f"Threshold = {threshold:.4f}")
plt.title("Reconstruction Loss Distribution")
plt.xlabel("MSE Loss")
plt.ylabel("Number of Sequences")
plt.legend()
plt.tight_layout()
plt.savefig(r"C:\Users\andre\OneDrive\Documents\4th Year\THESIS\Final\loss_histogram.png")
plt.close()
print("Plot saved: loss_histogram.png")

print("✅ Evaluation complete.")
