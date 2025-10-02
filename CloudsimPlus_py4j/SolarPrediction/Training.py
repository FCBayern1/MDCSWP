import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
from TiDE import Model
import torch.backends
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

generation_data = pd.read_csv('./Plant_2_Generation_Data.csv')
weather_data = pd.read_csv('./Plant_2_Weather_Sensor_Data.csv')

generation_data['DATE_TIME'] = pd.to_datetime(generation_data['DATE_TIME'],format = '%Y-%m-%d %H:%M')
weather_data['DATE_TIME'] = pd.to_datetime(weather_data['DATE_TIME'],format = '%Y-%m-%d %H:%M:%S')

def dataProcess(df1, df2):
    df_solar = pd.merge(df1.drop(columns=['PLANT_ID']), df2.drop(columns=['PLANT_ID', 'SOURCE_KEY']), on='DATE_TIME')
    df_solar['DAY'] = df_solar['DATE_TIME'].dt.day
    df_solar['MONTH'] = df_solar['DATE_TIME'].dt.month
    df_solar['WEEK'] = df_solar['DATE_TIME'].dt.isocalendar().week
    df_solar['HOURS'] = df_solar['DATE_TIME'].dt.hour
    df_solar['MINUTES'] = df_solar['DATE_TIME'].dt.minute
    df_solar['TOTAL MINUTES PASS'] = df_solar['MINUTES'] + df_solar['HOURS'] * 60
    df_solar['SOURCE_KEY_NUMBER'] = LabelEncoder().fit_transform(df_solar['SOURCE_KEY'])
    return df_solar

target_col = 'AC_POWER'
main_features = ['AC_POWER']
exog_features = ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION', 'HOURS', 'MINUTES', 'WEEK', 'DAY', 'MONTH']

context_len = 96
pred_len = 24

df3 = dataProcess(generation_data, weather_data)
df3[exog_features] = df3[exog_features].apply(pd.to_numeric, errors='coerce')
df3.dropna(subset=main_features + exog_features, inplace=True)

print("Data loading successful\n")
X_enc, X_mark_enc, X_dec, Y_mark, Y_true = [], [], [], [], []

for i in range(len(df3) - context_len - pred_len):
    context_slice = df3.iloc[i:i+context_len]
    future_slice = df3.iloc[i+context_len:i+context_len+pred_len]

    main_values = context_slice[main_features].values.astype(np.float32)
    exog_values_enc = context_slice[exog_features].values.astype(np.float32)
    exog_values_dec = future_slice[exog_features].values.astype(np.float32)
    target_values = future_slice[target_col].values.astype(np.float32)


    if (
        main_values.shape != (context_len, len(main_features)) or
        exog_values_enc.shape != (context_len, len(exog_features)) or
        exog_values_dec.shape != (pred_len, len(exog_features)) or
        target_values.shape != (pred_len,) or
        pd.isnull(main_values).any() or
        pd.isnull(exog_values_enc).any() or
        pd.isnull(exog_values_dec).any() or
        pd.isnull(target_values).any()
    ):
        continue

    X_enc.append(main_values)
    X_mark_enc.append(exog_values_enc)
    X_dec.append(np.zeros((pred_len, len(main_features)), dtype=np.float32))
    Y_mark.append(exog_values_dec)
    Y_true.append(target_values)



X_enc = torch.tensor(np.stack(X_enc), dtype=torch.float32)
X_mark_enc = torch.tensor(np.stack(X_mark_enc), dtype=torch.float32)
X_dec = torch.tensor(np.stack(X_dec), dtype=torch.float32)
Y_mark = torch.tensor(np.stack(Y_mark), dtype=torch.float32)
Y_true = torch.tensor(np.stack(Y_true), dtype=torch.float32)

class Configs:
    task_name = 'long_term_forecast'
    seq_len = 96
    label_len = 48
    pred_len = 24
    d_model = 128
    e_layers = 2
    d_layers = 1
    d_ff = 256
    dropout = 0.1
    freq = 'h'
    c_out = 1
    real_feature_dim = 8

configs = Configs()
model = Model(configs, feature_encode_dim=2, bias=True, real_feature_dim=8)

device = torch.device("cpu")

model = model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

print("start to train \n")
epochs = 20
loss_history = []
batch_size = 64
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for i in range(0, X_enc.shape[0], batch_size):
        x1 = X_enc[i:i+batch_size].to(device)
        x2 = X_mark_enc[i:i+batch_size].to(device)
        x3 = X_dec[i:i+batch_size].to(device)
        x4 = Y_mark[i:i+batch_size].to(device)
        y = Y_true[i:i+batch_size].to(device)

        optimizer.zero_grad()
        y_pred = model(x1, x2, x3, x4)
        loss = criterion(y_pred.squeeze(-1), y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    loss_history.append(epoch_loss)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

torch.save(model.state_dict(), "TiDE_model.pth")
print("Model saved to TiDE_model.pth")

plt.plot(range(1, epochs + 1), loss_history, marker='o')
plt.title("Training Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("loss_curve.png")
plt.show()

# 从验证集中取一个样本进行预测
test_idx = 0
x1 = X_enc[test_idx:test_idx+1].to(device)
x2 = X_mark_enc[test_idx:test_idx+1].to(device)
x3 = X_dec[test_idx:test_idx+1].to(device)
x4 = Y_mark[test_idx:test_idx+1].to(device)
y_true_sample = Y_true[test_idx:test_idx+1].to(device)

# 推理预测
with torch.no_grad():
    y_pred_sample = model(x1, x2, x3, x4)

# 可视化对比
plt.plot(y_true_sample.squeeze().cpu().numpy(), label="Ground Truth")
plt.plot(y_pred_sample.squeeze().cpu().numpy(), label="Prediction")
plt.legend()
plt.title("Prediction vs Ground Truth")
plt.grid(True)
plt.show()

