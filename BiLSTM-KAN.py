import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
import os
import argparse
from model2 import BiLSTM_ekan

# 创建ArgumentParser对象
parser = argparse.ArgumentParser()

# data
parser.add_argument('--path', type=str, default='../data/data_2024_5_29_processv1.csv')
parser.add_argument('--input_features', type=list, default=['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7', 'x8', 'x9', 'x10',
                                                            'x11', 'x12', 'x13', 'x14', 'x15', 'x16', 'x17', 'x18', 'x19', 'x20',
                                                            'x21'])
parser.add_argument('--output_features', type=list, default=['y'])
parser.add_argument('--random_state', type=int, default=0)

# model
parser.add_argument('--hidden_dim', type=int, default=128)
parser.add_argument('--n_layers', type=int, default=2)
parser.add_argument('--grid_size', type=int, default=5)

# training
parser.add_argument('--num_epochs', type=int, default=1600)
parser.add_argument('--lr', type=float, default=1e-3)

args = parser.parse_args(args=[])
args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 读取数据
data = pd.read_csv(args.path)
features = data.iloc[:, :-1].values
target = data.iloc[:, -1].values

# KFold交叉验证
kf = KFold(n_splits=5, shuffle=True, random_state=args.random_state)

hidden_dim = args.hidden_dim
n_layers = args.n_layers
grid_size = args.grid_size
kan_layers = 2
kan_dims = 10

mse_train_scores, rmse_train_scores, mae_train_scores, r2_train_scores = [], [], [], []
mse_val_scores, rmse_val_scores, mae_val_scores, r2_val_scores = [], [], [], []
fold = 0

for train_index, val_index in kf.split(features):
    print(f"Training Fold {fold+1}")

    x_train_fold, x_val_fold = features[train_index], features[val_index]
    y_train_fold, y_val_fold = target[train_index], target[val_index]

    x_train_fold_tensor = torch.tensor(x_train_fold, dtype=torch.float32).reshape((x_train_fold.shape[0], 1, x_train_fold.shape[1])).to(args.device)
    y_train_fold_tensor = torch.tensor(y_train_fold, dtype=torch.float32).view(-1, 1).to(args.device)
    x_val_fold_tensor = torch.tensor(x_val_fold, dtype=torch.float32).reshape((x_val_fold.shape[0], 1, x_val_fold.shape[1])).to(args.device)
    y_val_fold_tensor = torch.tensor(y_val_fold, dtype=torch.float32).view(-1, 1).to(args.device)

    model = BiLSTM_ekan(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features)).to(args.device)
    criterion = torch.nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)

    epoch_losses = []
    for epoch in range(args.num_epochs):
        model.train()
        optimiser.zero_grad()
        y_train_pred = model(x_train_fold_tensor)
        loss = criterion(y_train_pred, y_train_fold_tensor)
        loss.backward()
        optimiser.step()
        epoch_losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        y_train_pred = model(x_train_fold_tensor).cpu().numpy()
        y_val_pred = model(x_val_fold_tensor).cpu().numpy()

        pd.DataFrame({
            'y_train_true': y_train_fold_tensor.cpu().numpy().flatten(),
            'y_train_pred': y_train_pred.flatten()
        }).to_csv(f'train_fold_{fold+1}_hidden{hidden_dim}_layers{n_layers}_grid{grid_size}_kanLayers{kan_layers}_kanDims{kan_dims}.csv', index=False)

        pd.DataFrame({
            'y_val_true': y_val_fold_tensor.cpu().numpy().flatten(),
            'y_val_pred': y_val_pred.flatten()
        }).to_csv(f'val_fold_{fold+1}_hidden{hidden_dim}_layers{n_layers}_grid{grid_size}_kanLayers{kan_layers}_kanDims{kan_dims}.csv', index=False)

    y_train_true_cpu = y_train_fold_tensor.cpu().numpy()
    y_val_true_cpu = y_val_fold_tensor.cpu().numpy()

    train_mse = mean_squared_error(y_train_true_cpu, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train_true_cpu, y_train_pred)
    train_r2 = r2_score(y_train_true_cpu, y_train_pred)

    val_mse = mean_squared_error(y_val_true_cpu, y_val_pred)
    val_rmse = np.sqrt(val_mse)
    val_mae = mean_absolute_error(y_val_true_cpu, y_val_pred)
    val_r2 = r2_score(y_val_true_cpu, y_val_pred)

    mse_train_scores.append(train_mse)
    rmse_train_scores.append(train_rmse)
    mae_train_scores.append(train_mae)
    r2_train_scores.append(train_r2)
    mse_val_scores.append(val_mse)
    rmse_val_scores.append(val_rmse)
    mae_val_scores.append(val_mae)
    r2_val_scores.append(val_r2)

    print(f"Fold {fold+1} -- Train MSE: {train_mse:.4f}, Train RMSE: {train_rmse:.4f}, Train MAE: {train_mae:.4f}, Train R²: {train_r2:.4f}")
    print(f"Fold {fold+1} -- Val MSE: {val_mse:.4f}, Val RMSE: {val_rmse:.4f}, Val MAE: {val_mae:.4f}, Val R²: {val_r2:.4f}")

    with open(f'losses_fold_{fold+1}_hidden{hidden_dim}_layers{n_layers}_grid{grid_size}_kanLayers{kan_layers}_kanDims{kan_dims}.txt', 'w') as f:
        for epoch, loss in enumerate(epoch_losses):
            f.write(f"Epoch {epoch+1}: {loss}\n")

    fold += 1

# 汇总结果
results_df = pd.DataFrame({
    'parameters': [f'hidden{hidden_dim}_layers{n_layers}_grid{grid_size}_kanLayers{kan_layers}_kanDims{kan_dims}'],
    'mean_train_mse': [np.mean(mse_train_scores)],
    'mean_train_rmse': [np.mean(rmse_train_scores)],
    'mean_train_mae': [np.mean(mae_train_scores)],
    'mean_train_r2': [np.mean(r2_train_scores)],
    'mean_val_mse': [np.mean(mse_val_scores)],
    'mean_val_rmse': [np.mean(rmse_val_scores)],
    'mean_val_mae': [np.mean(mae_val_scores)],
    'mean_val_r2': [np.mean(r2_val_scores)]
})

results_file_path = 'cross_validation_results.csv'
if not os.path.isfile(results_file_path):
    results_df.to_csv(results_file_path, index=False)
else:
    results_df.to_csv(results_file_path, mode='a', header=False, index=False)

print(f"\n5-Fold CV Results saved to {results_file_path}")
