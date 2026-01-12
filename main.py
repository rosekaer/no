import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os

# 从您的项目结构中导入
from my_transformer import TrafficTransformer
from utils.data_utils import create_dataloader

def load_and_split_data(data_dir, train_ratio=0.7, val_ratio=0.2, limit=None):
    """
    limit: 设置读取文件的数量。例如 limit=3，则只读前三个月。
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    
    if limit:
        files = files[:limit] # 只取前 N 个文件
        print(f"模式：测试。仅读取前 {limit} 个文件。")
    if not files:
        raise FileNotFoundError(f"错误：在路径 {data_dir} 下未找到CSV文件！")
    
    print(f"正在读取 {len(files)} 个文件...")
    df_list = []
    
    for f in files:
        # 注意：使用分号分隔符，处理法文可能的编码
        try:
            df = pd.read_csv(f, sep=';', encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(f, sep=';', encoding='latin1')
        
        # 定义列名（根据您的片段）
        time_col = 'Date et heure de comptage'
        node_col = 'Libelle'
        # 处理流量列名（处理可能存在的编码乱码）
        target_col = [c for c in df.columns if 'bit horaire' in c or 'bit' in c.lower()]
        if not target_col:
            continue
        target_col = target_col[0]
        
        # 转换时间
        df[time_col] = pd.to_datetime(df[time_col], utc=True)
        
        # 仅保留必要信息
        df_list.append(df[[time_col, node_col, target_col]])

    # 合并数据
    all_data = pd.concat(df_list, axis=0)
    print("正在进行数据透视（Pivot）处理...")
    
    # 转换为宽格式：行=时间，列=路段，值=流量
    pivot_df = all_data.pivot_table(index=time_col, columns=node_col, values=target_col, aggfunc='mean')
    
    # 处理缺失值：线性插值 + 0填充
    pivot_df = pivot_df.interpolate(method='linear', axis=0).fillna(0)
    
    full_data = pivot_df.values.astype(np.float32)
    
    # 归一化 (Min-Max)
    d_min = full_data.min(axis=0)
    d_max = full_data.max(axis=0)
    data_norm = (full_data - d_min) / (d_max - d_min + 1e-5)
    
    # 按时间顺序划分
    n = len(data_norm)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_data = data_norm[:train_end]
    val_data = data_norm[train_end:val_end]
    test_data = data_norm[val_end:]
    
    print(f"处理完成：路段数={full_data.shape[1]}, 总时间步={n}")
    print(f"数据集划分结果 -> 训练: {len(train_data)}, 验证: {len(val_data)}, 测试: {len(test_data)}")
    print(f"=== 数据规模验证 ===")
    print(f"原始文件数量: {len(files)}")
    print(f"合并后时间步数: {n} (约{int(n/24/30)}个月)")
    print(f"监测路段数量: {full_data.shape[1]}")
    print(f"数据矩阵大小: {full_data.shape} ({full_data.nbytes/1024/1024:.2f} MB)")
    print(f"文件: {os.path.basename(f)}")
    print(f"检测到列: {df.columns.tolist()}")
    print(f"匹配的流量列: {target_col}")
    print(f"时间范围: {df[time_col].min()} 至 {df[time_col].max()}")
    return train_data, val_data, test_data

def evaluate(model, loader, criterion, device):
    """评估函数"""
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for enc_X, dec_X, Y, v_lens in loader:
            enc_X, dec_X, Y, v_lens = enc_X.to(device), dec_X.to(device), Y.to(device), v_lens.to(device)
            output = model(enc_X, dec_X, v_lens)
            loss = criterion(output, Y)
            total_loss += loss.item()
    return total_loss / len(loader)
def plot_results(model, loader, device, node_idx=0):
    model.eval()
    with torch.no_grad():
        # 获取一批测试数据
        enc_X, dec_X, Y, v_lens = next(iter(loader))
        enc_X, dec_X, Y, v_lens = enc_X.to(device), dec_X.to(device), Y.to(device), v_lens.to(device)
        
        # 预测
        output = model(enc_X, dec_X, v_lens)
        
        # 选第一个样本，指定的节点 (node_idx)
        ground_truth = Y[0, :, node_idx].cpu().numpy()
        prediction = output[0, :, node_idx].cpu().numpy()
        
        # 绘图
        plt.figure(figsize=(10, 5))
        plt.plot(ground_truth, label='Actual Traffic', marker='o')
        plt.plot(prediction, label='Predicted Traffic', marker='x')
        plt.title(f"Traffic Prediction for Node {node_idx}")
        plt.xlabel("Time Steps (Future 12 Hours)")
        plt.ylabel("Normalized Flow")
        plt.legend()
        plt.grid(True)
        plt.show()
def main():
    # --- 1. 超参数配置 ---
    data_path = "data/paris_traffic_by_month"
    batch_size = 32
    seq_len = 24    # 过去
    pred_len = 24   # 预测未来
    num_hiddens = 64
    num_heads = 4
    num_layers = 3
    dropout = 0.1
    lr = 0.001
    epochs = 20
    device = torch.device("cuda" )

    # --- 2. 加载数据 ---
    try:
        train_data, val_data, test_data = load_and_split_data(data_path,limit=13)
    except Exception as e:
        print(f"数据加载失败: {e}")
        return

    train_loader = create_dataloader(train_data, batch_size, seq_len, pred_len, shuffle=True)
    val_loader = create_dataloader(val_data, batch_size, seq_len, pred_len, shuffle=False)
    test_loader = create_dataloader(test_data, batch_size, seq_len, pred_len, shuffle=False)

    num_nodes = train_data.shape[1]

    # --- 3. 模型初始化 ---
    model = TrafficTransformer(
        num_nodes=num_nodes, 
        num_hiddens=num_hiddens, 
        num_heads=num_heads, 
        num_layers=num_layers, 
        dropout=dropout
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # --- 4. 训练循环 ---
    best_val_loss = float('inf')
    print(f"开始在 {device} 上训练...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for enc_X, dec_X, Y, v_lens in train_loader:
            enc_X, dec_X, Y, v_lens = enc_X.to(device), dec_X.to(device), Y.to(device), v_lens.to(device)
            
            optimizer.zero_grad()
            output = model(enc_X, dec_X, v_lens)
            loss = criterion(output, Y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Train MSE: {avg_train_loss:.6f} | Val MSE: {avg_val_loss:.6f}")
        
        # 自动保存最优模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_traffic_model.pth")
            print("  --> 发现更好的模型，已保存。")

    # --- 5. 最终测试 ---
    if os.path.exists("best_traffic_model.pth"):
        print("\n--- 训练完成，正在进行最终测试 ---")
        model.load_state_dict(torch.load("best_traffic_model.pth"))
        test_loss = evaluate(model, test_loader, criterion, device)
        print(f"测试集最终 MSE Loss: {test_loss:.6f}")
    else:
        print("未找到保存的模型文件。")
    plot_results(model, test_loader, device, node_idx=0)

if __name__ == "__main__":
    main()
