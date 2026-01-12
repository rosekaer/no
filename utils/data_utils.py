import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset

class TrafficDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        # 编码器输入 (seq_len, num_nodes)
        x = self.data[idx : idx + self.seq_len]
        # 真实标签 (pred_len, num_nodes)
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        
        # 修正：创建解码器输入。
        # 这里使用一种常见做法：以 x 的最后一步作为起始点，后面接 pred_len-1 个 0
        dec_input = torch.zeros((self.pred_len, x.shape[1]))
        dec_input[0] = torch.FloatTensor(x[-1]) 
        
        # 对于固定长度的时间序列，valid_lens 即为 seq_len
        valid_lens = torch.tensor(self.seq_len)
        
        return torch.FloatTensor(x), dec_input, torch.FloatTensor(y), valid_lens

def create_dataloader(data, batch_size, seq_len, pred_len, shuffle=True):
    dataset = TrafficDataset(data, seq_len, pred_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
