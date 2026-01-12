import torch
from torch import nn
from .transformer import TransformerEncoder, TransformerDecoder

class TrafficTransformer(nn.Module):
    def __init__(self, num_nodes, num_hiddens, num_heads, num_layers, dropout):
        super().__init__()
        self.num_hiddens = num_hiddens
        
        # 1. 线性投影：将原始流量 (num_nodes) 映射到隐藏层维度
        self.input_projection = nn.Linear(num_nodes, num_hiddens)
        
        # 2. 编码器：vocab_size 设为 1（占位），随后覆盖 embedding
        self.encoder = TransformerEncoder(
            vocab_size=1, key_size=num_hiddens, query_size=num_hiddens, value_size=num_hiddens,
            num_hiddens=num_hiddens, norm_shape=num_hiddens,
            ffn_num_input=num_hiddens, ffn_num_hiddens=num_hiddens*2,
            num_heads=num_heads, num_layers=num_layers, dropout=dropout
        )
        self.encoder.embedding = nn.Identity() 

        # 3. 解码器：关键修正！vocab_size 设为 num_hiddens
        # 这样内部的 self.dense 就会输出 (batch, seq, num_hiddens)
        self.decoder = TransformerDecoder(
            vocab_size=num_hiddens, key_size=num_hiddens, query_size=num_hiddens, value_size=num_hiddens,
            num_hiddens=num_hiddens, norm_shape=num_hiddens,
            ffn_num_input=num_hiddens, ffn_num_hiddens=num_hiddens*2,
            num_heads=num_heads, num_layers=num_layers, dropout=dropout
        )
        self.decoder.embedding = nn.Identity()
        
        # 4. 输出层：映射回流量数值 (num_nodes)
        self.output_layer = nn.Linear(num_hiddens, num_nodes)

    def forward(self, enc_X, dec_X, enc_valid_lens):
        # 投影输入
        enc_X = self.input_projection(enc_X)
        dec_X = self.input_projection(dec_X)
        
        # 编码
        enc_outputs = self.encoder(enc_X, enc_valid_lens)
        # 解码初始化
        dec_state = self.decoder.init_state(enc_outputs, enc_valid_lens)
        # 解码：此时 dec_outputs 的维度是 (batch, pred_len, num_hiddens)
        dec_outputs, _ = self.decoder(dec_X, dec_state)
        # 最终投影：(batch, pred_len, num_nodes)
        return self.output_layer(dec_outputs)
