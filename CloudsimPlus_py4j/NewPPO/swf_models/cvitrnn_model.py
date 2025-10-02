import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class HybridEmbeddingLayer(nn.Module):

    def __init__(self, input_channels, embedding_dim, spatial_dims):
        super().__init__()
        self.C = input_channels
        self.E = embedding_dim
        self.H, self.W = spatial_dims

        # 线性投影层
        self.linear_projection = nn.Linear(self.H * self.W, embedding_dim)

        # 可学习的空间嵌入
        self.spatial_embeddings = nn.Parameter(
            torch.randn(input_channels, embedding_dim)
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        batch_size = x.shape[0]

        x = x.permute(0, 3, 1, 2)  # (batch, C, H, W)
        x = x.reshape(batch_size, self.C, -1)  # (batch, C, H*W)

        x_proj = self.linear_projection(x)  # (batch, C, E)

        x_with_spatial = x_proj + self.spatial_embeddings.unsqueeze(0)

        # 层归一化
        output = self.layer_norm(x_with_spatial)

        return output


class CViTRNNCell(nn.Module):
    """
    CViTRNN单元：结合Transformer编码器和简化的LSTM
    """

    def __init__(self, embedding_dim, num_heads=8, num_encoder_layers=3, dropout=0.1):
        super().__init__()
        self.E = embedding_dim

        # 输入连接的线性投影
        self.input_projection = nn.Linear(2 * embedding_dim, embedding_dim)
        self.input_norm = nn.LayerNorm(embedding_dim)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN架构
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )

        # 输出层归一化
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, input_t, h_prev, c_prev):
        """
        Args:
            input_t: (batch, C, E) - 当前时间步的输入
            h_prev: (batch, C, E) - 前一时间步的隐状态
            c_prev: (batch, C, E) - 前一时间步的细胞状态
        Returns:
            h_new: (batch, C, E) - 新的隐状态
            c_new: (batch, C, E) - 新的细胞状态
        """
        # 连接输入和前一隐状态
        combined = torch.cat([input_t, h_prev], dim=-1)  # (batch, C, 2E)

        # 线性投影和归一化
        z1 = self.input_norm(self.input_projection(combined))  # (batch, C, E)

        # Transformer编码器处理
        z_out = self.transformer_encoder(z1)  # (batch, C, E)

        # 输出归一化
        z_out = self.output_norm(z_out)

        # 简化的LSTM门机制（单个过滤门）
        gate = torch.sigmoid(z_out)  # (batch, C, E)

        # 更新细胞状态和隐状态
        c_new = gate * torch.tanh(z_out) + c_prev
        h_new = gate * torch.tanh(c_new)

        return h_new, c_new


class CViTRNN(nn.Module):
    """
    完整的CViTRNN模型实现
    """

    def __init__(self,
                 input_channels=16,
                 embedding_dim=128,
                 num_cells=2,
                 num_heads=8,
                 num_encoder_layers=3,
                 spatial_dims=(7, 8),
                 dropout=0.1):
        super().__init__()

        self.C = input_channels
        self.E = embedding_dim
        self.num_cells = num_cells
        self.H, self.W = spatial_dims

        # 混合嵌入层
        self.hybrid_embedding = HybridEmbeddingLayer(
            input_channels, embedding_dim, spatial_dims
        )

        # 多个CViTRNN单元
        self.cells = nn.ModuleList([
            CViTRNNCell(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                num_encoder_layers=num_encoder_layers,
                dropout=dropout if i < num_cells - 1 else 0  # 最后一层不使用dropout
            )
            for i in range(num_cells)
        ])

        # 维度重建和预测提取
        self.output_projection = nn.Linear(embedding_dim, self.H * self.W)

    def forward(self, x, target_len=6):
        """
        两阶段前向传播：warm-up和prediction

        Args:
            x: (batch, seq_len, H, W, C) - 输入序列
            target_len: 预测步数
        Returns:
            predictions: (batch, target_len, H, W) - 功率预测
        """
        batch_size, seq_len, H, W, C = x.shape
        device = x.device

        # 初始化隐状态和细胞状态
        h_states = [torch.zeros(batch_size, self.C, self.E, device=device)
                    for _ in range(self.num_cells)]
        c_states = [torch.zeros(batch_size, self.C, self.E, device=device)
                    for _ in range(self.num_cells)]

        # Phase 1: Warm-up phase（处理历史序列）
        for t in range(seq_len):
            # 获取当前时间步的输入
            x_t = x[:, t]  # (batch, H, W, C)

            # 混合嵌入
            x_embed = self.hybrid_embedding(x_t)  # (batch, C, E)

            # 通过多个CViTRNN单元
            cell_input = x_embed
            for i, cell in enumerate(self.cells):
                h_states[i], c_states[i] = cell(cell_input, h_states[i], c_states[i])
                cell_input = h_states[i]

        # Phase 2: Prediction phase（自回归预测）
        predictions = []

        # 使用最后一个单元的隐状态进行预测
        for _ in range(target_len):
            # 从最后一个单元获取输出
            final_hidden = h_states[-1]  # (batch, C, E)

            # 维度重建：只预测功率通道
            # 这里我们假设功率是最后一个通道（索引-1）
            power_channel = final_hidden[:, -1]  # (batch, E)
            power_pred = self.output_projection(power_channel)  # (batch, H*W)
            power_pred = power_pred.reshape(batch_size, H, W)  # (batch, H, W)
            predictions.append(power_pred)

            # 自回归：构造下一个输入（这里简化处理）
            # 在实际应用中，需要将预测结果转换回多通道格式
            # 这里我们使用一个简单的策略：保持其他通道不变，只更新功率通道
            next_input = torch.zeros(batch_size, self.C, self.E, device=device)

            # 通过CViTRNN单元更新状态
            cell_input = next_input
            for i, cell in enumerate(self.cells):
                h_states[i], c_states[i] = cell(cell_input, h_states[i], c_states[i])
                cell_input = h_states[i]

        # 堆叠预测结果
        predictions = torch.stack(predictions, dim=1)  # (batch, target_len, H, W)

        return predictions


class CViTRNNWithFullOutput(nn.Module):
    """
    CViTRNN的扩展版本，输出所有通道（用于训练时的多变量损失）
    """

    def __init__(self,
                 input_channels=16,
                 embedding_dim=128,
                 num_cells=2,
                 num_heads=8,
                 num_encoder_layers=3,
                 spatial_dims=(7, 8),
                 dropout=0.1):
        super().__init__()

        self.C = input_channels
        self.E = embedding_dim
        self.num_cells = num_cells
        self.H, self.W = spatial_dims

        # 混合嵌入层
        self.hybrid_embedding = HybridEmbeddingLayer(
            input_channels, embedding_dim, spatial_dims
        )

        # 多个CViTRNN单元
        self.cells = nn.ModuleList([
            CViTRNNCell(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                num_encoder_layers=num_encoder_layers,
                dropout=dropout if i < num_cells - 1 else 0
            )
            for i in range(num_cells)
        ])

        self.output_projection = nn.Linear(embedding_dim, self.H * self.W)

    def forward(self, x, target_len=6):

        batch_size, seq_len, H, W, C = x.shape
        device = x.device

        # 初始化状态
        h_states = [torch.zeros(batch_size, self.C, self.E, device=device)
                    for _ in range(self.num_cells)]
        c_states = [torch.zeros(batch_size, self.C, self.E, device=device)
                    for _ in range(self.num_cells)]

        warm_up_outputs = []

        for t in range(seq_len):
            x_t = x[:, t]
            x_embed = self.hybrid_embedding(x_t)

            cell_input = x_embed
            for i, cell in enumerate(self.cells):
                h_states[i], c_states[i] = cell(cell_input, h_states[i], c_states[i])
                cell_input = h_states[i]

            if t > 0:
                final_hidden = h_states[-1]  # (batch, C, E)

                all_channels = []
                for c in range(self.C):
                    channel_pred = self.output_projection(final_hidden[:, c])
                    channel_pred = channel_pred.reshape(batch_size, H, W, 1)
                    all_channels.append(channel_pred)

                frame_pred = torch.cat(all_channels, dim=-1)  # (batch, H, W, C)
                warm_up_outputs.append(frame_pred)

        # Phase 2: Prediction phase
        predictions = []

        for _ in range(target_len):
            final_hidden = h_states[-1]

            # 重建所有通道
            all_channels = []
            for c in range(self.C):
                channel_pred = self.output_projection(final_hidden[:, c])
                channel_pred = channel_pred.reshape(batch_size, H, W, 1)
                all_channels.append(channel_pred)

            frame_pred = torch.cat(all_channels, dim=-1)
            predictions.append(frame_pred)

            # 自回归更新
            x_embed = self.hybrid_embedding(frame_pred)
            cell_input = x_embed
            for i, cell in enumerate(self.cells):
                h_states[i], c_states[i] = cell(cell_input, h_states[i], c_states[i])
                cell_input = h_states[i]

        warm_up_outputs = torch.stack(warm_up_outputs, dim=1) if warm_up_outputs else None
        predictions = torch.stack(predictions, dim=1)

        return warm_up_outputs, predictions


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = CViTRNN(
        input_channels=16,
        embedding_dim=128,
        num_cells=2,
        num_heads=8,
        num_encoder_layers=3,
        spatial_dims=(7, 8),
        dropout=0.1
    )

    # 创建测试输入
    batch_size = 4
    seq_len = 10
    H, W = 7, 8
    C = 16
    x = torch.randn(batch_size, seq_len, H, W, C)

    # 前向传播
    predictions = model(x, target_len=6)
    print(f"Input shape: {x.shape}")
    print(f"Predictions shape: {predictions.shape}")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")