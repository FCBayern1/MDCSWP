import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(
            x,
            self.weight.shape,
            self.weight,
            self.bias if self.bias is not None else None,
            eps=1e-5
        )


class ResBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.fc3 = nn.Linear(input_dim, output_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.ln = LayerNorm(output_dim, bias=bias)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = out + self.fc3(x)
        out = self.ln(out)
        return out


class Model(nn.Module):
    def __init__(self, configs, bias=True, feature_encode_dim=2, real_feature_dim=8):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.hidden_dim = configs.d_model
        self.res_hidden = configs.d_model
        self.encoder_num = configs.e_layers
        self.decoder_num = configs.d_layers
        self.feature_encode_dim = feature_encode_dim
        self.decode_dim = configs.c_out
        self.temporalDecoderHidden = configs.d_ff
        self.feature_dim = real_feature_dim
        self.dropout = configs.dropout

        self.feature_encoder = ResBlock(
            self.feature_dim, self.res_hidden, self.feature_encode_dim, self.dropout, bias
        )

        self.encoders_initialized = False  # 延迟构造 encoder，根据 x_combined 实际维度初始化

        self.decoders = nn.Sequential(
            *[ResBlock(self.hidden_dim, self.res_hidden, self.hidden_dim, self.dropout, bias)
              for _ in range(self.decoder_num - 1)],
            ResBlock(self.hidden_dim, self.res_hidden, self.decode_dim * self.pred_len, self.dropout, bias)
        )

        self.temporalDecoder = ResBlock(
            self.decode_dim + self.feature_encode_dim,
            self.temporalDecoderHidden,
            1,
            self.dropout,
            bias
        )

        self.residual_proj = nn.Linear(self.seq_len, self.pred_len, bias=bias)

    def init_encoders(self, input_dim, dropout, bias):
        self.encoders = nn.Sequential(
            ResBlock(input_dim, self.res_hidden, self.hidden_dim, dropout, bias),
            *[ResBlock(self.hidden_dim, self.res_hidden, self.hidden_dim, dropout, bias)
              for _ in range(self.encoder_num - 1)]
        )
        self.encoders_initialized = True

    def forecast(self, x_enc, x_mark_enc, x_dec, batch_y_mark):
        means = x_enc.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc_norm = (x_enc - means) / stdev
        x_enc_feat = x_enc_norm.reshape(x_enc_norm.shape[0], -1)  # [B, L]

        mark_all = torch.cat([x_mark_enc, batch_y_mark], dim=1)   # [B, L+H, F]
        feat_all = self.feature_encoder(mark_all)                 # [B, L+H, C]
        feat_flat = feat_all.reshape(feat_all.shape[0], -1)       # [B, (L+H)*C]

        x_combined = torch.cat([x_enc_feat, feat_flat], dim=-1)   # [B, ?]


        if not self.encoders_initialized:
            self.init_encoders(x_combined.shape[-1], dropout=self.dropout, bias=True)

        hidden = self.encoders(x_combined)                        # [B, hidden_dim]

        decoded_raw = self.decoders(hidden)                       # [B, pred_len * decode_dim]
        B = decoded_raw.shape[0]
        assert decoded_raw.shape[1] == self.pred_len * self.decode_dim, \
            f"Decoder output shape mismatch: got {decoded_raw.shape[1]}, expected {self.pred_len * self.decode_dim}"

        decoded = decoded_raw.view(B, self.pred_len, self.decode_dim)  # [B, pred_len, decode_dim]

        feat_pred = feat_all[:, -self.pred_len:]                    # [B, pred_len, C]

        dec_input = torch.cat([feat_pred, decoded], dim=-1)       # [B, pred_len, C + decode_dim]


        dec_out = self.temporalDecoder(dec_input).squeeze(-1)     # [B, pred_len]
        dec_out = dec_out * stdev[:, 0].unsqueeze(1).repeat(1, self.pred_len)
        dec_out = dec_out + means[:, 0].unsqueeze(1).repeat(1, self.pred_len)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, batch_y_mark, mask=None):
        if batch_y_mark is None:
            batch_y_mark = torch.zeros((x_enc.shape[0], self.seq_len + self.pred_len, self.feature_dim)).to(x_enc.device).detach()
        else:
            batch_y_mark = torch.cat([x_mark_enc, batch_y_mark[:, -self.pred_len:, :]], dim=1)

        return self.forecast(
            x_enc.squeeze(-1), x_mark_enc, x_dec.squeeze(-1), batch_y_mark
        )
