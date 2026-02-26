import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel

class L1_COND_MDD(Wav2Vec2PreTrainedModel):
    def __init__(
        self,
        config,
        vocab_size: int,
        pad_id: int,
        num_l1: int,
        wav2vec2_name: str = "facebook/wav2vec2-large-xlsr-53",
    ):
        super().__init__(config)

        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.num_l1 = num_l1

        # Acoustic encoder
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_name)
        H = self.wav2vec2.config.hidden_size  # 1024

        # Linguistic encoder: Embedding + LSTM
        self.ph_embed = nn.Embedding(vocab_size, H, padding_idx=pad_id)
        nn.init.xavier_uniform_(self.ph_embed.weight, gain=0.5)
        with torch.no_grad():
            self.ph_embed.weight[pad_id].zero_()

        self.ph_lstm = nn.LSTM(
            input_size=H,
            hidden_size=H,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        # Cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=H,
            num_heads=16,
            dropout=0.2,
            batch_first=True,
        )
        self.linear_q = nn.Linear(H, H)
        self.linear_k = nn.Linear(H, H)
        self.linear_v = nn.Linear(H, H)

        # L1 conditioning: language id -> embedding 
        self.l1_embed = nn.Embedding(num_l1, H)
        nn.init.normal_(self.l1_embed.weight, mean=0.0, std=0.02)

        self.fuse_proj = nn.Linear(H * 2, H)
        self.ctc_head  = nn.Linear(H, vocab_size)

        self.post_init()

    def _encode_linguistic(self, canonical: torch.Tensor) -> torch.Tensor:
        emb = self.ph_embed(canonical)  # (B,T_can,H)
        lengths = canonical.ne(self.pad_id).sum(dim=1).clamp(min=1).cpu()

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths=lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.ph_lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=canonical.size(1)
        )
        return out  # (B,T_can,H)

    def forward(self, audio_input, canonical, l1_ids, audio_mask=None):
        # Acoustic (Wav2Vec2)
        if audio_mask is None:
            acoustic = self.wav2vec2(audio_input).last_hidden_state  # (B,T,H)
        else:
            acoustic = self.wav2vec2(audio_input, attention_mask=audio_mask).last_hidden_state

        # Linguistic (canonical -> LSTM)
        linguistic = self._encode_linguistic(canonical)  # (B,T_can,H)

        # audio queries linguistic
        Q = self.linear_q(acoustic)
        K = self.linear_k(linguistic)
        V = self.linear_v(linguistic)

        context, _ = self.cross_attn(
            Q, K, V,
            key_padding_mask=canonical.eq(self.pad_id),
        )  # (B,T,H)

        fused = torch.cat([acoustic, context], dim=-1)   # (B,T,2H)
        fused = self.fuse_proj(fused)                    # (B,T,H)
        l1_vec = self.l1_embed(l1_ids).unsqueeze(1)      # (B,1,H)
        fused = fused + l1_vec                           # (B,T,H)

        logits = self.ctc_head(fused)                    # (B,T,V)
        return logits