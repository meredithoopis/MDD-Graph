import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, WavLMModel

class L1_WAVLM_AUX_MDD(Wav2Vec2PreTrainedModel):
    def __init__(
        self,
        config,
        vocab_size: int,
        pad_id: int,
        num_l1: int,
        lambda_l1: float = 0.2,  # weight for L1 CE loss 
        wavlm_name: str = "microsoft/wavlm-base",
        wav2vec2_name: str = "facebook/wav2vec2-large-xlsr-53",
    ):
        super().__init__(config)

        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.num_l1 = num_l1
        self.lambda_l1 = lambda_l1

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

        self.wavlm = WavLMModel.from_pretrained(wavlm_name)
        Hw = self.wavlm.config.hidden_size

        self.wavlm_proj = nn.Identity() if Hw == H else nn.Linear(Hw, H)
        self.l1_head = nn.Sequential(
            nn.Linear(H, H),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(H, num_l1),
        )

        self.ctc_head = nn.Linear(H * 3, vocab_size)

        self.post_init()

    def _encode_linguistic(self, canonical: torch.Tensor) -> torch.Tensor:
        """
        canonical: (B, T_can)
        returns: (B, T_can, H)
        """
        emb = self.ph_embed(canonical)  # (B,T,H)
        lengths = canonical.ne(self.pad_id).sum(dim=1).clamp(min=1).cpu()

        # pack -> LSTM -> unpack
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths=lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.ph_lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=canonical.size(1)
        )
        return out

    def _align_time(self, x: torch.Tensor, T: int) -> torch.Tensor:
        """
        Align time dimension to T using linear interpolation.
        x: (B, Tx, H)
        return: (B, T, H)
        """
        if x.size(1) == T:
            return x
        # interpolate expects (B, C, T)
        x_t = x.transpose(1, 2)  # (B,H,Tx)
        x_t = F.interpolate(x_t, size=T, mode="linear", align_corners=False)
        return x_t.transpose(1, 2)  # (B,T,H)

    def forward(self, audio_input, canonical, l1_ids=None, audio_mask=None, return_aux=False):
        """
        Returns:
          logits_ctc: (B, T_audio, vocab)
          l1_logits: (B, num_l1) if return_aux or l1_ids provided
        """
        # Wav2Vec2 acoustic
        if audio_mask is None:
            acoustic = self.wav2vec2(audio_input).last_hidden_state  # (B,T,H)
        else:
            acoustic = self.wav2vec2(audio_input, attention_mask=audio_mask).last_hidden_state

        B, T, H = acoustic.shape

        # Linguistic: LSTM over canonical
        linguistic = self._encode_linguistic(canonical)  # (B,T_can,H)

        # Cross-attn: audio queries linguistic
        Q = self.linear_q(acoustic)
        K = self.linear_k(linguistic)
        V = self.linear_v(linguistic)

        context, _ = self.cross_attn(
            Q, K, V,
            key_padding_mask=canonical.eq(self.pad_id),
        )  # (B,T,H)

        # WavLM branch
        wavlm_out = self.wavlm(audio_input).last_hidden_state  # (B,Tw,Hw)
        wavlm_out = self.wavlm_proj(wavlm_out)                 # (B,Tw,H)

        # L1 logits from pooled WavLM
        wavlm_pool = wavlm_out.mean(dim=1)  # (B,H)
        l1_logits = self.l1_head(wavlm_pool)  # (B,num_l1)

        # Align WavLM frame to Wav2Vec2 time T and fuse
        wavlm_frame = self._align_time(wavlm_out, T)  # (B,T,H)

        fused = torch.cat([acoustic, context, wavlm_frame], dim=-1)  # (B,T,3H)
        logits_ctc = self.ctc_head(fused)  # (B,T,vocab)

        if return_aux or (l1_ids is not None):
            return logits_ctc, l1_logits
        return logits_ctc