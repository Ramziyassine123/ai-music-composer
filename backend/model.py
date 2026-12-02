"""The neural network: an LSTM that predicts the next music token.

Pipeline: token -> embedding (+ tonality embedding + style embedding) ->
2-layer LSTM -> one score per token. An LSTM reads a sequence step by step
and carries a memory of what it has seen, which is how it can keep a key,
rhythm and phrase in mind.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Callable, Dict, List, Optional, Sequence

class MusicLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int = 128,
                 hidden_size: int = 256, num_layers: int = 2, dropout: float = 0.3,
                 num_modes: int = 2, num_styles: int = 2, num_extra: int = 0):
        super(MusicLSTM, self).__init__()

        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)
        # Tonality (major/minor) and style (folk/classical) are added to every
        # step's input, so the model keeps them in mind however long the
        # melody runs
        self.mode_embedding = nn.Embedding(num_modes, embed_size)
        self.style_embedding = nn.Embedding(num_styles, embed_size)
        # Optional third condition. The chord model uses it for the theme's
        # length, so it knows how far it is from the end. Left out (num_extra=0)
        # for the melody model, which keeps its saved weights loadable.
        self.extra_embedding = nn.Embedding(num_extra, embed_size) if num_extra else None
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None, mode=None, style=None, extra=None):
        # x: (batch, steps) of token ids; mode/style: (batch,) of ids.
        # Adding the mode/style embedding to every step (rather than only
        # the first) means they still apply late in a long melody, where a
        # single starting token would have faded from the LSTM's memory.
        embedded = self.embedding(x)
        if mode is not None:
            embedded = embedded + self.mode_embedding(mode).unsqueeze(1)
        if style is not None:
            embedded = embedded + self.style_embedding(style).unsqueeze(1)
        if extra is not None and self.extra_embedding is not None:
            embedded = embedded + self.extra_embedding(extra).unsqueeze(1)
        lstm_out, hidden = self.lstm(embedded, hidden)
        lstm_out = self.dropout(lstm_out)
        output = self.fc(lstm_out)
        return output, hidden

    def generate(self, start_sequence: List[int], length: int = 32,
                 temperature: float = 1.0, device: str = 'cpu',
                 banned_tokens: Optional[List[int]] = None,
                 mode: int = 0, style: int = 0,
                 max_runs: Optional[Dict[int, int]] = None,
                 first_pitch_token: Optional[int] = None,
                 max_leap: Optional[int] = None,
                 step_ban: Optional[Callable[[int, List[int]], Sequence[int]]] = None
                 ) -> List[int]:
        """Sample a token sequence, one step at a time.

        Beyond the model's own probabilities, optional rules keep the
        melody playable:
          step_ban: called before every step with (step number, tokens so far)
            and returns the tokens that are not allowed at that step. Used to
            make a melody follow chords: which notes fit changes with the chord
            playing at that moment. Applied first, so it wins over the rules
            below if they conflict.
          max_runs: {token: n} - after n of that token in a row it is not
            allowed again, e.g. {HOLD: 16, REST: 6} so no note rings on
            forever and no silence drags on (the model over-favours HOLD when
            its pitch predictions are uncertain, as they are for piano).
          max_leap: a new pitch may be at most this many semitones from the
            previous one (pitch tokens are consecutive, one per semitone, from
            first_pitch_token). Stops the melody jumping around the keyboard.
        """
        self.eval()
        generated = start_sequence.copy()
        runs = {token: 0 for token in (max_runs or {})}
        last_pitch = next((t for t in reversed(start_sequence)
                           if first_pitch_token is not None and t >= first_pitch_token), None)

        with torch.no_grad():
            hidden = None
            input_seq = torch.tensor([start_sequence], dtype=torch.long).to(device)
            mode_tensor = torch.tensor([mode], dtype=torch.long).to(device)
            style_tensor = torch.tensor([style], dtype=torch.long).to(device)

            for _ in range(length):
                output, hidden = self.forward(input_seq, hidden, mode_tensor, style_tensor)
                logits = output[0, -1, :] / temperature
                # Temperature below 1 sharpens the distribution (safer notes),
                # above 1 flattens it (more surprising notes)
                if banned_tokens:
                    # -inf becomes probability 0 after the softmax
                    logits[banned_tokens] = float('-inf')

                if step_ban is not None:
                    banned_now = list(step_ban(len(generated) - len(start_sequence), generated))
                    if banned_now:
                        allowed_logits = logits.clone()
                        allowed_logits[banned_now] = float('-inf')
                        if not torch.isinf(allowed_logits).all():
                            logits = allowed_logits

                # The rules below only apply if they leave something to sample
                constrained = logits.clone()
                for token, limit in (max_runs or {}).items():
                    if runs[token] >= limit:
                        constrained[token] = float('-inf')
                if max_leap is not None and last_pitch is not None:
                    constrained[first_pitch_token:max(first_pitch_token, last_pitch - max_leap)] = float('-inf')
                    constrained[last_pitch + max_leap + 1:] = float('-inf')
                if not torch.isinf(constrained).all():
                    logits = constrained

                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, 1).item()
                for token in runs:
                    runs[token] = runs[token] + 1 if next_token == token else 0
                if first_pitch_token is not None and next_token >= first_pitch_token:
                    last_pitch = next_token
                generated.append(next_token)
                input_seq = torch.tensor([[next_token]], dtype=torch.long).to(device)

        return generated
