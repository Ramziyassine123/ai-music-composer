"""Train the chord-theme model on data/chord_themes.json (see prepare_chords.py).

Each training example is one theme: START, its chords, END. At every position
the model predicts the next token. It is also told the theme's mode (major or
minor), style (classical, indie, blues), section kind (intro, verse, chorus,
bridge, outro, other) and length, which is how it learns to
end a 6-chord theme after six chords and to make that last chord feel like an
ending. The styles are very uneven in size (about 3,400 classical themes
against 130,000 indie), so they are sampled at fixed shares instead of in
proportion to their size.

Run from backend/:  python train_chords.py
Saves the best epoch (by held-out loss) to saved_models/chords_model.pth.
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import chords as C
from model import MusicLSTM

THEMES_PATH = 'data/chord_themes.json'
MODEL_PATH = 'saved_models/chords_model.pth'
META_PATH = 'saved_models/chords_meta.json'
STYLES = ['classical', 'indie', 'blues']
MODES = ['major', 'minor']
MAX_LENGTH = C.MAX_THEME_LENGTH
# Share of each epoch drawn from each style
STYLE_SHARE = {'classical': 0.25, 'indie': 0.40, 'blues': 0.35}
MODEL_ARGS = dict(embed_size=128, hidden_size=256, num_layers=2, dropout=0.3,
                  num_modes=len(MODES), num_styles=len(STYLES), num_extra=C.EXTRA_SIZE)


class ThemeDataset(Dataset):
    def __init__(self, themes):
        self.themes = themes

    def __len__(self):
        return len(self.themes)

    def __getitem__(self, i):
        t = self.themes[i]
        tokens = [C.START] + t['chords'] + [C.END]
        return (torch.tensor(tokens[:-1]), torch.tensor(tokens[1:]),
                MODES.index(t['mode']), STYLES.index(t['style']),
                C.extra_index(C.kind_index(t['part']), len(t['chords'])))


def collate(batch):
    x = pad_sequence([b[0] for b in batch], batch_first=True, padding_value=C.PAD)
    y = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=-100)
    mode, style, length = (torch.tensor([b[k] for b in batch]) for k in (2, 3, 4))
    return x, y, mode, style, length


def evaluate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y, mode, style, length in loader:
            out, _ = model(x.to(device), mode=mode.to(device), style=style.to(device),
                           extra=length.to(device))
            loss = nn.functional.cross_entropy(out.reshape(-1, out.size(-1)), y.to(device).reshape(-1),
                                               ignore_index=-100, reduction='sum')
            total += loss.item()
            count += (y != -100).sum().item()
    model.train()
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--epoch-size', type=int, default=40000,
                        help="themes drawn per epoch")
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.002)
    args = parser.parse_args()

    with open(THEMES_PATH, encoding='utf-8') as f:
        themes = json.load(f)
    random.Random(1).shuffle(themes)

    # Hold out 5% of every style to notice memorising
    train, val = [], {s: [] for s in STYLES}
    seen = {s: 0 for s in STYLES}
    totals = {s: sum(t['style'] == s for t in themes) for s in STYLES}
    for t in themes:
        s = t['style']
        seen[s] += 1
        (val[s] if seen[s] > 0.95 * totals[s] else train).append(t)
    print({s: (totals[s], len(val[s])) for s in STYLES}, "(total, held out)")

    # Sample each style at its fixed share
    counts = {s: sum(t['style'] == s for t in train) for s in STYLES}
    weights = [STYLE_SHARE[t['style']] / counts[t['style']] for t in train]
    sampler = WeightedRandomSampler(weights, num_samples=args.epoch_size, replacement=True)
    loader = DataLoader(ThemeDataset(train), batch_size=args.batch_size, sampler=sampler,
                        collate_fn=collate)
    val_loaders = {s: DataLoader(ThemeDataset(v), batch_size=512, collate_fn=collate)
                   for s, v in val.items()}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MusicLSTM(C.VOCAB_SIZE, **MODEL_ARGS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs('saved_models', exist_ok=True)
    best = float('inf')
    for epoch in range(args.epochs):
        start = time.time()
        total, steps = 0.0, 0
        for x, y, mode, style, length in loader:
            x, y = x.to(device), y.to(device)
            out, _ = model(x, mode=mode.to(device), style=style.to(device),
                           extra=length.to(device))
            loss = nn.functional.cross_entropy(out.reshape(-1, out.size(-1)), y.reshape(-1),
                                               ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, steps = total + loss.item(), steps + 1

        val_loss = {s: evaluate(model, l, device) for s, l in val_loaders.items()}
        # Average the styles equally so the small classical set counts as much
        mean_val = sum(val_loss.values()) / len(val_loss)
        saved = ''
        if mean_val < best:
            best = mean_val
            torch.save(model.state_dict(), MODEL_PATH)
            with open(META_PATH, 'w', encoding='utf-8') as f:
                json.dump({'format': C.CHORD_FORMAT, 'vocab_size': C.VOCAB_SIZE,
                           'qualities': C.QUALITIES, 'styles': STYLES, 'modes': MODES,
                           'max_length': MAX_LENGTH, 'kinds': C.SECTION_KINDS,
                           'model_args': MODEL_ARGS,
                           'epoch': epoch + 1, 'val_loss': val_loss}, f, indent=1)
            saved = '  <- saved'
        print(f"Epoch {epoch + 1}/{args.epochs}  train {total / steps:.3f}  held-out "
              + "  ".join(f"{s} {v:.3f}" for s, v in val_loss.items())
              + f"  ({time.time() - start:.0f}s){saved}", flush=True)
    print(f"Done. Best held-out loss {best:.3f} saved to {MODEL_PATH}")


if __name__ == '__main__':
    main()
