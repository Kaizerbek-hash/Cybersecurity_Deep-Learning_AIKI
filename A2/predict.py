import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


# ---- Part 2: GRU Model ----
class LogGRU(nn.Module):
    def __init__(self, vocabulary_size, embedding_size=16, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=0)
        self.gru = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, tokens, lengths):
        embedded_events = self.embedding(tokens)
        packed_events = pack_padded_sequence(
            embedded_events, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden_state = self.gru(packed_events)
        logits = self.output(hidden_state[-1])
        return logits.squeeze(-1)


# ---- Part 1: Char CNN Model ----
class URLCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, num_filters=128, kernel_size=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)  # (B, C, L)
        x = self.relu(self.conv(x))
        x = x.max(dim=2).values  # global max pooling
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)


def parse_events(text):
    text = str(text).strip().strip('[]').replace(',', ' ')
    return text.split()


def score_logs(df, root, device, batch_size=256):
    settings_path = root / 'models' / 'gru_settings.json'
    model_path = root / 'models' / 'gru.pt'

    with open(settings_path, 'r') as f:
        settings = json.load(f)

    vocab = settings['vocab']
    max_length = settings['max_length']
    threshold = float(settings['threshold'])

    model = LogGRU(
        vocabulary_size=len(vocab) + 2,
        embedding_size=settings.get('embedding_size', 16),
        hidden_size=settings.get('hidden_size', 64),
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    scores = []
    event_lists = [parse_events(t) for t in df['events']]

    with torch.no_grad():
        for i in range(0, len(event_lists), batch_size):
            batch = event_lists[i:i + batch_size]
            seqs, lengths = [], []
            for evs in batch:
                ids = [vocab.get(e, 1) for e in evs[:max_length]]
                if not ids:
                    ids = [1]
                seqs.append(torch.tensor(ids, dtype=torch.long))
                lengths.append(len(ids))
            padded = pad_sequence(seqs, batch_first=True, padding_value=0).to(device)
            logits = model(padded, torch.tensor(lengths, dtype=torch.long))
            scores.extend(torch.sigmoid(logits).cpu().tolist())

    scores = np.array(scores, dtype=float)
    alerts = (scores >= threshold).astype(int)
    return scores, alerts, threshold


def score_urls(df, root, device, batch_size=256):
    cfg_path = root / 'cnn_threshold.json'
    model_path = root / 'best_url_cnn.pt'

    with open(cfg_path, 'r') as f:
        cfg = json.load(f)

    # Flexible key lookup for Part 1's saved JSON
    threshold = float(cfg.get('threshold', cfg.get('best_threshold', 0.5)))
    char_vocab = cfg.get('vocab', cfg.get('char_vocab', cfg.get('char2idx')))
    max_len = int(cfg.get('max_len', cfg.get('max_length', cfg.get('L', 200))))

    if char_vocab is None:
        raise KeyError(
            f"Could not find character vocabulary in {cfg_path}. "
            f"Keys found: {list(cfg.keys())}. Add your Part 1 char vocab to cnn_threshold.json."
        )

    state = torch.load(model_path, map_location=device, weights_only=True)
    # Infer vocab size directly from checkpoint if needed
    embed_key = next((k for k in state.keys() if 'embedding' in k and 'weight' in k), None)
    vocab_size = state[embed_key].shape[0] if embed_key else len(char_vocab) + 2

    model = URLCNN(vocab_size=vocab_size).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()

    scores = []
    urls = df['url'].astype(str).tolist()
    with torch.no_grad():
        for i in range(0, len(urls), batch_size):
            batch = urls[i:i + batch_size]
            arr = np.zeros((len(batch), max_len), dtype=np.int64)
            for r, u in enumerate(batch):
                for c_idx, ch in enumerate(u[:max_len]):
                    arr[r, c_idx] = char_vocab.get(ch, 1)
            x = torch.tensor(arr, dtype=torch.long, device=device)
            logits = model(x)
            scores.extend(torch.sigmoid(logits).cpu().tolist())

    scores = np.array(scores, dtype=float)
    alerts = (scores >= threshold).astype(int)
    return scores, alerts, threshold


def main():
    parser = argparse.ArgumentParser(description='SOC detector CLI for phishing URLs and HDFS logs.')
    parser.add_argument('--input', required=True, help='Input CSV with "url" or "events" column')
    parser.add_argument('--output', required=True, help='Output CSV path')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = pd.read_csv(args.input)

    if 'events' in df.columns:
        scores, alerts, thr = score_logs(df, root, device)
        mode = 'HDFS Log GRU'
    elif 'url' in df.columns:
        scores, alerts, thr = score_urls(df, root, device)
        mode = 'Phishing URL CNN'
    else:
        raise ValueError(f"Input CSV must contain either a 'url' or 'events' column. Found: {list(df.columns)}")

    df['score'] = np.round(scores, 6)
    df['alert'] = alerts

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[{mode}] Scored {len(df)} rows (threshold={thr:.4f}). Saved to {out_path}")


if __name__ == '__main__':
    main()