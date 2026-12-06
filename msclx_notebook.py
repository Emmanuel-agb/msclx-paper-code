# ================= CELL 1: Imports & Global Setup =================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score

import math
import random
from typing import List

# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ================= CELL 2: Modulation Generators =================

import numpy as np

def generate_psk(num_symbols, M):
    bits = np.random.randint(0, M, num_symbols)
    phases = 2 * np.pi * bits / M
    symbols = np.exp(1j * phases)
    return symbols

def generate_qam(num_symbols, M):
    m_side = int(np.sqrt(M))
    assert m_side ** 2 == M
    bits_i = np.random.randint(0, m_side, num_symbols)
    bits_q = np.random.randint(0, m_side, num_symbols)
    const_i = 2 * bits_i - (m_side - 1)
    const_q = 2 * bits_q - (m_side - 1)
    symbols = const_i + 1j * const_q
    symbols /= np.sqrt((2.0/3.0)*(M-1))  # normalize average power
    return symbols

def generate_fsk(num_symbols, M, h=0.5):
    bits = np.random.randint(0, M, num_symbols)
    phase = np.cumsum(2 * np.pi * h * bits)
    symbols = np.exp(1j * phase)
    return symbols

def generate_ask(num_symbols, M):
    levels = np.arange(1, M+1)
    idx = np.random.randint(0, M, num_symbols)
    amp = levels[idx] - (M+1)/2.0
    symbols = amp + 0j
    symbols /= np.sqrt((M**2 - 1)/12.0)  # normalize
    return symbols

def generate_apsk(num_symbols, rings=(4, 12), radii=(1.0, 2.0)):
    M = sum(rings)
    phases = []
    amps = []
    for r_count, r in zip(rings, radii):
        ph = np.linspace(0, 2*np.pi, r_count, endpoint=False)
        phases.extend(ph.tolist())
        amps.extend([r] * r_count)
    phases = np.array(phases)
    amps = np.array(amps)
    idx = np.random.randint(0, M, num_symbols)
    symbols = amps[idx] * np.exp(1j * phases[idx])
    symbols /= np.sqrt(np.mean(np.abs(symbols)**2))
    return symbols

# ================= CELL 3: Channel & Impairments =================

import numpy as np

def apply_multipath(signal, fs=200e3):
    # 5-tap multipath
    delays_ms = np.array([0.0, 0.25, 0.5, 1.0, 1.75])
    gains_db = np.array([0.0, -2.5, -5.0, -7.5, -12.5])
    gains = 10.0**(gains_db / 20.0)

    taps = np.zeros(int(delays_ms[-1] * 1e-3 * fs) + 1, dtype=np.complex64)
    for d, g in zip(delays_ms, gains):
        idx = int(d * 1e-3 * fs)
        taps[idx] += g

    return np.convolve(signal, taps, mode='same')

def apply_doppler(signal, max_fd=5.0, fs=200e3):
    fd = np.random.uniform(-max_fd, max_fd)
    n = np.arange(len(signal))
    phase = 2 * np.pi * fd * n / fs
    return signal * np.exp(1j * phase)

def apply_cfo(signal, max_off=0.005):
    off = np.random.uniform(-max_off, max_off)
    n = np.arange(len(signal))
    phase = 2 * np.pi * off * n
    return signal * np.exp(1j * phase)

def apply_iq_imbalance(signal, amp_range=(0.95, 1.05), phase_std_deg=4.0):
    amp_imb = np.random.uniform(amp_range[0], amp_range[1])
    phase_imb = np.deg2rad(np.random.randn() * phase_std_deg)
    i = np.real(signal)
    q = np.imag(signal)
    i_new = amp_imb * i
    q_new = q * np.cos(phase_imb) + i * np.sin(phase_imb)
    return i_new + 1j * q_new

def add_awgn(signal, snr_db):
    power = np.mean(np.abs(signal)**2)
    snr_linear = 10.0**(snr_db / 10.0)
    noise_power = power / snr_linear
    noise = (np.sqrt(noise_power/2.0) *
             (np.random.randn(len(signal)) + 1j*np.random.randn(len(signal))))
    return signal + noise

# ================= CELL 4: Constellation Image Rendering =================

import numpy as np

def signal_to_constellation_image(signal, img_size=64):
    i = np.real(signal)
    q = np.imag(signal)

    i_std = np.std(i) + 1e-9
    q_std = np.std(q) + 1e-9
    i_norm = i / (3.0 * i_std)
    q_norm = q / (3.0 * q_std)

    i_clip = np.clip(i_norm, -1.5, 1.5)
    q_clip = np.clip(q_norm, -1.5, 1.5)

    H, xedges, yedges = np.histogram2d(
        i_clip, q_clip,
        bins=img_size,
        range=[[-1.5, 1.5], [-1.5, 1.5]]
    )
    H = H / (H.max() + 1e-9)
    img = H.astype(np.float32)
    return img  # (H, W)

# ================= CELL 5: Modulation Registry & Dataset =================

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List

MOD_REGISTRY = {
    "BPSK":   lambda n: generate_psk(n, 2),
    "QPSK":   lambda n: generate_psk(n, 4),
    "8PSK":   lambda n: generate_psk(n, 8),
    "16PSK":  lambda n: generate_psk(n, 16),
    "4QAM":   lambda n: generate_qam(n, 4),
    "16QAM":  lambda n: generate_qam(n, 16),
    "32QAM":  lambda n: generate_qam(n, 32),
    "64QAM":  lambda n: generate_qam(n, 64),
    "128QAM": lambda n: generate_qam(n, 128),
    "256QAM": lambda n: generate_qam(n, 256),
    "4ASK":   lambda n: generate_ask(n, 4),
    "8ASK":   lambda n: generate_ask(n, 8),
    "2FSK":   lambda n: generate_fsk(n, 2),
    "4FSK":   lambda n: generate_fsk(n, 4),
    "8FSK":   lambda n: generate_fsk(n, 8),
    "APSK16": lambda n: generate_apsk(n, rings=(4, 12), radii=(1.0, 2.2)),
}

class ConstellationDataset(Dataset):
    def __init__(self, mod_list: List[str],
                 num_per_class: int = 300,
                 snr_range=(-10, 20),
                 num_samples=256):
        self.samples = []
        self.labels = []
        self.label_map = {m: idx for idx, m in enumerate(mod_list)}
        self.mod_list = mod_list

        for m in mod_list:
            gen = MOD_REGISTRY[m]
            print("Generating:", m)
            for _ in range(num_per_class):
                sig = gen(num_samples)
                sig = apply_multipath(sig)
                sig = apply_doppler(sig)
                sig = apply_cfo(sig)
                sig = apply_iq_imbalance(sig)
                snr_db = np.random.choice(np.arange(snr_range[0],
                                                    snr_range[1] + 1, 3))
                sig = add_awgn(sig, snr_db)
                img = signal_to_constellation_image(sig, img_size=64)
                self.samples.append(img)
                self.labels.append(self.label_map[m])

        self.samples = np.stack(self.samples)  # (N, 64, 64)
        self.labels = np.array(self.labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.samples[idx]
        img = np.expand_dims(img, 0)  # (1, 64, 64)
        return torch.from_numpy(img), int(self.labels[idx])

# ================= CELL 6: MSCL-X Encoder & Projection Head =================

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class EncoderMSCL(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        self.stem = ConvBlock(1, 32, stride=1)
        self.b1 = ConvBlock(32, 64, stride=2)   # 32x32
        self.b2 = ConvBlock(64, 128, stride=2)  # 16x16
        self.b3 = ConvBlock(128, 256, stride=2) # 8x8
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, emb_dim)

    def forward(self, x):
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.pool(x).view(x.size(0), -1)
        emb = self.fc(x)
        emb = F.normalize(emb, dim=-1)
        return emb

class ProjectionHead(nn.Module):
    def __init__(self, in_dim=128, proj_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim)
        )

    def forward(self, x):
        z = self.mlp(x)
        z = F.normalize(z, dim=-1)
        return z

# Instantiate encoder & projector
encoder = EncoderMSCL(emb_dim=128).to(device)
projector = ProjectionHead(in_dim=128, proj_dim=64).to(device)

print("Encoder params:", sum(p.numel() for p in encoder.parameters())/1e6, "M")

# ================= CELL 7: SupCon Loss & Episodic Sampler =================

import torch
import numpy as np

def supervised_contrastive_loss(z, labels, temperature=0.1):
    device = z.device
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(device)  # (B, B)

    logits = torch.div(torch.matmul(z, z.T), temperature)
    logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0)).to(device)
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

    pos_mask = mask.sum(1)
    mean_log_prob_pos = (mask * log_prob).sum(1) / (pos_mask + 1e-9)

    loss = -mean_log_prob_pos.mean()
    return loss

def sample_episode(dataset, n_way=5, k_shot=5, q_query=10):
    X = dataset.samples
    y = dataset.labels
    classes = np.unique(y)
    chosen = np.random.choice(classes, n_way, replace=False)

    support_imgs = []
    support_labels = []
    query_imgs = []
    query_labels = []

    for i, c in enumerate(chosen):
        idx = np.where(y == c)[0]
        idx = np.random.choice(idx, k_shot + q_query, replace=False)
        s_idx = idx[:k_shot]
        q_idx = idx[k_shot:]

        support_imgs.append(X[s_idx])
        support_labels.append(np.full(k_shot, i))
        query_imgs.append(X[q_idx])
        query_labels.append(np.full(q_query, i))

    support_imgs = torch.from_numpy(np.concatenate(support_imgs))[:, None, :, :]
    query_imgs = torch.from_numpy(np.concatenate(query_imgs))[:, None, :, :]
    support_labels = torch.from_numpy(np.concatenate(support_labels))
    query_labels = torch.from_numpy(np.concatenate(query_labels))
    return support_imgs.float(), support_labels.long(), query_imgs.float(), query_labels.long()

# ================= CELL 8: Meta-Training Loop =================

import torch

def meta_train(encoder, projector, dataset,
               n_way=5, k_shot=5, q_query=10,
               episodes=200, lr=1e-3, device="cpu"):
    encoder.to(device)
    projector.to(device)
    params = list(encoder.parameters()) + list(projector.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    encoder.train()
    projector.train()

    for ep in range(episodes):
        s_x, s_y, q_x, q_y = sample_episode(dataset, n_way, k_shot, q_query)
        s_x, s_y = s_x.to(device), s_y.to(device)
        q_x, q_y = q_x.to(device), q_y.to(device)

        all_x = torch.cat([s_x, q_x], dim=0)
        all_y = torch.cat([s_y, q_y], dim=0)

        emb = encoder(all_x)
        z = projector(emb)
        loss = supervised_contrastive_loss(z, all_y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep + 1) % 20 == 0:
            print(f"[Episode {ep+1}/{episodes}] Loss: {loss.item():.4f}")

    return encoder, projector

# ================= CELL 9: Gaussian Prototypes & Few-Shot Eval =================

import torch
import numpy as np
from sklearn.metrics import f1_score

def fit_gaussian_prototypes(encoder, support_imgs, support_labels, device="cpu"):
    encoder.eval()
    support_imgs = support_imgs.to(device)
    with torch.no_grad():
        emb = encoder(support_imgs)
    emb = emb.cpu().numpy()
    labels = support_labels.numpy()
    classes = np.unique(labels)

    means = {}
    covs = {}
    for c in classes:
        idx = np.where(labels == c)[0]
        feats = emb[idx]
        mu = feats.mean(axis=0)
        cov = np.cov(feats.T) + 1e-3 * np.eye(feats.shape[1])
        means[int(c)] = mu
        covs[int(c)] = cov
    return means, covs

def mahalanobis_distance(x, mu, cov_inv):
    diff = x - mu
    return np.sqrt(np.dot(np.dot(diff, cov_inv), diff))

def few_shot_eval(encoder, dataset, n_way=5, k_shot=5, q_query=20, device="cpu"):
    s_x, s_y, q_x, q_y = sample_episode(dataset, n_way, k_shot, q_query)
    means, covs = fit_gaussian_prototypes(encoder, s_x, s_y, device=device)

    encoder.eval()
    with torch.no_grad():
        q_emb = encoder(q_x.to(device)).cpu().numpy()

    preds = []
    for feat in q_emb:
        best_c = None
        best_d = 1e9
        for c in means:
            cov_inv = np.linalg.inv(covs[c])
            d = mahalanobis_distance(feat, means[c], cov_inv)
            if d < best_d:
                best_d = d
                best_c = c
        preds.append(best_c)

    preds = np.array(preds)
    y_true = q_y.numpy()
    acc = (preds == y_true).mean()
    f1 = f1_score(y_true, preds, average='macro')
    return acc, f1, preds, y_true

# ================= CELL 10: Visualization Utilities =================

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

def plot_sample_constellations(dataset, num_mods=4):
    fig, axes = plt.subplots(1, num_mods, figsize=(4*num_mods, 4))
    label_to_mod = {v: k for k, v in dataset.label_map.items()}
    classes = np.random.choice(list(label_to_mod.keys()), num_mods, replace=False)

    for ax, c in zip(axes, classes):
        idx = np.where(dataset.labels == c)[0]
        idx = np.random.choice(idx, 1)[0]
        img = dataset.samples[idx]
        ax.imshow(img, cmap='viridis', origin='lower')
        ax.set_title(label_to_mod[c])
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True label',
        xlabel='Predicted label'
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.show()

def plot_embedding_tsne(encoder, dataset, num_samples=1000, device="cpu"):
    encoder.to(device)
    encoder.eval()

    num_samples = min(num_samples, len(dataset))
    idx = np.random.choice(len(dataset), num_samples, replace=False)
    imgs = torch.from_numpy(dataset.samples[idx])[:, None, :, :].float().to(device)
    labels = dataset.labels[idx]

    with torch.no_grad():
        emb = encoder(imgs).cpu().numpy()

    tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto',
                init='random', n_iter=1000)
    emb_2d = tsne.fit_transform(emb)

    plt.figure(figsize=(6, 6))
    plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels, s=10, alpha=0.7)
    plt.title("t-SNE Embedding of Constellation Features")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.show()

# ================= CELL 11: Build Dataset & Train =================

# Example training modulation portfolio
train_mods = [
    "BPSK", "QPSK", "8PSK", "16PSK",
    "4QAM", "16QAM", "32QAM", "64QAM",
    "4ASK", "8ASK"
]

train_ds = ConstellationDataset(train_mods,
                                num_per_class=300,  # increase for final thesis runs
                                snr_range=(-10, 20),
                                num_samples=256)

print("Total training samples:", len(train_ds))

# Re-instantiate encoder & projector for training
encoder = EncoderMSCL(emb_dim=128).to(device)
projector = ProjectionHead(in_dim=128, proj_dim=64).to(device)

encoder, projector = meta_train(
    encoder, projector, train_ds,
    n_way=5, k_shot=5, q_query=10,
    episodes=200, lr=1e-3, device=device
)

# ================= CELL 12: Generate Diagrams =================

# 1) Sample constellation figures
plot_sample_constellations(train_ds, num_mods=4)

# 2) Few-shot evaluation + confusion matrix
acc, f1, preds, y_true = few_shot_eval(
    encoder, train_ds,
    n_way=5, k_shot=5, q_query=20,
    device=device
)

print("Few-shot Accuracy:", round(acc, 3), "Macro-F1:", round(f1, 3))

class_names = [f"Class {i}" for i in range(len(np.unique(y_true)))]
plot_confusion_matrix(y_true, preds, class_names)

# 3) t-SNE embedding visualization
plot_embedding_tsne(encoder, train_ds, num_samples=800, device=device)
