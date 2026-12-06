#!/usr/bin/env python3
"""
CORRECTED data generation for MSCL-X — simulation corrections to the
thesis notebook (msclx_notebook.py), which remains UNTOUCHED as the
faithful reference implementation.

Every deviation from the notebook code is listed here so the paper can
disclose them as simulation corrections. The diagnosis that motivates
each fix is in diagnosis.md (sections cited per item). The encoder,
projection head, SupCon loss and episodic training/eval protocol are
NOT redefined here — the corrected runs import them from the notebook
namespace (via open_set_eval.load_notebook_namespace), unchanged.

DEVIATIONS FROM msclx_notebook.py
---------------------------------
1. MULTIPATH DELAYS IN SYMBOLS (diagnosis.md S2, S6.1).
   Notebook: tap delays 0/0.25/0.5/1.0/1.75 ms at fs = 200 kHz land at
   symbol offsets 0/50/100/200/350, but a signal is only 256 symbols at
   1 sample/symbol, so every output sample blends 2-4 independent
   symbols and all classes smear into near-identical blobs.
   Corrected: the SAME five tap gains (0, -2.5, -5, -7.5, -12.5 dB)
   are kept, but the delays are expressed in symbols: taps at symbol
   offsets 0, 1, 2, 4, 7. A clean BPSK signal then still shows two
   dominant clusters after the channel (verified in
   verify_corrected.py).

2. CFO CAPPED (diagnosis.md S2, S6.2).
   Notebook: max_off = 0.005 cycles/sample -> up to 1.28 full turns of
   rotation across one 256-symbol signal, destroying the absolute-angle
   information that separates the PSK family.
   Corrected: max_off = 2e-4 cycles/sample -> at most ~0.05 turns per
   signal.

3. FSK GENERATOR REPLACED (diagnosis.md S2, S4, S6.3).
   Notebook: generate_fsk uses UNCENTRED symbol values {0..M-1} with
   h = 0.5, so every phase step is a multiple of pi and every FSK
   symbol is exactly +1 or -1 — for 2FSK, 4FSK and 8FSK alike, i.e.
   the outputs are numerically identical to BPSK.
   Corrected: non-continuous-phase FSK. Each symbol is the phasor of
   its tone at a fixed reference phase,
       value = exp(2j*pi*h*a_k),   a_k in {-(M-1)/2, ..., (M-1)/2},
   with h = 0.3 (chosen so h*(a_i - a_j) is never an integer for
   tone-index differences up to 7, which keeps all M tone phasors
   distinct modulo 2*pi for M = 2, 4, 8).
   Why not continuous-phase FSK (CPFSK)? At symbol
   rate, a CPFSK phase walk with rational h lands every order on the
   SAME phase lattice (the increments of 2/4/8-FSK are all multiples
   of one base step), so the rendered scatter sets coincide across
   orders — the scatter plot has no time axis and cannot represent
   frequency trajectories. The fixed-reference-phase representation
   keeps the M tone symbols distinct: 2FSK has 2 symbol values,
   4FSK 4, 8FSK 8, none equal to BPSK's {+1, -1} (verified in
   verify_corrected.py). This must be stated in the paper's dataset
   section.

4. QPSK / 4QAM MERGED (diagnosis.md S2, S6.4).
   4QAM is the QPSK constellation rotated by 45 degrees; as separate
   classes they cap each other whenever rotation is present. The
   corrected registry has NO "4QAM" entry; the single 4-point class
   is "QPSK" (standard AMC practice treats them as one class).

5. JOINT RENDERING NORMALISATION (diagnosis.md S4, S6.5).
   Notebook: I and Q are divided by their SEPARATE per-image standard
   deviations, randomly stretching each image's geometry and
   discarding absolute amplitude (an ASK cue).
   Corrected: both axes are divided by one joint scale, 3 * std of
   the complex signal, so geometry and relative amplitude survive.

6. SNR FLOOR RAISED (diagnosis.md S2, S6.6).
   Notebook: SNR drawn from {-10, -7, ..., +20} dB, so ~27% of images
   sit at <= -1 dB where the constellation is essentially a noise
   blob whose only learnable content is a memorisable noise
   fingerprint. Corrected default: {-4, -1, ..., +20} dB.

NOT deviations (kept identical to the notebook / project history):
   * PSK, square-QAM, ASK and APSK symbol generators.
   * Cross-QAM construction for non-square M (32QAM, 128QAM): the
     square-grid-minus-corners construction already established in
     run_full.py / conv_run.py / open_set_eval.py, kept so results
     stay comparable with the earlier runs.
   * Doppler (max_fd = 5 Hz at fs = 200 kHz; diagnosis S4 ruled it
     negligible) and IQ imbalance (mild) — parameters unchanged.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Symbol generators (notebook Cell 2, with the FSK replacement and the
# project's established cross-QAM construction for non-square M)
# ---------------------------------------------------------------------------

def generate_psk(num_symbols, M):
    bits = np.random.randint(0, M, num_symbols)
    phases = 2 * np.pi * bits / M
    symbols = np.exp(1j * phases)
    return symbols


def generate_qam(num_symbols, M):
    m_side = int(np.sqrt(M))
    if m_side ** 2 == M:
        bits_i = np.random.randint(0, m_side, num_symbols)
        bits_q = np.random.randint(0, m_side, num_symbols)
        const_i = 2 * bits_i - (m_side - 1)
        const_q = 2 * bits_q - (m_side - 1)
        symbols = const_i + 1j * const_q
        symbols /= np.sqrt((2.0 / 3.0) * (M - 1))  # unit average power
        return symbols
    # Cross-QAM for non-square M (32, 128): square grid minus corner
    # blocks, unit average power — identical to run_full.py /
    # conv_run.py / open_set_eval.py.
    side = int(np.ceil(np.sqrt(M)))
    excess = side * side - M
    k = int(np.sqrt(excess / 4))
    assert 4 * k * k == excess, "no cross-QAM construction for M=%d" % M
    vals = 2 * np.arange(side) - (side - 1)
    lim = (side - 1) - 2 * k
    pts = np.array([i + 1j * q for i in vals for q in vals
                    if not (abs(i) > lim and abs(q) > lim)])
    assert len(pts) == M
    symbols = pts[np.random.randint(0, M, num_symbols)]
    return symbols / np.sqrt(np.mean(np.abs(pts) ** 2))


def generate_fsk(num_symbols, M, h=0.3):
    """CORRECTED FSK (deviation 3, see module header).

    Non-continuous-phase FSK: each symbol is the phasor of its tone at
    a fixed reference phase, exp(2j*pi*h*a_k), with centred tone
    indices a_k in {-(M-1)/2, ..., (M-1)/2} and h = 0.3. Produces
    exactly M distinct symbol values (2/4/8 for 2/4/8-FSK), none of
    them equal to BPSK's {+1, -1}.
    """
    a_vals = np.arange(M) - (M - 1) / 2.0        # centred tone indices
    idx = np.random.randint(0, M, num_symbols)
    return np.exp(2j * np.pi * h * a_vals[idx])


def generate_ask(num_symbols, M):
    levels = np.arange(1, M + 1)
    idx = np.random.randint(0, M, num_symbols)
    amp = levels[idx] - (M + 1) / 2.0
    symbols = amp + 0j
    symbols /= np.sqrt((M ** 2 - 1) / 12.0)  # normalize
    return symbols


def generate_apsk(num_symbols, rings=(4, 12), radii=(1.0, 2.0)):
    M = sum(rings)
    phases = []
    amps = []
    for r_count, r in zip(rings, radii):
        ph = np.linspace(0, 2 * np.pi, r_count, endpoint=False)
        phases.extend(ph.tolist())
        amps.extend([r] * r_count)
    phases = np.array(phases)
    amps = np.array(amps)
    idx = np.random.randint(0, M, num_symbols)
    symbols = amps[idx] * np.exp(1j * phases[idx])
    symbols /= np.sqrt(np.mean(np.abs(symbols) ** 2))
    return symbols


# ---------------------------------------------------------------------------
# Channel & impairments (notebook Cell 3, with deviations 1 and 2)
# ---------------------------------------------------------------------------

# Deviation 1: delays in SYMBOLS (was: 0/0.25/0.5/1.0/1.75 ms at
# fs = 200 kHz -> symbol offsets 0/50/100/200/350). Gains unchanged.
MULTIPATH_DELAYS_SYMBOLS = np.array([0, 1, 2, 4, 7])
MULTIPATH_GAINS_DB = np.array([0.0, -2.5, -5.0, -7.5, -12.5])


def apply_multipath(signal):
    gains = 10.0 ** (MULTIPATH_GAINS_DB / 20.0)
    taps = np.zeros(MULTIPATH_DELAYS_SYMBOLS[-1] + 1, dtype=np.complex64)
    for d, g in zip(MULTIPATH_DELAYS_SYMBOLS, gains):
        taps[int(d)] += g
    return np.convolve(signal, taps, mode='same')


def apply_doppler(signal, max_fd=5.0, fs=200e3):
    fd = np.random.uniform(-max_fd, max_fd)
    n = np.arange(len(signal))
    phase = 2 * np.pi * fd * n / fs
    return signal * np.exp(1j * phase)


# Deviation 2: max_off 0.005 -> 2e-4 cycles/sample (~0.05 turns/signal).
def apply_cfo(signal, max_off=2e-4):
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
    power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = power / snr_linear
    noise = (np.sqrt(noise_power / 2.0) *
             (np.random.randn(len(signal)) +
              1j * np.random.randn(len(signal))))
    return signal + noise


# ---------------------------------------------------------------------------
# Rendering (notebook Cell 4, with deviation 5: joint normalisation)
# ---------------------------------------------------------------------------

def signal_to_constellation_image(signal, img_size=64):
    i = np.real(signal)
    q = np.imag(signal)

    # Deviation 5: ONE joint scale for both axes (std of the complex
    # signal), not separate per-axis stds.
    scale = np.std(signal) + 1e-9
    i_norm = i / (3.0 * scale)
    q_norm = q / (3.0 * scale)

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


# ---------------------------------------------------------------------------
# Registry (deviation 4: no "4QAM" — merged into "QPSK")
# ---------------------------------------------------------------------------

MOD_REGISTRY = {
    "BPSK":   lambda n: generate_psk(n, 2),
    "QPSK":   lambda n: generate_psk(n, 4),
    "8PSK":   lambda n: generate_psk(n, 8),
    "16PSK":  lambda n: generate_psk(n, 16),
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

# Class split for the corrected experiments. Known = the 9 training
# classes (thesis's 10 minus the merged 4QAM). Unknown = the fixed FSK
# classes (now genuinely distinct from BPSK) + 128QAM, 256QAM, APSK16.
KNOWN_MODS = ["BPSK", "QPSK", "8PSK", "16PSK",
              "16QAM", "32QAM", "64QAM",
              "4ASK", "8ASK"]
UNKNOWN_MODS = ["128QAM", "256QAM", "2FSK", "4FSK", "8FSK", "APSK16"]

# Deviation 6: SNR floor -4 dB (notebook used -10 dB).
SNR_RANGE = (-4, 20)


# ---------------------------------------------------------------------------
# Dataset: same generation order as the notebook's ConstellationDataset
# (multipath -> doppler -> cfo -> iq imbalance -> AWGN -> render), with
# per-sample SNR tracking (as in open_set_eval.SNRTrackedDataset).
# ---------------------------------------------------------------------------

class CorrectedConstellationDataset:
    def __init__(self, mod_list, num_per_class=300,
                 snr_range=SNR_RANGE, num_samples=256, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.samples = []
        self.labels = []
        self.snrs = []
        self.label_map = {m: idx for idx, m in enumerate(mod_list)}
        self.mod_list = list(mod_list)

        for m in mod_list:
            gen = MOD_REGISTRY[m]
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
                self.snrs.append(int(snr_db))

        self.samples = np.stack(self.samples)  # (N, 64, 64)
        self.labels = np.array(self.labels, dtype=np.int64)
        self.snrs = np.array(self.snrs, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        import torch
        img = self.samples[idx]
        img = np.expand_dims(img, 0)  # (1, 64, 64)
        return torch.from_numpy(img), int(self.labels[idx])
