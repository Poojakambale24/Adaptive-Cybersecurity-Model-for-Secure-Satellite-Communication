
"""
Phase 11B.2
Satellite PatchAD-inspired anomaly detection model.

Reference:
Zhong et al., PatchAD: A Lightweight Patch-Based
MLP-Mixer for Time Series Anomaly Detection.
https://arxiv.org/abs/2401.09793

Independent implementation with experimental
satellite-specific adaptations.

Not an exact reproduction of published PatchAD.
"""

from pathlib import Path
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

OUT = ROOT / "results" / "phase11b" / "architecture"

SEED = 42
TIME_STEPS = 20
CHANNELS = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==================================================
# 2. POSITIONAL ENCODING
# ==================================================

class TemporalPositionEncoding(nn.Module):

    def __init__(self, steps, channels):

        super().__init__()

        positions = torch.arange(
            steps,
            dtype=torch.float32
        ).unsqueeze(1)

        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                0,
                channels,
                2,
                dtype=torch.float32
            ) / channels
        )

        encoding = torch.zeros(
            steps,
            channels
        )

        encoding[:, 0::2] = torch.sin(
            positions * frequencies
        )

        odd = encoding[:, 1::2].shape[1]

        encoding[:, 1::2] = torch.cos(
            positions * frequencies[:odd]
        )

        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0)
        )

    def forward(self, x):

        return x + 0.1 * self.encoding


# ==================================================
# 3. GENERAL AXIS MIXER
# ==================================================

class AxisMixer(nn.Module):

    def __init__(
        self,
        size,
        axis,
        expansion=2,
        dropout=0.05
    ):

        super().__init__()

        self.axis = axis

        hidden = max(
            size * expansion,
            4
        )

        self.network = nn.Sequential(
            nn.LayerNorm(size),
            nn.Linear(size, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, size)
        )

    def forward(self, x):

        z = x.movedim(
            self.axis,
            -1
        )

        z = z + self.network(z)

        return z.movedim(
            -1,
            self.axis
        )


# ==================================================
# 4. DUAL VIEW PATCH MIXER
# ==================================================

class DualViewMixer(nn.Module):

    def __init__(
        self,
        channels,
        patches,
        patch_size,
        hidden,
        dropout
    ):

        super().__init__()

        # Shared channel mixer.

        self.channel_mixer = AxisMixer(
            channels,
            axis=1,
            dropout=dropout
        )

        # Independent temporal mixers.

        self.inter_mixer = AxisMixer(
            patches,
            axis=2,
            dropout=dropout
        )

        self.intra_mixer = AxisMixer(
            patch_size,
            axis=2,
            dropout=dropout
        )

        # Shared latent representation mixer.

        self.representation_mixer = AxisMixer(
            hidden,
            axis=3,
            dropout=dropout
        )

    def forward(self, inter, intra):

        inter = self.channel_mixer(
            inter
        )

        intra = self.channel_mixer(
            intra
        )

        inter = self.inter_mixer(
            inter
        )

        intra = self.intra_mixer(
            intra
        )

        inter = self.representation_mixer(
            inter
        )

        intra = self.representation_mixer(
            intra
        )

        return inter, intra


# ==================================================
# 5. SINGLE-SCALE PATCH ENCODER
# ==================================================

class PatchScaleEncoder(nn.Module):

    def __init__(
        self,
        steps,
        channels,
        patch_size,
        hidden=32,
        depth=2,
        dropout=0.05
    ):

        super().__init__()

        assert steps % patch_size == 0

        self.steps = steps
        self.channels = channels
        self.patch_size = patch_size
        self.num_patches = steps // patch_size
        self.hidden = hidden

        # Inter-patch representation:
        # B x C x N x D

        self.inter_embedding = nn.Linear(
            patch_size,
            hidden
        )

        # Intra-patch representation:
        # B x C x P x D

        self.intra_embedding = nn.Linear(
            self.num_patches,
            hidden
        )

        self.layers = nn.ModuleList([
            DualViewMixer(
                channels,
                self.num_patches,
                patch_size,
                hidden,
                dropout
            )
            for _ in range(depth)
        ])

        # Learnable layer aggregation.

        self.inter_weights = nn.Parameter(
            torch.zeros(depth)
        )

        self.intra_weights = nn.Parameter(
            torch.zeros(depth)
        )

        # Separate projection heads.

        self.inter_projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Linear(hidden, hidden)
        )

        self.intra_projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Linear(hidden, hidden)
        )

        # Auxiliary reconstruction heads.

        self.inter_decoder = nn.Sequential(
            nn.Linear(
                self.num_patches * hidden,
                hidden * 2
            ),
            nn.GELU(),
            nn.Linear(
                hidden * 2,
                steps
            )
        )

        self.intra_decoder = nn.Sequential(
            nn.Linear(
                patch_size * hidden,
                hidden * 2
            ),
            nn.GELU(),
            nn.Linear(
                hidden * 2,
                steps
            )
        )

    def align_inter(self, z):

        # Repeat each patch representation
        # across its temporal positions.

        return z.repeat_interleave(
            self.patch_size,
            dim=2
        )

    def align_intra(self, z):

        # Repeat within-patch positions
        # across all temporal patches.

        return z.repeat(
            1,
            1,
            self.num_patches,
            1
        )

    def forward(self, x):

        batch = x.shape[0]

        patches = x.transpose(
            1, 2
        ).reshape(
            batch,
            self.channels,
            self.num_patches,
            self.patch_size
        )

        inter = self.inter_embedding(
            patches
        )

        intra = self.intra_embedding(
            patches.transpose(2, 3)
        )

        inter_history = []
        intra_history = []

        for layer in self.layers:

            inter, intra = layer(
                inter,
                intra
            )

            inter_history.append(inter)
            intra_history.append(intra)

        iw = torch.softmax(
            self.inter_weights,
            dim=0
        )

        aw = torch.softmax(
            self.intra_weights,
            dim=0
        )

        inter = sum(
            w * z
            for w, z in zip(
                iw,
                inter_history
            )
        )

        intra = sum(
            w * z
            for w, z in zip(
                aw,
                intra_history
            )
        )

        projected_inter = self.inter_projection(
            inter
        )

        projected_intra = self.intra_projection(
            intra
        )

        inter_rec = self.inter_decoder(
            inter.flatten(
                start_dim=2
            )
        ).transpose(1, 2)

        intra_rec = self.intra_decoder(
            intra.flatten(
                start_dim=2
            )
        ).transpose(1, 2)

        reconstruction = (
            inter_rec + intra_rec
        ) / 2

        return {
            "inter": self.align_inter(inter),
            "intra": self.align_intra(intra),

            "projected_inter": self.align_inter(
                projected_inter
            ),

            "projected_intra": self.align_intra(
                projected_intra
            ),

            "reconstruction": reconstruction
        }


# ==================================================
# 6. MULTISCALE SATELLITE MODEL
# ==================================================

class SatellitePatchAD(nn.Module):

    def __init__(
        self,
        steps=20,
        channels=3,
        patch_sizes=(2, 4, 5),
        hidden=32,
        depth=2,
        dropout=0.05
    ):

        super().__init__()

        self.steps = steps
        self.channels = channels

        self.patch_sizes = tuple(
            patch_sizes
        )

        self.position = TemporalPositionEncoding(
            steps,
            channels
        )

        self.encoders = nn.ModuleList([
            PatchScaleEncoder(
                steps=steps,
                channels=channels,
                patch_size=p,
                hidden=hidden,
                depth=depth,
                dropout=dropout
            )
            for p in patch_sizes
        ])

    def forward(self, x):

        assert x.ndim == 3

        assert x.shape[1:] == (
            self.steps,
            self.channels
        )

        embedded = self.position(x)

        return [
            encoder(embedded)
            for encoder in self.encoders
        ]


# ==================================================
# 7. REPRESENTATION DISCREPANCY
# ==================================================

def symmetric_kl(a, b):

    log_a = F.log_softmax(
        a,
        dim=-1
    )

    log_b = F.log_softmax(
        b,
        dim=-1
    )

    prob_a = log_a.exp()
    prob_b = log_b.exp()

    kl_ab = (
        prob_a * (log_a - log_b)
    ).sum(dim=-1)

    kl_ba = (
        prob_b * (log_b - log_a)
    ).sum(dim=-1)

    return (
        0.5 * (kl_ab + kl_ba)
    ).clamp_min(0)


# ==================================================
# 8. ANTI-COLLAPSE REGULARIZATION
# ==================================================

def variance_penalty(z):

    # Encourage nonconstant latent representations.
    # Experimental extension, not original PatchAD.

    flattened = z.reshape(
        -1,
        z.shape[-1]
    )

    std = torch.sqrt(
        flattened.var(
            dim=0,
            unbiased=False
        ) + 1e-4
    )

    return F.relu(
        0.5 - std
    ).mean()


# ==================================================
# 9. TRAINING OBJECTIVE
# ==================================================

def compute_loss(
    x,
    outputs,
    reconstruction_weight=1.0,
    alignment_weight=0.2,
    projection_weight=0.1,
    variance_weight=0.05
):

    losses = []

    components = {
        "reconstruction": [],
        "alignment": [],
        "projection": [],
        "variance": []
    }

    for out in outputs:

        inter = out["inter"]
        intra = out["intra"]

        pi = out["projected_inter"]
        pa = out["projected_intra"]

        # Symmetric stop-gradient alignment.

        alignment = 0.5 * (
            symmetric_kl(
                inter,
                intra.detach()
            ).mean()
            +
            symmetric_kl(
                inter.detach(),
                intra
            ).mean()
        )

        projection = 0.5 * (
            symmetric_kl(
                pi,
                intra.detach()
            ).mean()
            +
            symmetric_kl(
                pa,
                inter.detach()
            ).mean()
        )

        reconstruction = F.mse_loss(
            out["reconstruction"],
            x
        )

        variance = 0.5 * (
            variance_penalty(inter)
            +
            variance_penalty(intra)
        )

        total = (
            reconstruction_weight * reconstruction
            +
            alignment_weight * alignment
            +
            projection_weight * projection
            +
            variance_weight * variance
        )

        losses.append(total)

        components["reconstruction"].append(
            reconstruction
        )

        components["alignment"].append(
            alignment
        )

        components["projection"].append(
            projection
        )

        components["variance"].append(
            variance
        )

    loss = torch.stack(
        losses
    ).mean()

    details = {
        key: torch.stack(values).mean()
        for key, values in components.items()
    }

    return loss, details


# ==================================================
# 10. ANOMALY SCORE COMPONENTS
# ==================================================

def anomaly_components(x, outputs):

    discrepancies = []
    reconstructions = []
    projections = []

    for out in outputs:

        # B x C x T -> B x T x C

        discrepancy = symmetric_kl(
            out["inter"],
            out["intra"]
        ).transpose(1, 2)

        projection = symmetric_kl(
            out["projected_inter"],
            out["projected_intra"]
        ).transpose(1, 2)

        reconstruction = (
            x - out["reconstruction"]
        ).square()

        discrepancies.append(
            discrepancy
        )

        reconstructions.append(
            reconstruction
        )

        projections.append(
            projection
        )

    # Scale x Batch x Time x Channel

    discrepancy = torch.stack(
        discrepancies
    )

    reconstruction = torch.stack(
        reconstructions
    )

    projection = torch.stack(
        projections
    )

    return {
        "discrepancy_mean": discrepancy.mean(
            dim=(0, 2, 3)
        ),

        "discrepancy_max": discrepancy.amax(
            dim=(0, 2, 3)
        ),

        "reconstruction_mean": reconstruction.mean(
            dim=(0, 2, 3)
        ),

        "reconstruction_max": reconstruction.amax(
            dim=(0, 2, 3)
        ),

        "projection_mean": projection.mean(
            dim=(0, 2, 3)
        ),

        "projection_max": projection.amax(
            dim=(0, 2, 3)
        ),

        "recent_discrepancy": discrepancy[
            :, :, -8:, :
        ].mean(dim=(0, 2, 3)),

        "recent_reconstruction": reconstruction[
            :, :, -8:, :
        ].mean(dim=(0, 2, 3)),

        "channel_max": discrepancy.mean(
            dim=(0, 2)
        ).amax(dim=1)
    }


# ==================================================
# 11. ARCHITECTURE INTEGRITY CHECK
# ==================================================

def run_integrity_check():

    set_seed()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== PHASE 11B.2 ==========")

    print("PyTorch:", torch.__version__)

    print("Device:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    train_path = (
        ROOT
        / "results"
        / "phase9a1"
        / "train_normal.npz"
    )

    with np.load(train_path) as data:

        X = data["X"].astype(
            np.float32
        )

    assert X.shape == (
        18947, 20, 3
    )

    assert np.isfinite(X).all()

    print("Dataset shape:", X.shape)

    print("Dataset integrity: PASSED")

    model = SatellitePatchAD(
        steps=20,
        channels=3,
        patch_sizes=(2, 4, 5),
        hidden=32,
        depth=2,
        dropout=0.05
    ).to(DEVICE)

    print("\n========== MODEL ==========")

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Trainable parameters:",
        parameters
    )

    x = torch.as_tensor(
        X[:32],
        device=DEVICE
    )

    # Forward pass.

    model.train()

    outputs = model(x)

    assert len(outputs) == 3

    for patch_size, result in zip(
        model.patch_sizes,
        outputs
    ):

        assert result["inter"].shape == (
            32, 3, 20, 32
        )

        assert result["intra"].shape == (
            32, 3, 20, 32
        )

        assert result[
            "reconstruction"
        ].shape == (
            32, 20, 3
        )

        for name, value in result.items():

            assert torch.isfinite(value).all()

        print(
            f"Patch size {patch_size}: "
            "shape and finite checks PASSED"
        )

    # Loss and backward pass.

    loss, details = compute_loss(
        x,
        outputs
    )

    assert torch.isfinite(loss)

    model.zero_grad(
        set_to_none=True
    )

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.grad is not None
    ]

    assert len(gradients) > 0

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    missing_gradients = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad
        and p.grad is None
    ]

    assert not missing_gradients, (
        missing_gradients
    )

    grad_norm = torch.sqrt(
        sum(
            g.square().sum()
            for g in gradients
        )
    ).item()

    assert grad_norm > 0

    print("\n========== LOSS CHECK ==========")

    print("Total loss:", loss.item())

    for name, value in details.items():

        print(
            name,
            ":",
            value.item()
        )

    print("Gradient norm:", grad_norm)

    print("Backward pass: PASSED")

    # Deterministic evaluation.

    model.eval()

    with torch.inference_mode():

        a = anomaly_components(
            x,
            model(x)
        )

        b = anomaly_components(
            x,
            model(x)
        )

        for name in a:

            assert a[name].shape == (32,)

            assert torch.isfinite(
                a[name]
            ).all()

            assert (
                a[name] >= 0
            ).all()

            assert torch.allclose(
                a[name],
                b[name],
                atol=1e-6,
                rtol=1e-5
            )

        # Verify one sample does not depend
        # on other samples in the batch.

        single = anomaly_components(
            x[:1],
            model(x[:1])
        )

        for name in a:

            assert torch.allclose(
                a[name][:1],
                single[name],
                atol=1e-5,
                rtol=1e-4
            )

    print(
        "Deterministic scoring: PASSED"
    )

    print(
        "Batch independence: PASSED"
    )

    # ==================================================
    # 12. SAVE ARCHITECTURE SUMMARY
    # ==================================================

    summary = {
        "model": "SatellitePatchAD",

        "reference": (
            "https://arxiv.org/abs/2401.09793"
        ),

        "implementation": (
            "Independent PatchAD-inspired prototype"
        ),

        "exact_original_reproduction": False,

        "input_steps": 20,
        "channels": 3,

        "patch_sizes": [2, 4, 5],

        "hidden_dimension": 32,
        "mixer_depth": 2,

        "trainable_parameters": parameters,

        "device": str(DEVICE),

        "seed": SEED,

        "initial_loss": float(loss.item()),

        "gradient_norm": grad_norm,

        "loss_components": {
            name: float(value.item())
            for name, value in details.items()
        },

        "score_components": {
            name: {
                "min": float(value.min().item()),
                "max": float(value.max().item()),
                "mean": float(value.mean().item())
            }

            for name, value in a.items()
        },

        "integrity_checks": {
            "dataset_shape": True,
            "forward_pass": True,
            "finite_loss": True,
            "backward_pass": True,
            "all_parameters_connected": True,
            "deterministic_scoring": True,
            "batch_independence": True
        },

        "model_trained": False,

        "validation_data_used": False,

        "test_data_used": False
    }

    with open(
        OUT / "architecture_summary.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print("\n========== ARCHITECTURE SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nResults saved:", OUT)

    print(
        "\nPHASE_11B2_PATCHAD_ARCHITECTURE_PASSED"
    )

    print("No model training performed.")

    print("Original datasets unchanged.")

    print("Validation and test data untouched.")


if __name__ == "__main__":

    run_integrity_check()
