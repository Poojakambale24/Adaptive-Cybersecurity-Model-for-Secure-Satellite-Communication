
"""
Phase 11A.2 - DTAAD-based satellite telemetry model

Independent experimental implementation inspired by:
Yu et al., DTAAD, Knowledge-Based Systems (2024).
DOI: 10.1016/j.knosys.2024.111849

Adapted for standardized ESA-AD telemetry.
Architecture prototype; exact reproduction not yet verified.
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------
# 2. Causal temporal convolution
# --------------------------------------------------

class CausalConv1d(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        dilation=1
    ):

        super().__init__()

        self.padding = (
            kernel_size - 1
        ) * dilation

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation
        )

    def forward(self, x):

        x = F.pad(
            x,
            (self.padding, 0)
        )

        return self.conv(x)


# --------------------------------------------------
# 3. Temporal residual block
# --------------------------------------------------

class TemporalBlock(nn.Module):

    def __init__(
        self,
        channels,
        dilation=1,
        dropout=0.1
    ):

        super().__init__()

        self.conv = CausalConv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation
        )

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        h = self.conv(x)
        h = self.activation(h)
        h = self.dropout(h)

        return x + h


# --------------------------------------------------
# 4. TCN-Attention branch
# --------------------------------------------------

class TemporalAttentionBranch(nn.Module):

    def __init__(
        self,
        input_channels,
        hidden_dim,
        heads,
        dilations,
        max_steps=20
    ):

        super().__init__()

        self.projection = nn.Conv1d(
            input_channels,
            hidden_dim,
            kernel_size=1
        )

        self.tcn = nn.Sequential(*[
            TemporalBlock(
                hidden_dim,
                dilation=d
            )
            for d in dilations
        ])

        self.position = nn.Parameter(
            torch.zeros(
                1,
                max_steps,
                hidden_dim
            )
        )

        nn.init.normal_(
            self.position,
            std=0.02
        )

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=1
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):

        # Input: batch, time, channels

        h = x.transpose(1, 2)

        h = self.projection(h)
        h = self.tcn(h)

        h = h.transpose(1, 2)

        length = h.shape[1]

        h = h + self.position[:, :length]

        # Encode only the historical context.

        mask = torch.triu(
            torch.ones(
                length,
                length,
                device=h.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        h = self.encoder(
            h,
            mask=mask
        )

        return self.norm(h)


# --------------------------------------------------
# 5. DTAAD-inspired architecture
# --------------------------------------------------

class SatelliteDTAAD(nn.Module):

    def __init__(
        self,
        channels=3,
        hidden_dim=32,
        heads=4
    ):

        super().__init__()

        self.channels = channels

        # Local temporal learning

        self.local_branch = (
            TemporalAttentionBranch(
                input_channels=channels,
                hidden_dim=hidden_dim,
                heads=heads,
                dilations=[1, 1]
            )
        )

        # Global temporal learning with feedback

        self.global_branch = (
            TemporalAttentionBranch(
                input_channels=channels * 2,
                hidden_dim=hidden_dim,
                heads=heads,
                dilations=[1, 2, 4, 8]
            )
        )

        self.local_decoder = nn.Linear(
            hidden_dim,
            channels
        )

        self.global_decoder = nn.Linear(
            hidden_dim,
            channels
        )

        self.reconstruction_decoder = (
            nn.Linear(
                hidden_dim * 2,
                channels
            )
        )

    def forward(self, x):

        # Predict final observation from previous
        # observations, without seeing the target.

        context = x[:, :-1, :]

        # Local temporal features

        local_features = self.local_branch(
            context
        )

        local_prediction = self.local_decoder(
            local_features[:, -1, :]
        )

        # Reconstruction feedback

        local_reconstruction = (
            self.local_decoder(local_features)
        )

        feedback = torch.square(
            context - local_reconstruction
        )

        # Global context with local feedback

        global_input = torch.cat(
            [context, feedback],
            dim=-1
        )

        global_features = self.global_branch(
            global_input
        )

        global_prediction = self.global_decoder(
            global_features[:, -1, :]
        )

        # Combined reconstruction

        combined = torch.cat(
            [local_features, global_features],
            dim=-1
        )

        reconstruction = (
            self.reconstruction_decoder(
                combined
            )
        )

        return {
            "local_prediction": local_prediction,
            "global_prediction": global_prediction,
            "reconstruction": reconstruction
        }


# --------------------------------------------------
# 6. Initial training objective
# --------------------------------------------------

def compute_loss(x, outputs):

    target = x[:, -1, :]

    context = x[:, :-1, :]

    local_loss = F.mse_loss(
        outputs["local_prediction"],
        target
    )

    global_loss = F.mse_loss(
        outputs["global_prediction"],
        target
    )

    reconstruction_loss = F.mse_loss(
        outputs["reconstruction"],
        context
    )

    total_loss = (
        0.4 * local_loss
        + 0.4 * global_loss
        + 0.2 * reconstruction_loss
    )

    return total_loss


# --------------------------------------------------
# 7. Window-level anomaly score
# --------------------------------------------------

def anomaly_score(x, outputs):

    target = x[:, -1, :]

    context = x[:, :-1, :]

    local_error = (
        outputs["local_prediction"] - target
    ).square().mean(dim=1)

    global_error = (
        outputs["global_prediction"] - target
    ).square().mean(dim=1)

    reconstruction_error = (
        outputs["reconstruction"] - context
    ).square().mean(dim=(1, 2))

    return (
        0.4 * local_error
        + 0.4 * global_error
        + 0.2 * reconstruction_error
    )


# --------------------------------------------------
# 8. Architecture verification
# --------------------------------------------------

def verify_model():

    print("\n========== PHASE 11A.2 ==========")
    print("Device:", DEVICE)

    data_path = (
        ROOT
        / "results"
        / "phase9a1"
        / "train_normal.npz"
    )

    with np.load(data_path) as data:

        X = data["X"]

        assert X.shape == (18947, 20, 3)
        assert np.isfinite(X).all()

        batch = torch.tensor(
            X[:128],
            dtype=torch.float32,
            device=DEVICE
        )

    model = SatelliteDTAAD().to(DEVICE)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Input shape:", tuple(batch.shape))
    print("Trainable parameters:", parameters)

    model.train()

    outputs = model(batch)

    for name, value in outputs.items():

        print(name, tuple(value.shape))

        assert torch.isfinite(value).all()

    assert outputs["local_prediction"].shape == (128, 3)
    assert outputs["global_prediction"].shape == (128, 3)
    assert outputs["reconstruction"].shape == (128, 19, 3)

    loss = compute_loss(batch, outputs)

    assert torch.isfinite(loss)

    print("Initial loss:", loss.item())

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.requires_grad
    ]

    assert all(
        g is not None
        and torch.isfinite(g).all()
        for g in gradients
    )

    print("Backward pass: successful")

    model.eval()

    with torch.no_grad():

        outputs = model(batch)

        scores = anomaly_score(
            batch,
            outputs
        )

        assert scores.shape == (128,)
        assert torch.isfinite(scores).all()
        assert (scores >= 0).all()

        print("Anomaly score shape:", tuple(scores.shape))
        print("Minimum score:", scores.min().item())
        print("Maximum score:", scores.max().item())
        print("Mean score:", scores.mean().item())

        # Check that predictions do not directly
        # access the final target observation.

        altered = batch.clone()
        altered[:, -1, :] += 10.0

        altered_outputs = model(altered)

        for name in [
            "local_prediction",
            "global_prediction"
        ]:

            assert torch.allclose(
                outputs[name],
                altered_outputs[name]
            )

        print("Target leakage check: passed")

    print("\nPHASE_11A2_ARCHITECTURE_CHECK_PASSED")
    print("Full training not started.")
    print("Existing datasets unchanged.")
    print("Test data untouched.")


if __name__ == "__main__":

    verify_model()
