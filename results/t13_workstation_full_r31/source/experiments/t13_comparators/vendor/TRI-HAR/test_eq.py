import torch
from dotmap import DotMap

from models.tri_har import TRI_HAR


# -------------------------
# Rotation
# -------------------------
def random_rotation_matrix(dtype=torch.float32, device="cpu"):
    A = torch.randn(3, 3, dtype=dtype, device=device)
    Q, R = torch.linalg.qr(A)
    if torch.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def flatten_vec_to_model_input(x_vec):
    """
    x_vec: [B, D_vec, 3, T]
    -> x_in: [B, 1, T, D_total] where D_total = D_vec * 3
    """
    B, D_vec, _, T = x_vec.shape
    x_in = x_vec.reshape(B, D_vec * 3, T).unsqueeze(1).transpose(-2, -1)
    return x_in


# -------------------------
# Full-model invariance test for TRI-HAR
# -------------------------
def test_tri_har_invariance(model, num_pos, num_sensor, T=128, B=4, device="cpu"):
    print("\n===== Testing TRI-HAR rotation invariance (full model) =====")

    D_vec = num_pos * num_sensor   # number of vector channels
    # Base vector input: [B, D_vec, 3, T]
    x_vec = torch.randn(B, D_vec, 3, T, dtype=torch.float64, device=device)

    # Random rotation R ∈ SO(3)
    R = random_rotation_matrix(dtype=x_vec.dtype, device=device)
    x_vec_rot = torch.einsum("ij, b d j t -> b d i t", R, x_vec)

    # Flatten into model input format [B, 1, T, D_total]
    x_in = flatten_vec_to_model_input(x_vec)       # [B, 1, T, 3*D_vec]
    x_in_rot = flatten_vec_to_model_input(x_vec_rot)

    model = model.to(device)
    model.eval()

    with torch.no_grad():
        y = model(x_in)          # logits for original
        y_rot = model(x_in_rot)  # logits for rotated input

    err = (y - y_rot).abs().max().item()
    print(f"Max rotation *invariance* error (‖f(x) - f(Rx)‖∞): {err:.6e}")
    return err


# -------------------------
# Run Test
# -------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- Configuration (adjust to match your training setup) ----
    num_pos = 3
    num_sensor = 2
    T = 128
    num_classes = 10   # set to your actual number of classes

    # Minimal args needed by TRI-HAR and ev_layers.
    # You may add more fields if your ev_layers use them (e.g., bn_momentum, dropout, etc.)
    args = DotMap()
    args.negative_slope = 0.2
    args.rot_order = "1-2"
    args.seed = 10
    args.rot_type = "custom"
    args.psi_scale_type = 3
    args.gpu = "0"
    args.num_neighbors = 30

    args.num_pos = num_pos
    args.num_sensor = num_sensor
    args.shape = 1  # choose 1/2/3/4 according to your reshape strategy

    # input_shape is only used to set time_length = input_shape[3]
    # so we just ensure input_shape[3] == T
    input_shape = (1, 1, num_pos * num_sensor * 3, T)

    model = TRI_HAR(args, num_classes, input_shape).double()

    err = test_tri_har_invariance(
        model=model,
        num_pos=num_pos,
        num_sensor=num_sensor,
        T=T,
        B=4,
        device="cuda",  # or "cuda" if you want
    )

    print("\n===== Summary =====")
    print(f"TRI-HAR rotation invariance error: {err:.6e}")