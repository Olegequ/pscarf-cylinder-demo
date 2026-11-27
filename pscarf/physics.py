"""Physical-feature supervision shared by both training stages."""


def centered_gradients(fields, dx, dy):
    """Centered differences on the common interior grid (Eq. 17)."""
    gx = (fields[..., 1:-1, 2:] - fields[..., 1:-1, :-2]) / (2 * dx)
    gy = (fields[..., 2:, 1:-1] - fields[..., :-2, 1:-1]) / (2 * dy)
    return gx, gy


def training_loss(prediction, reference, std, dx, dy, lambda_phys=0.1):
    """Combine standardized MSE, gradients, vorticity, and u/v second moments.

    Inputs are standardized [..., C, H, W] tensors. The leading axes are
    batch and, for evolution, forecast lead. Channels 0 and 1 are u and v.
    """
    prediction, reference = prediction.float(), reference.float()
    error = prediction - reference
    mse = error.square().mean()
    if lambda_phys == 0:
        return mse

    gx, gy = centered_gradients(error, dx, dy)
    gradient = 0.5 * (dx**2 * gx.square().mean() + dy**2 * gy.square().mean())

    scales = std.reshape(-1)
    curl_error = scales[1] * gx[..., 1, :, :] - scales[0] * gy[..., 0, :, :]
    velocity_scale = scales[:2].square().mean().clamp_min(1e-8)
    vorticity = curl_error.square().mean() / (velocity_scale * (dx**-2 + dy**-2))

    predicted_moments = prediction[..., :2, :, :].square().mean(dim=(-2, -1))
    reference_moments = reference[..., :2, :, :].square().mean(dim=(-2, -1))
    moments = (predicted_moments - reference_moments).square().mean()
    return mse + lambda_phys * (gradient + 0.5 * vorticity + 0.1 * moments)
