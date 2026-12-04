"""Attention Rollout helpers for ViT-Tiny."""
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


def attention_rollout(attentions, head_fusion="mean"):
    if not attentions:
        raise ValueError("attentions must contain at least one layer")
    batch_size, _, num_tokens, _ = attentions[0].shape
    device = attentions[0].device
    result = torch.eye(num_tokens, device=device).expand(batch_size, -1, -1)
    for layer_attention in attentions:
        if head_fusion == "mean":
            fused = layer_attention.mean(dim=1)
        elif head_fusion == "max":
            fused = layer_attention.max(dim=1).values
        elif head_fusion == "first":
            fused = layer_attention[:, 0]
        else:
            raise ValueError("head_fusion must be mean, max, or first")
        identity = torch.eye(num_tokens, device=device).unsqueeze(0)
        fused = fused + identity
        fused = fused / fused.sum(dim=-1, keepdim=True)
        result = fused @ result
    return result[:, 0, 1:]


def plot_attention_rollout(model, image, device="cpu", save_path=None):
    model.eval()
    with torch.no_grad():
        _, attentions = model(image.unsqueeze(0).to(device), return_attention=True)
        heat = attention_rollout(attentions)[0]
    side = int(heat.numel() ** 0.5)
    heat = F.interpolate(heat.reshape(1, 1, side, side), size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    image_show = (image.detach().cpu().permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(image_show); axes[0].set_title("Input image"); axes[0].axis("off")
    axes[1].imshow(image_show); axes[1].imshow(heat, cmap="jet", alpha=0.45)
    axes[1].set_title("Attention Rollout overlay"); axes[1].axis("off")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig
