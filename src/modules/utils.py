import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from einops import rearrange
from transformers import (
    T5TokenizerFast,
    UMT5EncoderModel,
)

def load_vae(
    vae_path,
    torch_dtype,
    torch_device,
):
    vae = AutoencoderKLWan.from_pretrained(
        vae_path,
        torch_dtype=torch_dtype,
    )
    return vae.to(torch_device)


def load_text_encoder(
    text_encoder_path,
    torch_dtype,
    torch_device,
):
    text_encoder = UMT5EncoderModel.from_pretrained(
        text_encoder_path,
        torch_dtype=torch_dtype,
    )
    return text_encoder.to(torch_device)


def load_tokenizer(tokenizer_path, ):
    tokenizer = T5TokenizerFast.from_pretrained(tokenizer_path, )
    return tokenizer


@torch.no_grad()
def encode_video_latents(vae, images, height, width):

    batch_size, num_frames = images.shape[:2]
    images = F.interpolate(images.float().flatten(0, 1), size=(height, width), mode="bilinear", align_corners=False)
    images = rearrange(images, "(b t) c h w -> b t c h w", b=batch_size, t=num_frames)
    videos = rearrange(images / 255.0 * 2.0 - 1.0, "b t c h w -> b c t h w").to(vae.dtype)
    mu = vae.encode(videos).latent_dist.mean
    latents_mean = torch.tensor(vae.config.latents_mean, device=mu.device, dtype=mu.dtype).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=mu.device, dtype=mu.dtype).view(1, -1, 1, 1, 1)
    latents = ((mu.float() - latents_mean) * (1.0 / latents_std)).to(mu)
    return latents[:, :, :1], latents[:, :, 1:]


class PromptEncoder:

    def __init__(self, tokenizer, text_encoder, max_length, dtype, device):
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.max_length = int(max_length)
        self.dtype = dtype
        self.device = device
        self.cache = {}

    @torch.no_grad()
    def _encode(self, prompt):
        inputs = self.tokenizer(
            [prompt_clean(prompt)],
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        encoder_device = next(self.text_encoder.parameters()).device
        states = self.text_encoder(
            inputs.input_ids.to(encoder_device), inputs.attention_mask.to(encoder_device)
        ).last_hidden_state.to(dtype=self.dtype, device=self.device)[0]
        seq_len = int(inputs.attention_mask.gt(0).sum())
        return torch.cat([states[:seq_len], states.new_zeros(self.max_length - seq_len, states.shape[-1])], dim=0)

    def __call__(self, prompts):
        embeds = []
        for prompt in prompts:
            if prompt not in self.cache:
                self.cache[prompt] = self._encode(prompt)
            embeds.append(self.cache[prompt])
        return torch.stack(embeds, dim=0)
