import math
import torch


def sample_flow_training_batch(
    clean: torch.Tensor,
    scheduler: "FlowMatchScheduler",
    *,
    shift: float,
    generator: torch.Generator | None = None,
    min_index: int = 0,
    max_index: int | None = None,
):

    scheduler.set_timesteps(
        scheduler.num_train_timesteps,
        training=True,
        shift=shift,
    )
    max_index = scheduler.num_train_timesteps if max_index is None else max_index
    if not 0 <= min_index < max_index <= scheduler.num_train_timesteps:
        raise ValueError(
            f"invalid training-grid range [{min_index}, {max_index}) for "
            f"{scheduler.num_train_timesteps} points"
        )
    ids = torch.randint(
        min_index,
        max_index,
        (clean.shape[0],),
        device=clean.device,
        generator=generator,
    )
    sigma = scheduler.sigmas.to(clean.device)[ids]
    view = sigma.to(dtype=clean.dtype).view(clean.shape[0], *([1] * (clean.ndim - 1)))
    noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    noisy = ((1.0 - view) * clean + view * noise).to(dtype=clean.dtype)
    target = noise - clean
    weight = scheduler.training_weight(scheduler.timesteps.to(clean.device)[ids])
    return noisy, target, sigma, weight


def flow_matching_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:

    loss = (prediction.float() - target.float()).square().flatten(1).mean(dim=1)
    if weight is not None:
        loss = loss * weight.to(loss)
    return loss.mean()


def sde_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    delta: float,
    eta: float,
    min_std: float = 1e-3,
) -> tuple[torch.Tensor, float]:

    g = eta * math.sqrt(sigma / (1.0 - sigma))
    g2 = g * g
    mean = (
        sample.float() * (1.0 + g2 / (2.0 * sigma) * delta)
        + velocity.float() * (1.0 + g2 * (1.0 - sigma) / (2.0 * sigma)) * delta
    )
    return mean, max(g * math.sqrt(max(-delta, 0.0)), min_std)


def gaussian_logprob(sample: torch.Tensor, mean: torch.Tensor, std: float, width: float = 7.0) -> torch.Tensor:

    peak = -math.log(std) - 0.5 * math.log(2.0 * math.pi)
    logp = torch.distributions.Normal(mean.float(), std, validate_args=False).log_prob(sample.float())
    return logp.clamp(min=peak - width, max=peak).flatten(1).mean(dim=1)

class FlowMatchScheduler():

    def __init__(
        self,
        num_inference_steps=100,
        num_train_timesteps=1000,
        shift=3.0,
        sigma_max=1.0,
        sigma_min=0.0,
        inverse_timesteps=False,
        extra_one_step=True,
        reverse_sigmas=False,
        exponential_shift=False,
        exponential_shift_mu=None,
        shift_terminal=None,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.exponential_shift = exponential_shift
        self.exponential_shift_mu = exponential_shift_mu
        self.shift_terminal = shift_terminal
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self,
                      num_inference_steps=100,
                      denoising_strength=1.0,
                      training=False,
                      shift=None,
                      dynamic_shift_len=None):
        if shift is not None:
            self.shift = shift
        sigma_start = self.sigma_min + (self.sigma_max -
                                        self.sigma_min) * denoising_strength
        if self.extra_one_step:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min,
                                         num_inference_steps + 1)[:-1]
        else:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min,
                                         num_inference_steps)
        if self.inverse_timesteps:
            self.sigmas = torch.flip(self.sigmas, dims=[0])
        if self.exponential_shift:
            mu = self.calculate_shift(
                dynamic_shift_len
            ) if dynamic_shift_len is not None else self.exponential_shift_mu
            self.sigmas = math.exp(mu) / (math.exp(mu) + (1 / self.sigmas - 1))
        else:
            self.sigmas = self.shift * self.sigmas / (
                1 + (self.shift - 1) * self.sigmas)
        if self.shift_terminal is not None:
            one_minus_z = 1 - self.sigmas
            scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
            self.sigmas = 1 - (one_minus_z / scale_factor)
        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps
        if training:
            x = self.timesteps
            y = torch.exp(
                -2 * ((x - num_inference_steps / 2) / num_inference_steps)**2)
            y_shifted = y - y.min()
            bsmntw_weighing = y_shifted * (num_inference_steps /
                                           y_shifted.sum())
            self.linear_timesteps_weights = bsmntw_weighing
            self.training = True
        else:
            self.training = False

    def step(self, model_output, timestep, sample, to_final=False, **kwargs):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_ = 1 if (self.inverse_timesteps
                           or self.reverse_sigmas) else 0
        else:
            sigma_ = self.sigmas[timestep_id + 1]
        sigma_next = torch.as_tensor(sigma_, device=sample.device, dtype=sample.dtype)
        sigma_now = torch.as_tensor(sigma, device=sample.device, dtype=sample.dtype)
        delta = model_output.to(dtype=sample.dtype) * (sigma_next - sigma_now)
        return (sample + delta).to(dtype=sample.dtype)

    def return_to_timestep(self, timestep, sample, sample_stablized):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        model_output = (sample - sample_stablized) / sigma
        return model_output

    def add_noise(self, original_samples, noise, timestep, t_dim=2):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep = timestep[None]
        timestep_id = torch.argmin((self.timesteps[:, None] - timestep).abs(),
                                   dim=0)
        shape = [1] * noise.ndim
        shape[t_dim] = timestep_id.shape[0]
        sigma = self.sigmas[timestep_id].to(original_samples).view(shape)
        sample = (1 - sigma) * original_samples + sigma * noise
        return sample.to(dtype=original_samples.dtype)

    def training_target(self, sample, noise, timestep):
        target = noise - sample
        return target

    def training_weight(self, timestep):
        timestep_id = torch.argmin(
            (self.timesteps[:, None].to(timestep.device) -
             timestep[None]).abs(),
            dim=0)
        weights = self.linear_timesteps_weights.to(
            timestep.device)[timestep_id].to(timestep.device)
        return weights

    def calculate_shift(
        self,
        image_seq_len,
        base_seq_len: int = 256,
        max_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
    ):
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return mu
