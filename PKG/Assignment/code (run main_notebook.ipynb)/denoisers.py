import numpy as np
import scipy.special as sp


def spectral_subtraction(
    noisy_signal, sample_rate,
    frame_ms=20, overlap_pct=50,
    exponent=1.0, n_fft=512, initial_noise_frames=5,
):
    frame_length = frame_ms * sample_rate // 1000
    overlap_size = frame_length * overlap_pct // 100
    step_size = frame_length - overlap_size
    num_frames = len(noisy_signal) // step_size - 1

    window = np.hamming(frame_length)
    window_gain = step_size / np.sum(window)

    noise_spectrum = np.zeros(n_fft)
    pos = 1
    for _ in range(initial_noise_frames):
        noise_spectrum += np.abs(
            np.fft.fft(window * noisy_signal[pos : pos + frame_length], n_fft)
        )
        pos += frame_length
    noise_avg = noise_spectrum / initial_noise_frames

    cursor = 1
    prev_tail = np.zeros(overlap_size)
    output = np.zeros(num_frames * step_size)

    for _ in range(num_frames):
        frame = window * noisy_signal[cursor - 1 : cursor + frame_length - 1]
        spectrum = np.fft.fft(frame, n_fft)
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)

        cleaned_mag = magnitude ** exponent - noise_avg ** exponent
        cleaned_mag[cleaned_mag < 0] = 0

        reconstructed = (cleaned_mag ** (1 / exponent)) * np.exp(1j * phase)
        frame_signal = np.fft.ifft(reconstructed).real

        output[cursor - 1 : cursor + step_size - 1] = (
            prev_tail + frame_signal[:overlap_size]
        )
        prev_tail = frame_signal[overlap_size : frame_length]
        cursor += step_size

    return window_gain * output


def wiener_filter(
    noisy_signal, sample_rate,
    frame_ms=20, overlap_pct=50,
    exponent=1.0, n_fft=512, initial_noise_frames=5,
    adaptive=True,
):
    frame_length = frame_ms * sample_rate // 1000
    overlap_size = frame_length * overlap_pct // 100
    step_size = frame_length - overlap_size

    window = np.hamming(frame_length)
    window_gain = step_size / np.sum(window)

    noise_spectrum = np.zeros(n_fft)
    pos = 1
    for _ in range(initial_noise_frames):
        noise_spectrum += np.abs(
            np.fft.fft(window * noisy_signal[pos : pos + frame_length], n_fft)
        )
        pos += frame_length
    noise_avg = noise_spectrum / initial_noise_frames

    num_frames = len(noisy_signal) // step_size - 1
    cursor = 1
    prev_tail = np.zeros(overlap_size)
    output = np.zeros(num_frames * step_size)

    def _mel_factor(snr_value):
        mel_max = 10
        mel_0 = (1 + 4 * mel_max) / 5
        slope = 25 / (mel_max - 1)
        if -5.0 <= snr_value <= 20.0:
            return mel_0 - snr_value / slope
        return mel_max if snr_value < -5.0 else 1.0

    for _ in range(num_frames):
        frame = window * noisy_signal[cursor - 1 : cursor + frame_length - 1]
        spectrum = np.fft.fft(frame, n_fft)
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)

        sub_mag = magnitude ** exponent - noise_avg ** exponent
        sub_mag[sub_mag < 0] = 0

        if adaptive:
            priori_snr = 10 * np.log10(
                np.linalg.norm(sub_mag, 2) ** 2
                / (np.linalg.norm(noise_avg, 2) ** 2 + 1e-10)
            )
            alpha = _mel_factor(priori_snr)
            gain = sub_mag ** 2 / (sub_mag ** 2 + alpha * noise_avg ** 2)
        else:
            gain = sub_mag ** 2 / (sub_mag ** 2 + noise_avg ** 2)

        filtered = gain * magnitude
        reconstructed = filtered * np.exp(1j * phase)
        frame_signal = np.fft.ifft(reconstructed).real

        output[cursor - 1 : cursor + step_size - 1] = (
            prev_tail + frame_signal[:overlap_size]
        )
        prev_tail = frame_signal[overlap_size : frame_length]
        cursor += step_size

    return window_gain * output


def mmse_estimator(
    noisy_signal, sample_rate,
    frame_ms=20, overlap_pct=50,
    n_fft=512, initial_noise_frames=5,
):
    frame_length = frame_ms * sample_rate // 1000
    overlap_size = frame_length * overlap_pct // 100
    step_size = frame_length - overlap_size

    smoothing = 0.98
    ksi_floor = 10 ** (-25 / 10)
    sqrt_pi_half = np.sqrt(np.pi) / 2

    window = np.hamming(frame_length)
    window_gain = step_size / np.sum(window)

    noise_spectrum = np.zeros(n_fft)
    pos = 1
    for _ in range(initial_noise_frames):
        noise_spectrum += np.abs(
            np.fft.fft(window * noisy_signal[pos : pos + frame_length], n_fft)
        )
        pos += frame_length
    noise_avg = noise_spectrum / initial_noise_frames
    noise_power = noise_avg ** 2

    num_frames = len(noisy_signal) // step_size - 1
    cursor = 1
    prev_tail = np.zeros(step_size)
    output = np.zeros(num_frames * step_size)
    prev_clean_power = None

    for frame_idx in range(num_frames):
        frame = window * noisy_signal[cursor - 1 : cursor + frame_length - 1]
        spectrum = np.fft.fft(frame, n_fft)
        magnitude = np.abs(spectrum)
        mag_squared = magnitude ** 2
        phase = np.angle(spectrum)

        gamma_k = np.minimum(mag_squared / noise_power, 40)

        if frame_idx == 0:
            ksi = smoothing + (1 - smoothing) * np.maximum(gamma_k - 1, 0)
        else:
            ksi = (
                smoothing * prev_clean_power / noise_power
                + (1 - smoothing) * np.maximum(gamma_k - 1, 0)
            )
            ksi = np.maximum(ksi_floor, ksi)

        vk = gamma_k * ksi / (1 + ksi)
        bessel_0 = sp.iv(0, vk / 2)
        bessel_1 = sp.iv(1, vk / 2)
        exp_term = np.exp(-0.5 * vk)
        hw = (
            sqrt_pi_half * np.sqrt(vk) * exp_term / gamma_k
            * ((1 + vk) * bessel_0 + vk * bessel_1)
        )

        estimated_clean = hw * magnitude
        prev_clean_power = estimated_clean ** 2

        reconstructed = estimated_clean * np.exp(1j * phase)
        frame_signal = np.fft.ifft(reconstructed, n_fft).real

        output[cursor - 1 : cursor + step_size - 1] = (
            prev_tail + frame_signal[:overlap_size]
        )
        prev_tail = frame_signal[overlap_size : frame_length]
        cursor += step_size

    return window_gain * output


def apply_classical_denoiser(noisy_waveform, sample_rate, method):
    dispatch = {
        "spectral_subtraction": spectral_subtraction,
        "wiener": wiener_filter,
        "mmse": mmse_estimator,
    }
    if method not in dispatch:
        raise ValueError(
            f"Unknown method '{method}'. Choose from {list(dispatch.keys())}"
        )
    result = dispatch[method](noisy_waveform, sample_rate)
    result = np.nan_to_num(result).astype(np.float32)
    peak = np.max(np.abs(result)) + 1e-10
    if peak > 1.0:
        result /= peak
    return result
