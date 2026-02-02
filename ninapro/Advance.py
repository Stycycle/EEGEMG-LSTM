import pywt
import numpy as np
def wavelet_denoise(signal, wavelet='db4', level=3):
    """
    对单通道信号进行小波去噪。
    signal: 1D numpy array，表示一个通道的时间序列
    wavelet: 小波类型，例如 'db4'
    level: 小波分解层数
    返回：去噪后的信号
    """
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    sigma = (1/0.6745) * np.median(np.abs(coeffs[-level]))
    uthresh = sigma * np.sqrt(2 * np.log(len(signal)))
    coeffs_denoised = [pywt.threshold(c, value=uthresh, mode='soft') for c in coeffs]
    return pywt.waverec(coeffs_denoised, wavelet)[:len(signal)]
