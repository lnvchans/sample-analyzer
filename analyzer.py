import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile


def analyze(filename):
    rate, data = wavfile.read(filename)

    if len(data) == 0:
        raise ValueError('Файл не содержит звука')

    if data.dtype == np.uint8:
        data = (data.astype(float) - 128) / 128
    elif np.issubdtype(data.dtype, np.signedinteger):
        data = data.astype(float) / abs(np.iinfo(data.dtype).min)
    else:
        data = data.astype(float)

    duration = len(data) / rate
    peak = np.max(np.abs(data))

    if data.ndim == 2:
        channel = np.argmax(np.mean(data ** 2, axis=0))
        data = data[:, channel]

    t = np.arange(len(data)) / rate
    spectrum = np.abs(np.fft.rfft(data - np.mean(data)))
    frequencies = np.fft.rfftfreq(len(data), 1 / rate)

    frequency = 0
    if len(spectrum) > 1 and np.max(spectrum[1:]) > 0:
        frequency = frequencies[np.argmax(spectrum[1:]) + 1]

    print('Длительность:', round(duration, 3), 'с')
    print('Частота дискретизации:', rate, 'Гц')
    print('Пиковая амплитуда:', round(peak, 3))
    if frequency == 0:
        print('Преобладающая частота: не определена')
    else:
        print('Преобладающая частота:', round(frequency, 2), 'Гц')

    plt.figure(figsize=(10, 4))
    plt.plot(t, data)
    plt.title('Звуковая волна')
    plt.xlabel('Время, с')
    plt.ylabel('Амплитуда')
    plt.grid()
    plt.tight_layout()

    plt.figure(figsize=(10, 4))
    plt.semilogx(frequencies[1:], spectrum[1:])
    plt.title('Частотный спектр')
    plt.xlabel('Частота, Гц')
    plt.ylabel('Модуль спектра')
    plt.grid()
    plt.tight_layout()
    plt.show()

    return duration, rate, peak, frequency


if __name__ == '__main__':
    filename = input('Путь к WAV-файлу: ').strip().strip('"')
    try:
        analyze(filename)
    except (OSError, ValueError) as error:
        print('Не удалось открыть файл:', error)
