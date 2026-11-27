import colorsys
import importlib
import threading


try:
    pygame = importlib.import_module("pygame")
except ModuleNotFoundError as error:
    if error.name != "pygame":
        raise
    raise RuntimeError(
        "The 'pygame' package is required. Install it with: "
        "python -m pip install pygame-ce"
    ) from error

try:
    np = importlib.import_module("numpy")
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    raise RuntimeError(
        "The 'numpy' package is required. Install it with: "
        "python -m pip install numpy"
    ) from error

try:
    sd = importlib.import_module("sounddevice")
except ModuleNotFoundError as error:
    if error.name != "sounddevice":
        raise
    sd = None


WIDTH, HEIGHT = 800, 600
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
FPS = 120
WAVE_POINTS = 200
SUPPORTED_EXTS = (".mp3", ".wav", ".ogg")

audio_buffer = np.zeros(BLOCK_SIZE, dtype=np.float32)
buffer_lock = threading.Lock()


def update_ring_buffer(ring_buffer, chunk):
    count = chunk.size
    if count >= BLOCK_SIZE:
        ring_buffer[:] = chunk[-BLOCK_SIZE:]
    elif count > 0:
        ring_buffer[:-count] = ring_buffer[count:]
        ring_buffer[-count:] = chunk
    else:
        ring_buffer.fill(0)

    with buffer_lock:
        np.copyto(audio_buffer, ring_buffer)


def select_audio_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        file_path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=[
                ("Audio files", "*.mp3 *.wav *.ogg"),
                ("MP3 files", "*.mp3"),
                ("WAV files", "*.wav"),
                ("OGG files", "*.ogg"),
            ],
        )
    finally:
        root.destroy()
    return file_path


def choose_audio_source(screen):
    font = pygame.font.Font(None, 36)
    clock = pygame.time.Clock()
    message = ""

    while True:
        screen.fill((10, 10, 20))
        lines = [
            "Выберите источник звука",
            "1 - Микрофон / аудиовход",
            "2 - Выбрать аудиофайл (MP3 / WAV / OGG)",
            "3 - Звук системы (Stereo Mix / аналог)",
            "Или перетащите файл в это окно",
            "Esc - выход",
        ]
        for index, text in enumerate(lines):
            color = (100, 220, 255) if index == 0 else (235, 235, 245)
            rendered = font.render(text, True, color)
            screen.blit(
                rendered,
                rendered.get_rect(center=(WIDTH // 2, 150 + index * 55)),
            )
        if message:
            rendered = font.render(message, True, (255, 130, 130))
            screen.blit(rendered, rendered.get_rect(center=(WIDTH // 2, 500)))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_1:
                    return "microphone", None
                if event.key == pygame.K_2:
                    file_path = select_audio_file()
                    if file_path:
                        return "file", file_path
                if event.key == pygame.K_3:
                    return "system", None
            if event.type == pygame.DROPFILE:
                if event.file.lower().endswith(SUPPORTED_EXTS):
                    return "file", event.file
                message = "Поддерживаются только .mp3, .wav и .ogg"

        clock.tick(FPS)


def create_audio_stream(source, file_path=None):
    if sd is None:
        raise RuntimeError(
            "The 'sounddevice' package is required. Install it with: "
            "python -m pip install sounddevice"
        )

    with buffer_lock:
        audio_buffer.fill(0)

    ring_buffer = np.zeros(BLOCK_SIZE, dtype=np.float32)

    if source == "microphone":

        def mic_callback(indata, frames, time_info, status):
            update_ring_buffer(ring_buffer, indata[:, 0])

        return sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            callback=mic_callback,
        )

    if source == "system":
        devices = sd.query_devices()
        loopback_names = (
            "stereo mix",
            "what u hear",
            "wave out",
            "loopback",
            "monitor",
        )
        system_device = None

        for index, device in enumerate(devices):
            name = device["name"].lower()
            if (
                device["max_input_channels"] > 0
                and any(keyword in name for keyword in loopback_names)
            ):
                system_device = index
                break

        if system_device is None:
            raise RuntimeError(
                "Устройство захвата звука системы не найдено. "
                "Включите Stereo Mix в настройках звука Windows "
                "(Параметры записи звука) или установите аналогичное устройство."
            )

        device = devices[system_device]
        channel_count = min(2, device["max_input_channels"])
        samplerate = int(device["default_samplerate"])

        def system_callback(indata, frames, time_info, status):
            if channel_count == 1:
                chunk = indata[:, 0]
            else:
                chunk = np.mean(indata, axis=1)
            update_ring_buffer(ring_buffer, chunk)

        return sd.InputStream(
            device=system_device,
            channels=channel_count,
            samplerate=samplerate,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=system_callback,
        )

    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1)
    try:
        sound = pygame.mixer.Sound(file_path)
        samples = pygame.sndarray.array(sound).astype(np.float32) / 32768.0
    finally:
        pygame.mixer.quit()

    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    if samples.size == 0:
        raise ValueError(f"В файле нет аудиоданных: {file_path}")

    position = 0

    def file_audio_callback(outdata, frames, time_info, status):
        nonlocal position

        outdata.fill(0)
        end = min(position + frames, samples.size)
        count = end - position
        chunk = samples[position:end]
        outdata[:count, 0] = chunk
        position = end

        update_ring_buffer(ring_buffer, chunk)

        if position >= samples.size:
            raise sd.CallbackStop

    return sd.OutputStream(
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        callback=file_audio_callback,
    )


def main():
    try:
        pygame.init()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Winamp 2000s Visualizer")
        clock = pygame.time.Clock()

        audio_source = choose_audio_source(screen)
        if audio_source is None:
            return

        stream = create_audio_stream(*audio_source)

        feedback_surf = pygame.Surface((WIDTH, HEIGHT))
        feedback_surf.fill((0, 0, 0))

        fade = pygame.Surface((WIDTH, HEIGHT))
        fade.fill((0, 0, 0))
        fade.set_alpha(18)

        window = np.hanning(BLOCK_SIZE).astype(np.float32)
        norm_factor = np.float32(2.0 / window.sum())
        fft_input = np.empty(BLOCK_SIZE, dtype=np.float32)
        local_audio = np.empty(BLOCK_SIZE, dtype=np.float32)

        wave_indices = np.linspace(
            0, BLOCK_SIZE - 1, WAVE_POINTS, dtype=np.intp
        )
        wave_x = np.linspace(0, WIDTH - 1, WAVE_POINTS, dtype=np.intp)

        hue = 0.0
        running = True

        with stream:
            while running and stream.active:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN
                        and event.key == pygame.K_ESCAPE
                    ):
                        running = False

                if not running:
                    break

                with buffer_lock:
                    np.copyto(local_audio, audio_buffer)

                np.multiply(local_audio, window, out=fft_input)
                fft_data = np.abs(np.fft.rfft(fft_input)) * norm_factor
                bass = float(np.mean(fft_data[1:10]) * 40)
                mid = float(np.mean(fft_data[10:60]) * 20)

                zoom = 1.02 + min(bass * 0.002, 0.08)
                angle = 0.5 + min(mid * 0.05, 3.0)
                transformed = pygame.transform.rotozoom(
                    feedback_surf, angle, zoom
                )

                feedback_surf.fill((0, 0, 0))
                feedback_surf.blit(
                    transformed,
                    transformed.get_rect(center=(WIDTH // 2, HEIGHT // 2)),
                )
                feedback_surf.blit(fade, (0, 0))

                hue = (hue + 0.005 + bass * 0.0005) % 1.0
                color = tuple(
                    int(channel * 255)
                    for channel in colorsys.hsv_to_rgb(hue, 0.9, 1.0)
                )

                wave_y = np.clip(
                    HEIGHT // 2 + local_audio[wave_indices] * 250,
                    0,
                    HEIGHT - 1,
                ).astype(np.intp)
                points = list(zip(wave_x, wave_y))
                pygame.draw.lines(feedback_surf, color, False, points, 3)

                screen.blit(feedback_surf, (0, 0))
                pygame.display.flip()
                clock.tick(FPS)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()