import importlib.util


MAX_INFERENCE_WIDTH = 480
INFERENCE_IMAGE_SIZE = 480
DEFAULT_FRAME_STRIDE = 5


def tracking_dependency_available():
    return importlib.util.find_spec("lap") is not None


def resized_dimensions(width, height, max_width=MAX_INFERENCE_WIDTH):
    """Return even video dimensions scaled down to the maximum width."""
    if width <= 0 or height <= 0 or max_width <= 0:
        raise ValueError("Video dimensions and maximum width must be positive.")

    output_width = min(width, max_width)
    if output_width % 2:
        output_width -= 1

    scale = output_width / width
    output_height = max(2, int(round(height * scale / 2)) * 2)
    return output_width, output_height


def should_process_frame(source_frame_number, frame_stride):
    """Sample the first frame and then every frame_stride-th source frame."""
    if source_frame_number < 1 or frame_stride < 1:
        raise ValueError("Frame number and frame stride must be positive.")
    return (source_frame_number - 1) % frame_stride == 0


def estimate_remaining_seconds(elapsed_seconds, frames_read, total_frames):
    if elapsed_seconds < 0 or frames_read <= 0 or total_frames <= 0:
        return None
    return max(0.0, elapsed_seconds * (total_frames / frames_read - 1))


def format_duration(seconds):
    total_seconds = max(0, int(round(seconds)))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    if minutes:
        return f"{minutes}m {remaining_seconds:02d}s"
    return f"{remaining_seconds}s"
