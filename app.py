import argparse
import os
import sys
import time
import threading
import urllib.request

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter_landscape/float16/latest/"
    "selfie_segmenter_landscape.tflite"
)
MODEL_PATH = "selfie_segmenter_landscape.tflite"


def download_model(model_path: str):
    if os.path.exists(model_path):
        return
    urllib.request.urlretrieve(MODEL_URL, model_path)


def parse_source(source_value):
    try:
        return int(source_value)
    except ValueError:
        return source_value


def parse_color(color_text):
    parts = color_text.split(",")
    if len(parts) != 3:
        raise ValueError("Color must be in R,G,B format, for example: 0,177,64")
    r, g, b = [int(x) for x in parts]
    return (b, g, r)


def ensure_odd(x):
    return x if x % 2 == 1 else x + 1


class ThreadedVideoCapture:
    def __init__(self, source, width, height):
        if sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(source)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.lock = threading.Lock()
        self.stopped = False
        self.ret = False
        self.frame = None

        if self.cap.isOpened():
            self.ret, self.frame = self.cap.read()

        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                time.sleep(0.01)
                continue

            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


def build_background(frame, mode, solid_color_bgr, bg_image_static, blur_ksize):
    h, w = frame.shape[:2]

    if mode == "blur":
        k = ensure_odd(blur_ksize)
        return cv2.GaussianBlur(frame, (k, k), 0)

    if mode == "color":
        bg = np.empty_like(frame)
        bg[:] = solid_color_bgr
        return bg

    if mode == "image":
        if bg_image_static is not None:
            return cv2.resize(bg_image_static, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.empty_like(frame)
        bg[:] = (0, 177, 64)
        return bg

    return np.zeros_like(frame)


def main():
    parser = argparse.ArgumentParser(
        description="Real-time background removal via MediaPipe Selfie Segmentation"
    )
    parser.add_argument("--source", default=0, help="Camera index (0) or path to video file")
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=480, help="Capture height")
    parser.add_argument("--mode", default="blur", choices=["blur", "color", "image"],
                        help="Background mode: blur | color | image")
    parser.add_argument("--bg", default="bg.jpg", help="Path to background image for --mode image")
    parser.add_argument("--color", default="0,177,64", help="Background color in R,G,B")
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask threshold")
    parser.add_argument("--blur-ksize", type=int, default=41, help="Blur kernel size")
    parser.add_argument("--smooth", type=float, default=0.5, help="Temporal smoothing factor")
    parser.add_argument("--model-path", default=MODEL_PATH, help="Path to .tflite model")
    parser.add_argument("--no-flip", action="store_true", help="Disable selfie flip")
    args = parser.parse_args()

    try:
        download_model(args.model_path)
    except Exception as e:
        print(f"[ERROR] Model download failed: {e}")
        return

    BaseOptions = mp.tasks.BaseOptions
    ImageSegmenter = mp.tasks.vision.ImageSegmenter
    ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=args.model_path),
        running_mode=RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )

    source = parse_source(args.source)
    cap = ThreadedVideoCapture(source, args.width, args.height)

    if not cap.isOpened():
        print("[ERROR] Cannot open video source.")
        return

    time.sleep(0.2)
    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        print("[ERROR] Cannot read first frame from source.")
        cap.release()
        return

    actual_h, actual_w = first_frame.shape[:2]

    try:
        solid_color_bgr = parse_color(args.color)
    except ValueError as e:
        print(f"[ERROR] {e}")
        cap.release()
        return

    cfg_extra = []
    if args.mode == "image":
        cfg_extra.append(f"bg={args.bg!r}")
    if args.mode == "color":
        cfg_extra.append(f"color_rgb={args.color}")
    cfg_tail = (" " + " ".join(cfg_extra)) if cfg_extra else ""

    print(
        "[CONFIG]",
        f"source={source!r}",
        f"capture={actual_w}x{actual_h} (asked {args.width}x{args.height})",
        f"mode={args.mode}",
        f"threshold={args.threshold} smooth={args.smooth} blur_ksize={ensure_odd(args.blur_ksize)}",
        f"model={args.model_path} no_flip={args.no_flip}" + cfg_tail,
    )

    bg_image_static = None
    bg_image_resized = None
    bg_cached_size = None
    if args.mode == "image":
        bg_image_static = cv2.imread(args.bg)
        if bg_image_static is None:
            print(f"[ERROR] Cannot load background image {args.bg!r}, using green fallback.")

    prev_mask = None
    fps_window = []
    last_timestamp_ms = 0

    try:
        segmenter_ctx = ImageSegmenter.create_from_options(options)
    except Exception as e:
        print(f"[ERROR] Failed to create segmenter: {e}")
        cap.release()
        return

    with segmenter_ctx as segmenter:
        while True:
            t0 = time.perf_counter()

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            try:
                result = segmenter.segment_for_video(mp_image, timestamp_ms)
            except Exception as e:
                print(f"[ERROR] Segmentation failed: {e}")
                break

            mask = result.confidence_masks[0].numpy_view()

            if mask.ndim == 3 and mask.shape[-1] == 1:
                mask = mask[:, :, 0]

            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

            mask = mask.astype(np.float32, copy=False)

            if args.smooth > 0 and prev_mask is not None:
                mask = args.smooth * prev_mask + (1.0 - args.smooth) * mask
            prev_mask = mask.copy()

            condition = mask > args.threshold

            if args.mode == "image" and bg_image_static is not None:
                if bg_cached_size != (w, h):
                    bg_image_resized = cv2.resize(bg_image_static, (w, h), interpolation=cv2.INTER_LINEAR)
                    bg_cached_size = (w, h)
                bg = bg_image_resized
            else:
                bg = build_background(
                    frame=frame,
                    mode=args.mode,
                    solid_color_bgr=solid_color_bgr,
                    bg_image_static=None,
                    blur_ksize=args.blur_ksize,
                )

            output = frame.copy()
            output[~condition] = bg[~condition]

            t1 = time.perf_counter()
            fps_inst = 1.0 / max(t1 - t0, 1e-9)
            fps_window.append(fps_inst)
            if len(fps_window) > 30:
                fps_window.pop(0)
            fps_display = sum(fps_window) / len(fps_window)

            cv2.putText(output, f"FPS: {fps_display:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(output, f"Mode: {args.mode} | {w}x{h}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

            cv2.imshow("Background Removal - MediaPipe [ESC to quit]", output)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
