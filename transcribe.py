
import argparse
import time

import mlx_whisper

from server.config import DEFAULT_LANGUAGE, MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_file")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    args = parser.parse_args()

    start = time.perf_counter()

    result = mlx_whisper.transcribe(
        args.audio_file,
        path_or_hf_repo=MODEL,
        language=args.language,
        task="transcribe",
        verbose=False,
        temperature=0.0,
    )

    elapsed = time.perf_counter() - start

    print("\nTranscription:")
    print(result["text"])
    print(f"\nProcessing time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
