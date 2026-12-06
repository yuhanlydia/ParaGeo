"""Reuse the established WAV decoder/ASR/F0 stages with the frozen multi-attribute child validator."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]


def main():
    import run_b_confirmation_audio as implementation
    from attribute_audio_b_runtime import validate_runtime, validate_environment
    from run_attribute_audio_b_generation import checked_existing
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage", choices=("decode", "asr", "acoustics"), required=True)
    args, _ = parser.parse_known_args()

    def validate_for_stage(root):
        prep, lock, digest = validate_runtime(root)
        validate_environment(lock, "glm" if args.stage == "decode" else "asr")
        return prep, lock, digest

    implementation.validate_runtime = validate_for_stage
    implementation.check_existing = checked_existing
    implementation.main()


if __name__ == "__main__":
    main()
