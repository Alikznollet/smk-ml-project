import os
from pathlib import Path
import questionary
import sys

def get_available_models(models_dir: Path):
    # Exit with an error message if the directory doesn't exist
    if not models_dir.exists():
        print(f"\n[Error] Cannot find models directory at: {models_dir}")
        sys.exit(1)
    
    valid_exts = {".zip", ".pt", ".pth", ".onnx"} # valid files.
    return [
        f.name for f in models_dir.iterdir()
        if f.is_file() and f.suffix in valid_exts
    ]

def main():

    # models_dir is the directory where trained model files are stored
    # models_dir is the sibling dir
    base_dir = Path(__file__).resolve().parent
    models_dir = (base_dir.parent / "models").resolve()

    model_files = get_available_models(models_dir)

    if not model_files:
        print(f"\n[!] No model files found in {models_dir}")
        print("    Please add some trained model files (e.g., .zip) and run again.")
        return

    # Display the title and instructions
    print("=" * 50)
    print("      SUPER MARIO KART - AI MODEL SELECTOR")
    print("=" * 50)

    # Prompt the user to select models for the race
    selected = questionary.checkbox(
        "Select models to race (Space to toggle, Enter to confirm):",
        choices=model_files,
        instruction="\n(Select 1 for a Solo run, or 2 for a Head-to-Head Race)"
    ).ask()

    # Handle user canceling (Ctrl+C) or selecting nothing
    if not selected:
        print("\nNo models selected. Exiting.")
        return

    # Enforce Mario Kart's 2-player limit
    if len(selected) > 2:
        print(f"\n[!] Super Mario Kart only supports up to 2 players. You selected {len(selected)}.")
        return

    # Convert chosen file names to full absolute paths
    selected_paths = [str(models_dir / name) for name in selected]

    # Display the selected models before launching the race
    print(f"\nReady to launch with {len(selected_paths)} player(s):")
    for i, path in enumerate(selected_paths, start=1):
        print(f"  Player {i}: {os.path.basename(path)}")

    # TODO: start the race script with the selected models.
    print("\n[TODO: Launch race script here]")

if __name__ == "__main__":
    main()