"""Prepare, train, or evaluate one archived detector configuration."""
import argparse
import json
import os
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parent
HEADS = ("retinanet", "detr", "fcos", "faster_rcnn", "cascade_rcnn", "atss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "train", "infer"))
    parser.add_argument("--head", choices=HEADS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, help="Shared directory containing the four runtime dependencies")
    parser.add_argument("--dataset", type=Path, help="Dataset root containing annotations/ and images/")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    config_path = run / "finetune_config.json"

    if args.mode == "prepare":
        if not args.runtime:
            parser.error("--runtime is required for prepare")
        links = {name: (args.runtime / name).resolve() for name in
                 ("weights", "pager_repository", "vendor", "native_ops")}
        for target in links.values():
            if name != "weights" and not target.is_dir():
                parser.error(f"Missing dependency directory: {target}")
        run.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(REPO / "geometry.json", run / "geometry.json")
        shutil.copytree(REPO / "pager_detection", run / "pager_detection", ignore=shutil.ignore_patterns("__pycache__"))
        config = json.loads((REPO / "configs" / args.head / "finetune_config.json").read_text())
        config.update(root=str(run), geometry=str(run / "geometry.json"), record=run.name)
        config_path.write_text(json.dumps(config, indent=2))
        for name, target in links.items():
            (run / name).symlink_to(target, target_is_directory=True)
        print(config_path)
        return

    if not args.dataset:
        parser.error("--dataset is required")
    config = json.loads(config_path.read_text())
    if config["head"] != args.head or Path(config["root"]) != run:
        parser.error("The prepared run directory does not match the selected head or path")
    if args.mode == "infer" and not (args.checkpoint and args.output):
        parser.error("infer requires --checkpoint and --output")
    os.environ["PAGER_RUN_ROOT"] = str(run)
    import sys
    sys.path.insert(0, str(run))
    import torch
    from pager_detection import common

    common.DATA = args.dataset.resolve() / "annotations"
    common.IMAGES = args.dataset.resolve() / "images"
    for split, images in (("train", "train2017"), ("val", "val2017")):
        if not (common.DATA / f"{split}_full.json").is_file() or not (common.IMAGES / images).is_dir():
            parser.error(f"Missing dataset files for {split}")
    if args.mode in ("preflight", "train"):
        if args.mode == "train" and (not (run / "gpu_preflight.json").exists() or not json.loads((run / "gpu_preflight.json").read_text()).get("passed")):
            parser.error("Training requires a successful preflight in the prepared run directory")
        from pager_detection.finetune import main as train
        sys.argv = [sys.argv[0]] + (["--preflight"] if args.mode == "preflight" else [])
        train()
        return

    from pager_detection.backbone import FrozenPaGeR
    from pager_detection.heads import Detector
    from pager_detection.evaluate import evaluate

    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new inference output directory")
    checkpoint = args.checkpoint.resolve()
    if args.head != "fcos":
        parser.error("This release distributes an inference weight for FCOS only")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if state.get("format") != "spherical_fcos_inference_v1":
        parser.error("Use the exported FCOS inference weight")
    saved = state["config"]
    if saved["head"] != args.head or saved["fusion"] != config["fusion"]:
        parser.error("Checkpoint head or fusion mode does not match the prepared configuration")
    backbone, detector = FrozenPaGeR(initialize=False), Detector(args.head)
    backbone.load_state_dict(state["backbone"], strict=True)
    detector.load_state_dict(state["model"], strict=True)
    epoch, step = state["epoch"], state["step"]
    del state
    backbone = backbone.cuda().eval()
    detector = detector.cuda().eval()
    metrics = evaluate(backbone, detector, output, batch=1, split=args.split)
    metrics.update(epoch=epoch, step=step, checkpoint_sha256=common.sha(checkpoint))
    common.write(output / "metrics.json", metrics)
    print(json.dumps({k: metrics[k] for k in ("AP", "AP50", "AP75")}))


if __name__ == "__main__":
    main()


