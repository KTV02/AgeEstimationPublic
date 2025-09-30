import argparse
import logging
import os
import csv
import numpy as np
import cv2
import torch

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Union
from mivolo.data.data_reader import InputType, get_all_files, get_input_type
from mivolo.predictor import Predictor
from timm.utils import setup_default_logging

_logger = logging.getLogger("inference")
@dataclass
class SessionConfig:
    detector_weights: str
    checkpoint: str
    with_persons: bool = True
    disable_faces: bool = False
    draw: bool = True
    device: str = "cuda:0"

    # fields that change per-call, so we exclude them from `__init__`
    # and fill them later
    input:   str = field(init=False, repr=False)
    output:  str = field(init=False, repr=False)

    @staticmethod
    def from_args(args) -> "SessionConfig":
        return SessionConfig(
            detector_weights=args.detector_weights,
            checkpoint=args.checkpoint,
            with_persons=args.with_persons,
            disable_faces=args.disable_faces,
            draw=args.draw,
            device=args.device
        )

def get_parser():
    import argparse

    parser = argparse.ArgumentParser(description="MiVOLO Batch Image Inference")

    # Optional input → prompt if not provided
    parser.add_argument("--input", type=str, required=False,
                        help="Path to an image or folder with images")
    parser.add_argument("--output", type=str, required=True,
                        help="Folder for saving output images")
    parser.add_argument("--detector-weights", type=str, required=True,
                        help="Path to YOLOv8 detector weights")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to MiVOLO model checkpoint")

    parser.add_argument("--with-persons", action="store_true", default=False,
                        help="Use detected persons in addition to faces")
    parser.add_argument("--disable-faces", action="store_true", default=False,
                        help="Disable face detection entirely")
    parser.add_argument("--draw", action="store_true", default=False,
                        help="Draw and save annotated output images")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to run inference on (e.g., 'cuda:0' or 'cpu')")

    return parser

class InferenceSession:
    """
    Load MiVOLO + detector **once** and reuse for many images / folders.
    """

    def __init__(self, cfg: SessionConfig, verbose: bool = True):
        setup_default_logging()

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.cfg = cfg
        self._predictor = Predictor(cfg, verbose=verbose)  # heavy op



    def write_results_to_csv(self, nested_results, output_path):
        """
        Write a nested list of dictionaries (predictions) to a CSV file.
        Each sublist corresponds to one image and contains 0 or more result dicts.

        Parameters:
            nested_results (list of list of dict): Predictions grouped by image.
            output_path (str): Destination CSV file path.
        """
        if not nested_results:
            raise ValueError("No results to write.")

        # Flatten the nested list
        flat_results = [entry for sublist in nested_results for entry in sublist]

        if not flat_results:
            raise ValueError("All result lists are empty.")

        # Get all fieldnames from union of keys
        fieldnames = sorted({key for result in flat_results for key in result.keys()})

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_results)

        print(f"Saved {len(flat_results)} rows to {output_path}")


    def run(self, input_path: Union[str, Path], output_dir: Union[str, Path]):
        """
        Process either a single image or a folder of images.

        Parameters
        ----------
        input_path : str | pathlib.Path
            Image file or directory containing images.
        output_dir : str | pathlib.Path
            Where to save outputs (images + CSV).
        """
        self.cfg.input  = str(input_path)
        self.cfg.output = str(output_dir)
        os.makedirs(self.cfg.output, exist_ok=True)

        input_type = get_input_type(self.cfg.input)
        if input_type != InputType.Image:
            raise ValueError(
                "Only static image or image folder input is supported."
            )

        image_files = (
            get_all_files(self.cfg.input)
            if os.path.isdir(self.cfg.input) else [self.cfg.input]
        )

        all_results: List[List[dict]] = []

        for img_path in image_files:
            _logger.info("Processing %s …", img_path)
            img = cv2.imread(img_path)
            if img is None:
                _logger.warning("Could not read image %s, skipping.", img_path)
                continue

            # ---- predictor inference -------------------------------------------------
            detected_objects, output_image, heatMap = self._predictor.recognize(img)
            result = self._predictor.results or []
            for r in result:
                r["image"] = os.path.basename(img_path)
            all_results.append(result)

            # ---- optional draw & save -----------------------------------------------
            if self.cfg.draw:
                base = Path(img_path).stem
                out_img  = Path(self.cfg.output) / f"out_{base}.jpg"
                out_heat = Path(self.cfg.output) / f"out_{base}_heatMap.jpg"

                ok = cv2.imwrite(str(out_img), output_image)
                if not ok:
                    _logger.error("cv2.imwrite failed for %s", out_img)

                if not np.all(heatMap == 0) and heatMap is not None:
                    from PIL import Image
                    Image.fromarray(heatMap).save(out_heat)
                _logger.info("Saved results to %s", out_img)

        # ---- CSV -------------------------------------------------------------------
        self.write_results_to_csv(all_results, os.path.join(self.cfg.output, f"out_results.csv"))
        _logger.info("✓ Finished batch of %d file(s)", len(image_files))

if __name__ == "__main__":

    parser = get_parser()
    args = parser.parse_args()

    # Build config without input/output
    cfg = SessionConfig.from_args(args)
    session = InferenceSession(cfg)

    inp = args.input or input("Path to image or folder: ").strip()
    session.run(inp, args.output)
    # Prompt if input not provide
    while(args.input == None):
        inp = args.input or input("Path to image or folder: ").strip()
        session.run(inp, args.output)

