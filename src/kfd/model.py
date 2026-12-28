"""Loading model weights. A .pt file is a pickle, so a plain load runs whatever code its author put in it."""

import os


def load_yolo(weights):
    """YOLO model from `weights`, refusing checkpoints that hold anything but known Ultralytics/torch types.

    Ultralytics is imported here, not at module level, so scripts only pay for it when they use a model.
    """
    os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"  # read once, when ultralytics is first imported; workers inherit it
    import torch
    from ultralytics import YOLO, utils
    from ultralytics.nn import tasks

    # Without either of these Ultralytics falls back to the unsafe load without saying so.
    if not hasattr(tasks, "SAFE_LOAD") or not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
        raise RuntimeError("safe loading of .pt weights needs torch>=2.6 and the ultralytics version in "
                           "requirements.txt")
    utils.SAFE_LOAD = tasks.SAFE_LOAD = True  # in case ultralytics was imported before the variable was set
    return YOLO(str(weights))
