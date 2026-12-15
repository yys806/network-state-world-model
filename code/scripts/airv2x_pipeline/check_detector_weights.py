"""Strict CPU reload and synthetic forward of the two locally archived detectors."""

import json
import sys

import torch

from local_reference import ARTIFACTS, restore_source


def pillars():
    return {
        "voxel_features": torch.tensor([[[0.1, 0.2, 0.3, 1.0]], [[0.2, 0.4, 0.3, 1.0]]]),
        "voxel_num_points": torch.tensor([1, 1]),
        "voxel_coords": torch.tensor([[0, 0, 5, 10], [0, 0, 6, 11]]),
    }


def airv2x_input(model):
    agents = {
        agent: {"batch_idxs": [0], "record_len": torch.tensor([1]), "batch_merged_lidar_features_torch": pillars()}
        for agent in ("vehicle", "rsu", "drone")
    }
    slots = model.max_cav_num
    return {**agents, "prior_encoding": torch.zeros(1, slots, 3),
            "spatial_correction_matrix": torch.eye(4).expand(1, slots, 4, 4).clone()}


def where2comm_input(model):
    return {model.modality: pillars(), "record_len": torch.tensor([1]),
            "pairwise_t_matrix": torch.eye(4).reshape(1, 1, 1, 4, 4)}


def main():
    sys.path.insert(0, str(restore_source()))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.models.airv2x_v2xvit import Airv2xV2XVit
    from opencood.models.common_modules.point_pillar_scatter import PointPillarScatter
    from opencood.models.point_pillar_where2comm import PointPillarWhere2comm

    torch.set_num_threads(1)
    results = {}
    for model_cls, directory, name, batch in (
        (Airv2xV2XVit, "ckpt_v2xvit_release", "best.pth", airv2x_input),
        (PointPillarWhere2comm, "ckpt_where2comm", "net_epoch40.pth", where2comm_input),
    ):
        base = ARTIFACTS / directory
        config = load_yaml(str(base / "config.yaml"))
        model = model_cls(config["model"]["args"]).eval()
        state = torch.load(base / name, map_location="cpu", weights_only=True)
        model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
        # Bound the synthetic grid after loading native model parameters and shapes.
        for module in model.modules():
            if isinstance(module, PointPillarScatter):
                module.nx = module.ny = 32
        with torch.inference_mode():
            outputs = model(batch(model))
        shapes = {}
        for key in ("psm", "rm"):
            output = outputs[key]
            if output.ndim != 4 or not output.numel() or not torch.isfinite(output).all():
                raise ValueError(f"{model_cls.__name__}: invalid {key} output")
            shapes[key] = list(output.shape)
        results[model_cls.__name__] = {"strict_load_tensors": len(state), "synthetic_grid": [32, 32],
                                      "synthetic_output_shapes": shapes}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
