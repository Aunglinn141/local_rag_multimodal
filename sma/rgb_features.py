"""Optional local R3D-18 descriptors for research. Does not enter numeric assessment."""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .media import frames, probe
from .storage import arrays


def file_hash(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def extract(source, pack_file, weights, target):
    import torch
    import torchvision
    from torchvision.models.video import R3D_18_Weights, r3d_18

    checksum = file_hash(weights)
    preset = R3D_18_Weights.KINETICS400_V1
    if not checksum.startswith("b3b3357e"):
        raise ValueError("需要 Torchvision 官方 R3D-18 KINETICS400_V1 权重")
    with np.load(pack_file, allow_pickle=False) as data:
        signature = json.loads(str(data["manifest"]))
        if signature["fps"] != 15 or signature["profile"] != "multichannel_v1":
            raise ValueError("此候选提取器使用 15 Hz 多通道特征包")
        if signature.get("source_sha256") != file_hash(source):
            raise ValueError("特征包与输入媒体不匹配")
        pts = data["timestamps_ms"]
        grid_indices = data["frame_index"]
        boxes = data["roi_xyxy"] / np.tile(data["resize_xy"], 2)
        valid = np.all(data["roi_xyxy"] >= 0, axis=1) & (data["track_id"] >= 0)
    model = r3d_18(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device)
    transform = preset.transforms()
    meta = probe(source)
    vectors, spans = [], []
    samples = deque(maxlen=16)
    row = 0
    with (
        torch.inference_mode(),
        frames(
            source,
            meta,
            preferred_indices=np.unique(
                np.r_[0, grid_indices, len(meta["pts_ms"]) - 1]
            ),
        ) as stream,
    ):
        for index, frame in stream:
            if row >= len(pts):
                break
            while row < len(pts) and grid_indices[row] == index:
                if not valid[row]:
                    samples.clear()
                else:
                    x, y, ex, ey = np.rint(boxes[row]).astype(int)
                    roi = frame[max(0, y) : ey, max(0, x) : ex]
                    if not roi.size:
                        samples.clear()
                    else:
                        # Preserve proportions in a square canvas before the official weights transform.
                        h, w = roi.shape[:2]
                        size = np.maximum(
                            1, np.rint(np.array([w, h]) * 160 / max(h, w)).astype(int)
                        )
                        rgb = cv2.cvtColor(
                            cv2.resize(roi, tuple(size)), cv2.COLOR_BGR2RGB
                        )
                        canvas = np.zeros((160, 160, 3), np.uint8)
                        left, top = (160 - size) // 2
                        canvas[top : top + size[1], left : left + size[0]] = rgb
                        samples.append(canvas)
                    if len(samples) == 16 and row % 8 == 7:
                        tensor = torch.from_numpy(np.stack(samples)).permute(0, 3, 1, 2)
                        vector = (
                            model(transform(tensor).unsqueeze(0).to(device))[0]
                            .cpu()
                            .numpy()
                        )
                        vectors.append(vector)
                        spans.append([pts[row - 15], pts[row]])
                row += 1
    arrays(
        target,
        rgb_clip=np.asarray(vectors, np.float32).reshape(-1, 512),
        clip_ms=np.asarray(spans, np.int64).reshape(-1, 2),
        weights_sha256=np.asarray(checksum),
        source_sha256=np.asarray(signature["source_sha256"]),
        torch_version=np.asarray(str(torch.__version__)),
        torchvision_version=np.asarray(str(torchvision.__version__)),
        preprocessing=np.asarray(
            "square ROI then KINETICS400_V1 transforms; 16 frames, stride 8 at 15 Hz"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pack_file", "weights", "target"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.target.exists() or args.target.suffix != ".npz":
        parser.error("请选择尚不存在的 .npz 输出文件")
    extract(args.source, args.pack_file, args.weights, args.target)
