#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIJWM 补丁：让 AirV2X 官方管线在「无 camera/depth png」的数据集上正常跑纯 LiDAR。

依据（均已读源码核实）：
- 配置 airv2x_HEAL_collab_lidar.yaml: active_sensors ["lidar"]，
  vehicle/rsu/drone 三者 modalities 均 ["lidar"]（第 160/190/220 行），
  Airv2xBase.init_encoders 只按 modalities 建编码器 → 没有相机编码器。
- 但 basedataset.py:279/283 无条件读 cameras/depth，camera_utils.load_camera_data
  逐个 Image.open，缺文件即崩。
- intermediate_fusion_dataset.py:490 同样无条件取 "cameras"，N=0 时
  params["delay_extrinsic"].reshape(0,4,4) 会对 64 元素数组报错。

改动只涉及「跳过无用的相机读取」，不改任何科学口径。
用法：python3 pijwm_patch_lidar_only.py <repo_root>
"""
import sys
from pathlib import Path

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/code")

BASE = REPO / "opencood/data_utils/datasets/airv2x/basedataset.py"
INTER = REPO / "opencood/data_utils/datasets/airv2x/intermediate_fusion_dataset.py"

P1_OLD = '''            data[cav_id]["cameras"] = load_camera_data(
                cav_content[timestamp_key_delay]["cameras"]
            )
            
            data[cav_id]["depth"] = load_camera_data(
                cav_content[timestamp_key_delay]["depth"]
            )'''

P1_NEW = '''            # PIJWM: 纯 LiDAR 数据集无 camera/depth png，缺键按空列表处理
            data[cav_id]["cameras"] = load_camera_data(
                cav_content[timestamp_key_delay].get("cameras", [])
            )
            
            data[cav_id]["depth"] = load_camera_data(
                cav_content[timestamp_key_delay].get("depth", [])
            )'''

P2_OLD = '''        camera_data_list = selected_cav_base["cameras"]
        depth_data_list = selected_cav_base.get("depth", [])
        params = selected_cav_base["params"]

        N = len(camera_data_list)
        camera_to_lidar_matrix = params["delay_extrinsic"].reshape(N, 4, 4)
        camera_intrinsics = params["delay_intrinsic"].reshape(N, 3, 3)'''

P2_NEW = '''        camera_data_list = selected_cav_base.get("cameras", [])
        depth_data_list = selected_cav_base.get("depth", [])
        params = selected_cav_base["params"]

        N = len(camera_data_list)
        # PIJWM: N=0（纯 LiDAR）时不能对真实 extrinsics 做 reshape(0,4,4)
        camera_to_lidar_matrix = params["delay_extrinsic"].reshape(N, 4, 4) if N else None
        camera_intrinsics = params["delay_intrinsic"].reshape(N, 3, 3) if N else None'''

P3_OLD = '''        selected_cav_processed.update(
            {
            "cam_inputs": 
                {
                    "imgs": torch.stack(imgs), # [Ncam, 3or4, H, W]
                    "intrinsics": torch.stack(intrins),
                    "extrinsics": torch.stack(extrinsics),
                    "rots": torch.stack(rots),
                    "trans": torch.stack(trans),
                    "post_rots": torch.stack(post_rots),
                    "post_trans": torch.stack(post_trans),
                }
            }
        )'''

P3_NEW = '''        selected_cav_processed.update(
            {"cam_inputs": self._pijwm_build_cam_inputs(
                imgs, intrins, extrinsics, rots, trans, post_rots, post_trans)}
        )'''

HELPER = '''
    @staticmethod
    def _pijwm_build_cam_inputs(imgs, intrins, extrinsics, rots, trans,
                                post_rots, post_trans):
        """PIJWM: 纯 LiDAR 数据（无 camera/depth png）时返回空 dict，跳过相机堆叠。"""
        if len(imgs) == 0:
            return {}
        return {
            "imgs": torch.stack(imgs),  # [Ncam, 3or4, H, W]
            "intrinsics": torch.stack(intrins),
            "extrinsics": torch.stack(extrinsics),
            "rots": torch.stack(rots),
            "trans": torch.stack(trans),
            "post_rots": torch.stack(post_rots),
            "post_trans": torch.stack(post_trans),
        }
'''

ANCHOR = '''    def get_item_single_car(self, selected_cav_base, ego_pose):'''


def patch_text(path: Path, pairs, marker):
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        print(f"[SKIP] {path.name} 已打过补丁")
        return False
    for old, new in pairs:
        if old not in txt:
            raise SystemExit(f"[FAIL] {path.name}: 找不到待替换片段\n{old[:160]}")
        if txt.count(old) != 1:
            raise SystemExit(f"[FAIL] {path.name}: 片段出现 {txt.count(old)} 次，不唯一")
        txt = txt.replace(old, new)
    path.write_text(txt, encoding="utf-8")
    print(f"[OK] {path.name}")
    return True


def main():
    assert BASE.exists() and INTER.exists(), f"找不到源文件，检查 {REPO}"
    patch_text(BASE, [(P1_OLD, P1_NEW)], "PIJWM: 纯 LiDAR 数据集无 camera/depth png")
    changed = patch_text(INTER, [(P2_OLD, P2_NEW), (P3_OLD, P3_NEW)],
                         "PIJWM: N=0（纯 LiDAR）")
    if changed:
        txt = INTER.read_text(encoding="utf-8")
        assert ANCHOR in txt
        txt = txt.replace(ANCHOR, HELPER.lstrip("\n") + "\n" + ANCHOR, 1)
        INTER.write_text(txt, encoding="utf-8")
        print("[OK] 已插入 _pijwm_build_cam_inputs 辅助函数")
    print("PATCH_DONE")


if __name__ == "__main__":
    main()
