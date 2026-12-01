from pathlib import Path

p = Path("/root/code/opencood/loss/point_pillar_loss_multiclass.py")
s = p.read_text(encoding="utf-8")
old = """        obj_loss_src = self.obj_loss_func(
            obj_preds, pos_mask.float(), weights=cls_weights
        )"""
new = """        obj_loss_src = self.obj_loss_func(
            obj_preds, pos_mask.float(),
            weights=cls_weights.view(obj_preds.shape)
        )"""
assert s.count(old) == 1, "锚点不唯一"
p.write_text(s.replace(old, new, 1), encoding="utf-8")
print("[OK] 权重已 reshape 成 obj 形状")
