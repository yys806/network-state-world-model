import sys
sys.path.insert(0, '/home/ubuntu/code'); sys.path.insert(0, '/home/ubuntu')
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset

cfg = yu.load_yaml('/home/ubuntu/ckpt/v2xvit/config.yaml')
cfg['root_dir'] = cfg['validate_dir'] = cfg['test_dir'] = '/home/ubuntu/test_hold/test'
ds = build_dataset(cfg, visualize=False, train=False)
n = len(ds)
print("batches", n)
bad = []
for i in range(n):
    try:
        ds.retrieve_base_data(i)
    except Exception as e:
        bad.append((i, type(e).__name__, str(e)[:40]))
print("total", n, "bad", len(bad))
print(bad[:12])
