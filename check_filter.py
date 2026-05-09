import sys
sys.path.insert(0, 'pkm/src')
from pkm.env.scene.archive2_object_set import Archive2ObjectSet

cfg = Archive2ObjectSet.Config(
    root_path='Archive_2/CORN_objects',
    obj_list='Archive_2/test_objects.txt',
    cache_dir='/tmp/archive2_poses')
s = Archive2ObjectSet(cfg)

print(f"{'Object':<55} {'num_verts':>10} {'num_hulls':>10} {'filtered?':>10}")
print('-' * 90)
for k in s.keys():
    nv = s.num_verts(k)
    nh = s.num_hulls(k)
    filtered = nv >= 8192 or nh >= 128
    print(f"{k:<55} {nv:>10} {nh:>10} {'YES' if filtered else 'no':>10}")
