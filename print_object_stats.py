import sys
sys.path.insert(0, 'pkm/src')
from pkm.env.scene.archive2_object_set import Archive2ObjectSet

cfg = Archive2ObjectSet.Config(
    root_path='Archive_2/CORN_objects',
    obj_list='Archive_2/test_objects.txt',
    cache_dir='/tmp/archive2_poses')
s = Archive2ObjectSet(cfg)

print(f"{'Object':<55} {'mass(kg)':>10} {'radius(m)':>10} {'height(m)':>10}")
print('-' * 90)
for k in s.keys():
    b = s.aabb(k)
    height = float(b[1, 2] - b[0, 2])
    print(f"{k:<55} {s.mass(k):>10.3f} {s.radius(k):>10.3f} {height:>10.3f}")
