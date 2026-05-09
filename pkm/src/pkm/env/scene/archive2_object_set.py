#!/usr/bin/env python3

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Optional, Tuple

import numpy as np
import trimesh
from tqdm.auto import tqdm

from pkm.util.config import ConfigBase
from pkm.env.scene.object_set import ObjectSet
from pkm.env.scene.util import sample_stable_poses

URDF_HEADER = '''<robot name="robot">
  <link name="base_link">
    <inertial>
      <mass value="{mass}"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="{ixx}" ixy="0" ixz="0" iyy="{iyy}" iyz="0" izz="{izz}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{vis_mesh}" scale="1.0 1.0 1.0"/>
      </geometry>
    </visual>
{collision_blocks}  </link>
</robot>
'''

COLLISION_BLOCK = '''    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{col_mesh}" scale="1.0 1.0 1.0"/>
      </geometry>
    </collision>
'''


def _parse_xml(xml_path: str):
    """Extract mass, diaginertia, visual mesh, and collision mesh filenames."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    obj_dir = str(Path(xml_path).parent)

    inertial = root.find('.//inertial')
    mass = float(inertial.attrib['mass'])
    diag = [float(x) for x in inertial.attrib['diaginertia'].split()]
    ixx, iyy, izz = diag[0], diag[1], diag[2]

    asset = root.find('asset')
    vis_mesh = None
    col_meshes = []
    mesh_file_map = {
        m.attrib.get('name', Path(m.attrib['file']).stem): os.path.join(obj_dir, m.attrib['file'])
        for m in asset.findall('mesh')
    }

    for name, path in mesh_file_map.items():
        if '_collision_' in name:
            col_meshes.append(path)
        elif name.endswith('_visual') or vis_mesh is None:
            vis_mesh = path

    col_meshes.sort()
    if vis_mesh is None:
        raise ValueError(f'No visual mesh found in {xml_path}')
    if not col_meshes:
        col_meshes = [vis_mesh]

    return mass, ixx, iyy, izz, vis_mesh, col_meshes


class Archive2ObjectSet(ObjectSet):
    @dataclass
    class Config(ConfigBase):
        root_path: str = ''
        obj_list: str = ''
        num_points: int = 512
        table_height: float = 0.4
        num_poses: int = 256
        cache_dir: str = '/tmp/archive2_poses'

    def __init__(self, cfg: Config):
        self.cfg = cfg

        if not cfg.root_path or not cfg.obj_list:
            raise ValueError('root_path and obj_list must be set')

        with open(cfg.obj_list, 'r') as f:
            raw_keys = [line.strip() for line in f if line.strip()]
        # Use safe_key (/ → __) as the public key so it matches
        # the URDF filename stem used by tabletop_with_object_scene
        self.__key_map = {k.replace('/', '__'): k for k in raw_keys}
        self.__keys = list(self.__key_map.keys())

        self.__tmpdir = mkdtemp()
        os.makedirs(cfg.cache_dir, exist_ok=True)

        self.__mass = {}
        self.__radius = {}
        self.__volume = {}
        self.__cloud = {}
        self.__normal = {}
        self.__bbox = {}
        self.__aabb = {}
        self.__obb = {}
        self.__poses = {}
        self.__urdf = {}
        self.__num_hulls = {}

        for safe_key, key in tqdm(self.__key_map.items(), desc='archive2 objects'):
            obj_name = Path(key).name
            xml_path = os.path.join(cfg.root_path, key, f'{obj_name}.xml')
            mass, ixx, iyy, izz, vis_mesh, col_meshes = _parse_xml(xml_path)

            self.__mass[safe_key] = mass
            self.__num_hulls[safe_key] = len(col_meshes)

            mesh = trimesh.load(vis_mesh, force='mesh')
            self.__radius[safe_key] = float(
                0.5 * np.linalg.norm(mesh.vertices, axis=-1).max())
            self.__volume[safe_key] = float(mesh.volume)

            samples, face_idx = trimesh.sample.sample_surface(mesh, cfg.num_points)
            self.__cloud[safe_key] = samples.astype(np.float32)
            self.__normal[safe_key] = mesh.face_normals[face_idx].astype(np.float32)
            self.__aabb[safe_key] = mesh.bounds
            self.__bbox[safe_key] = trimesh.bounds.corners(mesh.bounds)
            obb = mesh.bounding_box_oriented
            self.__obb[safe_key] = (
                np.asarray(obb.transform, dtype=np.float32),
                np.asarray(obb.extents, dtype=np.float32))

            cache_path = os.path.join(cfg.cache_dir, f'{safe_key}.npy')
            if os.path.isfile(cache_path):
                poses = np.load(cache_path)
            else:
                poses = sample_stable_poses(
                    mesh.convex_hull, cfg.table_height, cfg.num_poses)
                np.save(cache_path, poses)
            self.__poses[safe_key] = poses.astype(np.float32)

            collision_blocks = ''.join(
                COLLISION_BLOCK.format(col_mesh=p) for p in col_meshes)
            urdf_content = URDF_HEADER.format(
                mass=mass, ixx=ixx, iyy=iyy, izz=izz,
                vis_mesh=vis_mesh,
                collision_blocks=collision_blocks)

            urdf_path = os.path.join(self.__tmpdir, f'{safe_key}.urdf')
            with open(urdf_path, 'w') as fp:
                fp.write(urdf_content)
            self.__urdf[safe_key] = urdf_path

    def keys(self):
        return self.__keys

    def label(self, key: str) -> str:
        orig = self.__key_map.get(key, key)
        return Path(orig).parent.name

    def urdf(self, key: str) -> str:
        return self.__urdf[key]

    def pose(self, key: str) -> np.ndarray:
        return self.__poses[key]

    def code(self, key: str):
        return None

    def cloud(self, key: str) -> np.ndarray:
        return self.__cloud[key]

    def normal(self, key: str) -> np.ndarray:
        return self.__normal[key]

    def bbox(self, key: str) -> np.ndarray:
        return self.__bbox[key]

    def aabb(self, key: str) -> np.ndarray:
        return self.__aabb[key]

    def obb(self, key: str) -> Tuple[np.ndarray, np.ndarray]:
        return self.__obb[key]

    def hull(self, key: str) -> trimesh.Trimesh:
        orig = self.__key_map.get(key, key)
        return trimesh.load(
            os.path.join(self.cfg.root_path, orig,
                         f'{Path(orig).name}.obj'), force='mesh')

    def mass(self, key: str) -> float:
        return self.__mass[key]

    def radius(self, key: str) -> float:
        return self.__radius[key]

    def volume(self, key: str) -> float:
        return self.__volume[key]

    def num_verts(self, key: str) -> float:
        return len(self.hull(key).vertices)

    def num_faces(self, key: str) -> float:
        return len(self.hull(key).faces)

    def num_hulls(self, key: str) -> float:
        return self.__num_hulls[key]
