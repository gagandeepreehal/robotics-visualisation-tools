import importlib
import pkgutil
import subprocess
import sys

import numpy as np


def test_schema_modules_and_pose_roundtrip():
    import schemas
    from schemas.Pose_pb2 import Pose
    for module in pkgutil.iter_modules(schemas.__path__):
        if module.name.endswith('_pb2'):
            importlib.import_module('schemas.' + module.name)
    pose = Pose()
    pose.lat_lon_ht.latitude_deg = 12.34
    assert Pose.FromString(pose.SerializeToString()).lat_lon_ht.latitude_deg == 12.34


def test_cache_unwritable_path(monkeypatch, tmp_path):
    from robotics_visualisation.cache import load_array, save_array
    blocked = tmp_path / 'file'
    blocked.write_text('not a directory')
    monkeypatch.setenv('ROBOTICS_VISUALISATION_CACHE_DIR', str(blocked / 'cache'))
    assert load_array('test') is None
    save_array('test', np.ones((2, 2)))


def test_cache_roundtrip_and_corruption(monkeypatch, tmp_path):
    from robotics_visualisation.cache import load_array, save_array
    monkeypatch.setenv('ROBOTICS_VISUALISATION_CACHE_DIR', str(tmp_path))
    expected = np.arange(12).reshape(3, 4)
    save_array('test', expected)
    np.testing.assert_array_equal(load_array('test'), expected)
    (tmp_path / 'test.npy').write_bytes(b'broken')
    assert load_array('test') is None


def test_headless_demo(tmp_path):
    import cv2
    output = tmp_path / 'demo.png'
    subprocess.run([sys.executable, '-m', 'robotics_visualisation', '--output', str(output)], check=True)
    frame = cv2.imread(str(output))
    assert frame is not None and frame.max() > frame.min()
