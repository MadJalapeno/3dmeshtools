"""
Shared test settings.

MESHTOOLS_NO_RENDER=1 skips the steps that draw 3D pictures with VTK (report views,
view_mesh, section-set previews). For test machines with no graphics, such as GitHub's
Windows runners, where off-screen OpenGL isn't available. Real PCs draw them fine.
"""

import os

import pytest

CAN_RENDER = os.environ.get("MESHTOOLS_NO_RENDER") != "1"


def pytest_collection_modifyitems(config, items):
    if CAN_RENDER:
        return
    skip = pytest.mark.skip(reason="no OpenGL here (MESHTOOLS_NO_RENDER=1)")
    for item in items:
        if "render" in item.keywords:
            item.add_marker(skip)
