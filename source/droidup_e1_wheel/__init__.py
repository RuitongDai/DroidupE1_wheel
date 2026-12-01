# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""DroidUp E1 Wheel tasks for Isaac Lab."""

from isaaclab.utils.version import standalone_importers_available

# Register the standalone importer's USD schemas before creating a stage.
if standalone_importers_available():
    import isaacsim.asset.importer.urdf  # noqa: F401
