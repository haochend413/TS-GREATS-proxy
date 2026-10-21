#!/usr/bin/env python3
"""Run the mmd_proxy experiment CLI from the TSF-DS-Proxy project root.

Config and tool paths in this project are written relative to mmd_proxy/.
Changing into that directory also makes commands behave consistently when the
launcher is invoked from another working directory.
"""

import os
import runpy


ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.join(ROOT, 'mmd_proxy')
os.chdir(PROJECT)
runpy.run_path(os.path.join(PROJECT, 'run.py'), run_name='__main__')
