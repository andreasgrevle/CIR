import os
import sys

# Let pytest import greet_bot.core straight from the source tree, without a colcon build.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
