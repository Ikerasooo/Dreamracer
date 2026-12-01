# Local modifications to the vendored DreamerV3

Upstream: https://github.com/danijar/dreamerv3 (MIT, © 2024 Danijar Hafner),
snapshot vendored in December 2025. Three changes were made:

1. `dreamerv3/agent.py`: `mets.update(mets)` corrected to `metrics.update(mets)`.
2. `embodied/core/driver.py`: query `obs_space` from the environment in both the
   parallel and the local branch (lines marked `# NEW`).
3. `embodied/core/selectors.py`: `Mixture.__len__` added (marked `# <-- ADD THIS`),
   returning the length of the first selector; required by the recency-weighted
   replay mixture.

All other files are unmodified. `COLCON_IGNORE` keeps colcon from treating this
directory as a ROS package.
