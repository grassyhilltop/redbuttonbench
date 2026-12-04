# SO-101 robot description

`so101_new_calib.urdf`, `so101_new_calib_camera.urdf` (the same arm with a wrist camera and its mount) and the 15 STL
meshes they use, unchanged, from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) at commit
`141aea7bcac2744d92998e30268c413202a56f96`, folder `Simulation/SO101` (Apache-2.0, see `LICENSE`).
"New calibration": each joint's zero is the middle of its range. Used by `../../arm.js` to draw the arm in the
Fast Eyes world view.
