# Model weights (not committed)

Put `TrackNet_best.pt` here. It comes from the TrackNetV3 release
(https://github.com/qaz812345/TrackNetV3, MIT license — see the README there for the
download link), or copy it from the research folder:

```bash
cp ../badminton-test/TrackNetV3/ckpts/TrackNet_best.pt worker/ckpts/
```

InpaintNet is not used (it is broken in the fast `nonoverlap` mode we run).

For automatic scoring, also put the RTMO-s pose model here
(`rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx`, OpenMMLab, Apache-2.0;
the file Good-Badminton's v0.1.0 release ships, https://github.com/yo-WASSUP/Good-Badminton):

```bash
cp ../badminton-test/TrackNetV3/third_party/Good-Badminton/weights/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx worker/ckpts/
```

Without it the worker still runs; score evidence jobs fail with "pose model missing".
