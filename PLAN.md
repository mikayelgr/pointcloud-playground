# Point Cloud Transformer Playground — status & roadmap

Run: `npm install && npm run dev` (Vite, http://localhost:5173); `npm run build` makes the static site in `dist/`.
Stack: React 19 + TypeScript + Vite for the UI (`src/`); Pyodide 314.0.3 (numpy, safetensors, trimesh from PyPI) in Web Workers for all compute (`py/`). Plotly is bundled and lazy-loaded.

**Threads.** The page runs the React UI: tabs, downloads with progress, Cache Storage, localStorage. It never runs Python. All computation runs in `py/worker.py` inside a Pyodide Web Worker booted by `src/core/py.worker.ts` (the Python sources are bundled as `?raw` text and written into Pyodide's file system). That covers the models (nets.py, pointmae.py), shapes and file parsing (shapes.py, trimesh) and the Plotly traces. The page calls `run_op(op, json)` and gets back `{meta: JSON, fig: traces}`. The worker reads weights and user files straight from Cache Storage. Gallery previews come from 1–3 extra workers running `py/thumbs.py`.
`src/data/` mirrors the constants the page needs from shapes / pointmae / nets (keep in sync).
CSS gotcha: the body state class is `working`; `.busy` is the stage chip and would also match `<body class="busy">`. That hid the whole page on every run: the "flash".

**Train tab: your own part segmenter.** Users paint their own parts (up to 8) on their files: a click brush in 3D, or a lasso on a 2D projection of the points facing the camera (z-buffer in `op_project`). Each object is labeled on a fixed set of 2048 points (normalize + deterministic FPS, `segtrain.view_points`). Labels are kept in localStorage, one compact string per file (`pcp-seglab:<name>`). Training (`py/segtrain.py`, in the worker):
- frozen Point-MAE pretrain encoder (128 patches × 32 points), tokens of layers 3/7/11, 3-NN interpolated to points, plus xyz: 1155 features per point
- scikit-learn `StandardScaler` + `MLPClassifier(256)`, trained one epoch at a time so the page shows progress, with early stopping on held-out objects
- the head is pickled into Cache Storage; scikit-learn is lazy-loaded via micropip on first use (about 30 MB, then cached)
- predictions are smoothed over 8 nearest neighbours

Pre-paint uses the current head to label the unpainted points of a new object. The Segment tab gets "★ My segmenter".
Measured on procedural chairs (back/seat/leg/arm, labels known): trained on 5 objects, 96.8% on a held-out object and 97.0% on an unseen one. About 3 s per object for features, 2–4 s per epoch, about 50 s for the whole run in Firefox.
Limits: 2048 points per object (fine carving detail is coarse at that density); a head only knows the orientation and kind of objects it was painted on.
Weights: fetched by the browser from huggingface.co/torch-pointcloud and kept in the browser (Cache Storage). Nothing is stored on disk by hand.

## MVP (this version)
- Model hub: all 274 torch-pointcloud models listed live from the HF API; search/filter; download into browser storage; remove.
- Runs in browser (42 of 274 checkpoints):
  - `py/pointmae.py`: Point-MAE (pretrain, ModelNet40 1k/8k, ScanObjectNN x3, ShapeNetPart), ACT, PCP-MAE, Point-BERT.
  - `py/nets.py`: PointNet, PointNet++ (SSG/MSG, cls + ShapeNetPart), DGCNN (cls 1k/2k + ShapeNetPart), PointMLP (base/elite),
    PCT, PointNeXt (cls + ShapeNetPart). Classifiers with a max-pool show "critical points".
- Classify, masked reconstruction (random / block / cut-top), part segmentation, weights inspector.
- Inputs: 24 procedural shapes (trimesh), file upload (ply/obj/stl/off/glb/npy/xyz/pcd), Stanford bunny from GitHub.
- Verified in Node+Pyodide: every ported family classifies 8-9/10 procedural shapes correctly; part labels land on the
  right geometry (legs low, back high, lamp base/shade). The UI was driven end to end with a stub DOM. NOT yet verified: a real browser.
- Fixed: part segmentation concatenated [skip, interp] instead of torch-pointcloud's [interp, skip] (labels were garbage).

## Why not "all 274 run"
torch-pointcloud needs PyTorch, which has no WebAssembly build. Each architecture's forward pass must be ported to numpy.
~120 distinct architectures; detection/LiDAR/registration models additionally need sparse-conv and CUDA-only ops.

## Next steps (in order)
1. Verify the page in a browser; fix UI bugs.  2. Attention-map viewer, patch grouping view, feature PCA colouring.
3. ~~PointNet, PointNet++, DGCNN, PointMLP, PCT, PointNeXt~~ (done). Remaining object-level: CurveNet, PointConv, PVCNN.
4. Port transformer families: PointGPT (s/b/l), Point-M2AE, ReCon, Point-Mamba, OctFormer, PTv3.
5. Robustness lab (noise / dropout / rotation sweeps), model-vs-model comparison, embedding explorer, few-shot probe.
6. Optional: WebGPU/onnx acceleration for the 8k-point models (CPU numpy: ~1.5 s per 1k-point pass).
