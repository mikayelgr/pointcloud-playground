# Point Cloud Playground

Browser-based inference for pretrained point-cloud networks. Classification, masked reconstruction and part segmentation run client-side: each network's forward pass is re-implemented in numpy, executed in WebAssembly through Pyodide, and loads the original [torch-pointcloud](https://huggingface.co/torch-pointcloud) `safetensors` checkpoints. There is no backend, and input files are never uploaded.

Live: <https://pointcloud-playground.vercel.app> · License: [Apache-2.0](LICENSE)

<img src="docs/media/hero.gif" width="100%" alt="Five objects, each point coloured by the part predicted by the pretrained DGCNN ShapeNetPart checkpoint">

*Part labels predicted by the DGCNN ShapeNetPart checkpoint, using the same numpy code the site runs.*

## Contents

- [Tasks](#tasks)
- [Models](#models)
- [Input formats](#input-formats)
- [Running locally](#running-locally)
- [Deployment](#deployment)
- [Architecture](#architecture)
- [Using an exported segmenter](#using-an-exported-segmenter)
- [Limitations](#limitations)
- [Credits](#credits)

## Tasks

| Tab | Route | Description |
|---|---|---|
| Recognize | `#/recognize` | Classification into ModelNet40 (40 classes) or ScanObjectNN (15 classes). For max-pool networks such as PointNet, the critical-point set that determines the prediction is highlighted. |
| Complete | `#/complete` | Point-MAE masks up to 90% of the patches (random, one contiguous block, or a planar cut) and reconstructs them. The Chamfer error is reported next to a baseline that places each hidden point at its patch centre. |
| Segment | `#/segment` | Per-point part labels for the 16 ShapeNetPart categories, or with a user-trained segmenter. Gallery mode processes a directory in bulk (see below). |
| Train | `#/train` | Paint part labels on your own objects and fit a segmentation head on frozen Point-MAE features in the browser. The result can be applied to new objects and exported as a `.pkl`. |
| Models | `#/models` | All 274 torch-pointcloud checkpoints, filterable by family, task and dataset. Any checkpoint can be cached in browser storage. |
| Weights | `#/weights` | Every tensor of a loaded checkpoint: name, shape, dtype and parameter count. |
| Credits | `#/credits` | Papers, datasets, software and services used, with licenses. |

Each tab has its own route, so browser history, reloads and bookmarks work.

**Masked reconstruction example.** `point-mae-base.pretrain` with 44 of 64 patches hidden:

<img src="docs/media/complete.gif" width="100%" alt="Point-MAE with 44 of 64 patches hidden: the full object, the visible input, and the reconstruction">

| Object | Point-MAE (Chamfer ×10³) | Baseline (Chamfer ×10³) |
|---|---|---|
| Chair | 1.31 | 15.7 |
| Airplane | 1.15 | 12.9 |

**Batch segmentation.** Gallery mode shows the loaded files (or one folder) as thumbnails, optionally grouped by folder. Object type and up axis can be set for a selection or for all visible items. *Download results* writes a `.zip` containing:

- `labels/`: one labeled `.ply` per object, keeping the input folder structure
- `renders/`: one coloured `.png` per object in a flat folder; name collisions are prefixed with the distinguishing folder (e.g. `a1b2_model_normalized.png`)
- `summary.csv`: per-file results and the matching render
- `parts.json`: part names and colours

**Custom segmenter.** The Point-MAE encoder stays frozen. Each point is described by its patch features from encoder layers 3, 7 and 11 (1,155 values per point), and a scikit-learn `MLPClassifier` is trained on the painted points. On procedural chairs (back, seat, leg, arm), training on 5 painted objects gave 97% point accuracy on an unseen chair.

## Models

15 networks run in the page, as 42 of the 274 checkpoints (several networks are available trained on more than one dataset). They cover ten families: PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt, Point-MAE, ACT, PCP-MAE and Point-BERT. Each port is checked against the original checkpoint. The remaining checkpoints, mostly indoor and outdoor scene models, can be browsed and cached but are not ported yet; see [PLAN.md](PLAN.md).

## Input formats

`.obj .ply .stl .off .glb .gltf .xyz .npy .npz .pcd .txt .csv .pts`

Files or whole folders (including sub-folders) can be dropped anywhere on the page, or added with *Add 3D files* / *Add a folder*. There is no size limit. Within a folder, non-geometry files (materials, textures) are skipped and duplicates are ignored. Folder names such as `chair`, or ShapeNet synset ids such as `03001627`, set the part category. Each file is stored under its own random id, so two files may share a name. Removing a file also removes its painted labels.

## Running locally

Requires Node.js 20 or newer.

```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # type-check, then build the static site into dist/
npm run preview    # serve dist/
```

At runtime, Pyodide is loaded from jsDelivr and trimesh from PyPI; Plotly is bundled and loaded on first use. Approximate first-use downloads, all cached by the browser afterwards:

| Component | Size |
|---|---|
| Pyodide, numpy, trimesh | ~40 MB |
| Each model checkpoint | 3–118 MB |
| scikit-learn (Train tab only) | ~30 MB |

## Deployment

`npm run build` produces a static site in `dist/`, which can be served from any static host (Vercel, GitHub Pages, Netlify, S3). On Vercel, importing the repository is enough: it detects Vite and uses `dist` as the output directory. No special headers are required; the app does not use `SharedArrayBuffer`.

Page views are counted with [Vercel Web Analytics](https://vercel.com/docs/analytics) when it is enabled for the project. On other hosts the `/_vercel/insights/script.js` tag in `index.html` does nothing.

## Architecture

<img src="docs/media/architecture.svg" width="100%" alt="Architecture: the React main thread sends run_op calls to a Pyodide compute worker running numpy ports of the networks; helper and thumbnail workers share bulk jobs; weights and files live in Cache Storage, downloaded once from Hugging Face">

- **UI.** React + TypeScript ([src/](src)), built with Vite. A small global store ([src/core/store.ts](src/core/store.ts)) holds application state; the async logic in [src/core/](src/core) updates it.
- **Compute.** All model code runs in a Pyodide Web Worker ([src/core/py.worker.ts](src/core/py.worker.ts), loading [py/worker.py](py/worker.py)) with numpy, trimesh and scikit-learn, so the main thread never blocks. The UI calls a single entry point, `run_op(op, args)`, which returns a JSON summary and Plotly traces.
- **Networks.** [py/nets.py](py/nets.py) and [py/pointmae.py](py/pointmae.py) re-implement the forward passes and read the `safetensors` weights directly.
- **Parallelism.** Pyodide's numpy is single-threaded, so bulk jobs are distributed. *Segment all* uses the main compute worker plus up to two helper workers (none on machines with fewer than 6 cores or low memory), started on demand and each loading the model from browser storage. Helpers pass results to the exporting worker through Cache Storage. Gallery thumbnails and import validation run on one or two separate workers ([py/thumbs.py](py/thumbs.py)), which pause during bulk segmentation.
- **Rendering.** Worker results are applied at most once per frame, and gallery cards re-render only when their own data changes. Every tab stays mounted while hidden, so switching tabs does not re-create 3D views.
- **Storage.** Model weights, imported files and trained segmenters are kept in Cache Storage; settings and painted labels in localStorage. Nothing is written elsewhere.
- **Segmenter training.** [py/segtrain.py](py/segtrain.py).

## Using an exported segmenter

*Download segmenter* in the Train tab saves a pickle containing:

- `scaler` and `clf`: the scikit-learn scaler and `MLPClassifier`
- `sklearn_version`: the scikit-learn version used (install the same one to load it)
- `parts`: part names and colours
- `encoder`: the Point-MAE checkpoint id
- `features`: a description of how per-point features are computed

Loading requires scikit-learn; computing features requires the Point-MAE encoder (see [py/segtrain.py](py/segtrain.py)).

```python
import pickle

seg = pickle.load(open("segmenter-back-seat-leg-arm.pkl", "rb"))
print(seg["parts"], seg["encoder"], seg["features"]["about"])
labels = seg["clf"].predict(seg["scaler"].transform(features))  # features: [N, 1155]
```

## Limitations

- Pretrained part segmentation covers only the 16 ShapeNetPart categories, the only part dataset the published checkpoints were trained on. The Train tab can be used for other objects.
- Objects are segmented at 2,048 points, so fine surface detail is lost.
- A trained segmenter generalises only to objects similar in shape and orientation to the ones it was trained on.

## Credits

The full list, with paper links and licenses, is on the site's Credits page (`#/credits`).

- **Checkpoints:** [torch-pointcloud](https://huggingface.co/torch-pointcloud), converted from the original authors' releases. Each model card links the paper and original code.
- **Architectures:** PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt, Point-BERT, Point-MAE, ACT, PCP-MAE.
- **Datasets:** ModelNet40, ScanObjectNN, ShapeNet / ShapeNetPart. The Stanford bunny is from the Stanford 3D Scanning Repository via [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models).
- **Software:** [React](https://react.dev) (MIT), [Vite](https://vite.dev) (MIT), [TypeScript](https://www.typescriptlang.org) (Apache-2.0), [Pyodide](https://pyodide.org) (MPL-2.0), [NumPy](https://numpy.org) (BSD-3), [scikit-learn](https://scikit-learn.org) (BSD-3), [trimesh](https://trimesh.org) (MIT), [safetensors](https://github.com/huggingface/safetensors) (Apache-2.0), [Plotly.js](https://plotly.com/javascript/) (MIT). Pyodide is served by [jsDelivr](https://www.jsdelivr.com), trimesh by [PyPI](https://pypi.org), and checkpoints are hosted by [Hugging Face](https://huggingface.co).

README figures are rendered from the project's own numpy ports running the torch-pointcloud checkpoints on the built-in procedural shapes.

## License

Apache-2.0; see [LICENSE](LICENSE). Pretrained checkpoints, datasets and libraries keep their own licenses, listed on the Credits page.
