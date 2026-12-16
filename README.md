<div align="center">

<img src="public/favicon.svg" width="84" alt="Point Cloud Playground logo">

# Point Cloud Playground

### Real pretrained 3D neural networks running in your browser tab, with no server, no GPU and no upload.

[![Live demo](https://img.shields.io/badge/try_it_live-pointcloud--playground.vercel.app-4e9cf5?style=for-the-badge&labelColor=0d1014)](https://pointcloud-playground.vercel.app)
[![Checkpoints](https://img.shields.io/badge/checkpoints-274-f28b3c?style=for-the-badge&labelColor=0d1014)](https://huggingface.co/torch-pointcloud)
[![Backend](https://img.shields.io/badge/backend-none-3ccf7a?style=for-the-badge&labelColor=0d1014)](#how-it-works)

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
[![React 19](https://img.shields.io/badge/React-19-61dafb?style=flat-square&logo=react&logoColor=white)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178c6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![Vite](https://img.shields.io/badge/Vite-646cff?style=flat-square&logo=vite&logoColor=white)](https://vite.dev)
[![Pyodide](https://img.shields.io/badge/Pyodide-Python_in_WebAssembly-654ff0?style=flat-square&logo=webassembly&logoColor=white)](https://pyodide.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org)
[![Hugging Face](https://img.shields.io/badge/weights-torch--pointcloud-ffcc4d?style=flat-square)](https://huggingface.co/torch-pointcloud)
[![GitHub stars](https://img.shields.io/github/stars/mikayelgr/pointcloud-playground?style=flat-square&logo=github)](https://github.com/mikayelgr/pointcloud-playground/stargazers)

<br>

<img src="docs/media/hero.gif" width="100%" alt="Five objects spinning, each point coloured by the part a DGCNN network assigned it: lamp base, shade and tube; chair back, seat and legs; guitar head, neck and body; car roof, body and wheels; table top and leg">

<sub>Not a mock-up: every colour above is a part label predicted by the pretrained DGCNN ShapeNetPart checkpoint, running on the same numpy code the site runs.</sub>

**[Try it live →](https://pointcloud-playground.vercel.app)** &nbsp;·&nbsp; [What it does](#what-you-can-do) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Run locally](#run-it-locally)

</div>

---

Drop a `.obj`, `.ply`, `.stl` or `.glb` (or a whole folder of them) onto the page. Seconds later a pretrained **PointNet, DGCNN, Point-MAE** or one of 12 other networks tells you what it is, splits it into parts, or rebuilds the 70% of it that was hidden. Everything happens **inside your browser tab**: the models are written in Python, the Python runs in WebAssembly, and your files never leave your machine.

<table>
<tr>
<td align="center" width="25%"><h2>274</h2>pretrained checkpoints<br>browsable</td>
<td align="center" width="25%"><h2>42</h2>of them run<br>in your tab</td>
<td align="center" width="25%"><h2>10</h2>architecture families,<br>ported to numpy</td>
<td align="center" width="25%"><h2>0</h2>servers, uploads<br>or accounts</td>
</tr>
</table>

## What you can do

### Recognize: "what is this?"

Classify any object into the 40 ModelNet40 categories (or the 15 of ScanObjectNN). For max-pool networks like PointNet, the page also lights up the **critical points**: the few hundred points that actually decided the answer.

<img src="docs/media/recognize.png" width="100%" alt="PointNet classifying a chair (90.6%), airplane (90.0%), lamp (95.7%) and car (84.7%), each with its critical points highlighted and its top-3 guesses as bars">

### Complete: Point-MAE rebuilds what it can't see

Hide up to 90% of an object (random patches, one block, or cut off the top) and watch the self-supervised **Point-MAE** reconstruct the missing geometry from what's left. The page reports the reconstruction error next to a naive baseline, so you can see it is actually inferring shape, not guessing.

<img src="docs/media/complete.gif" width="100%" alt="Point-MAE with 44 of 64 patches hidden: the full chair and airplane, what the model sees, and the model's rebuilt points in orange">

<sub>Real output of the <code>point-mae-base.pretrain</code> checkpoint with 70% of patches hidden. Chamfer error ×10³: <b>1.31</b> on the chair and <b>1.15</b> on the airplane, against <b>15.7</b> and <b>12.9</b> for the baseline.</sub>

### Segment: every point gets a part

Wings, tails, legs, seats, shades, handles: label every point with the ShapeNetPart models. Switch to **Gallery** mode to segment a whole folder at once, spread over several workers, then download a `.zip` with labeled `.ply` files, renders, `summary.csv` and `parts.json`.

<img src="docs/media/segment.png" width="100%" alt="DGCNN part segmentation of a chair, lamp, guitar, car, table and mug, with a colour legend of parts under each">

### Train: teach it *your* parts

The pretrained models only know 16 categories. The Train tab removes that limit. Paint parts on a handful of your own objects and train a segmenter **in the browser** on frozen Point-MAE features, then let it pre-paint new objects. Export it as a `.pkl` for your own Python code.

<img src="docs/media/train.svg" width="100%" alt="Train tab pipeline: paint up to 8 parts, frozen Point-MAE encoder, 1,155 features per point, scikit-learn MLP head reaching 97% on an unseen chair">

### And more

<details>
<summary><b>Every tab, in detail</b></summary>


| Tab | What happens |
|---|---|
| **Recognize** | Classifies an object into one of 40 ModelNet40 categories (or 15 ScanObjectNN ones). For max-pool networks it highlights the "critical points" that decide the answer. |
| **Complete** | Point-MAE hides up to 90% of an object's patches (at random, as one block, or by cutting off the top) and rebuilds them. The page reports the reconstruction error next to a naive baseline. |
| **Segment** | Labels every point with a part (wing, tail, seat, leg…) using the ShapeNetPart models, or with your own trained segmenter. **Gallery** mode shows all your files (or one folder) as a grid of thumbnails, optionally grouped by folder, and segments them in bulk. **Batch settings** set the object type and up axis of the selected cards (or of all shown) at once. **Download results** saves a .zip with one labeled .ply per object under `labels/` (keeping your folder structure), every colored render (.png) side by side in one flat `renders/` folder (files with the same name get the folder that tells them apart in front, e.g. `a1b2_model_normalized.png`), `summary.csv` (which maps each file to its render) and `parts.json`. |
| **Train** | Paint your own parts on your own objects, train a segmenter on frozen Point-MAE features in the browser, then let it pre-paint new objects. Download the trained segmenter as a `.pkl` file. |
| **Models** | All 274 torch-pointcloud checkpoints, with filters. Each one can be saved into browser storage. |
| **Weights** | Every tensor of a loaded checkpoint: name, shape, type and parameter count. |
| **Credits** | The papers, datasets, software and services this is built on, with licenses. |

Each tab has its own address (`#/recognize`, `#/complete`, `#/segment`, `#/train`, `#/models`, `#/weights`, `#/credits`), so back/forward, reload and bookmarks work.

You can drag your own files (`.obj .ply .stl .off .glb .gltf .xyz .npy .npz .pcd .txt .csv .pts`), or whole folders with sub-folders, anywhere onto the page, or pick them with **Add 3D files** / **Add a folder**. There is no file size limit. Inside a folder, other files (materials, textures) are skipped, files already added are not added twice, and folder names like `chair` or ShapeNet ids like `03001627` set the part category. They stay in your browser, each under its own random id (two files may share a name), and can be removed from any tab, including the Train tab's object list. Removing a file also removes the paint on it.

15 networks run in the page, as 42 of the 274 checkpoints (several networks come trained on more than one dataset). They cover ten families: PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt, Point-MAE, ACT, PCP-MAE and Point-BERT. Each forward pass is a numpy port, checked against the original checkpoints. The rest, mostly indoor and outdoor scene models, can be browsed and saved but are not ported yet. See [PLAN.md](PLAN.md).


</details>

## Run it locally

Needs Node.js 20 or newer. The interface is React + TypeScript, built with [Vite](https://vite.dev).

```bash
npm install
npm run dev        # http://localhost:5173, reloads as you edit
npm run build      # type-checks, then builds the static site into dist/
npm run preview    # serves dist/ to try the production build
```

Pyodide comes from the jsDelivr CDN and trimesh from PyPI at runtime; Plotly is bundled and loaded on first use. The first visit downloads the Python runtime (Pyodide, numpy, trimesh: about 40 MB). Each model is downloaded the first time you use it (3–118 MB). Training a segmenter adds scikit-learn the first time (about 30 MB). The browser keeps all of these.

## Deploy

`npm run build` produces a static site in `dist/`. On Vercel, import the repository: it detects Vite and uses `npm run build` with `dist` as the output directory. Any other static host works too (GitHub Pages, Netlify, an S3 bucket). No special headers are needed: the app does not rely on `SharedArrayBuffer`.

Page views are counted with [Vercel Web Analytics](https://vercel.com/docs/analytics): enable **Analytics** in the Vercel project, and the script tag in `index.html` (`/_vercel/insights/script.js`) starts reporting after the next deploy. On any other host that path doesn't exist, so the tag does nothing.

## How it works

<img src="docs/media/architecture.svg" width="100%" alt="Architecture: a React main thread sends run_op calls to a Pyodide compute worker running numpy ports of the networks; helper and thumbnail workers share bulk jobs; weights and files live in Cache Storage, downloaded once from Hugging Face; there is no backend">


- **React UI, Python workers.** The interface is React + TypeScript ([src/](src)); a small global store ([src/core/store.ts](src/core/store.ts)) holds the state, and the async logic in [src/core/](src/core) updates it. Everything heavy runs in a Pyodide Web Worker ([src/core/py.worker.ts](src/core/py.worker.ts) loading [py/worker.py](py/worker.py)) with numpy, trimesh and scikit-learn, so the page never freezes while a model runs. The page calls one worker function, `run_op(op, args)`, and gets back a small JSON summary plus Plotly traces. Gallery thumbnails are drawn by 1–2 extra workers ([py/thumbs.py](py/thumbs.py)). Pyodide's numpy is single-threaded, so the slow jobs are spread over workers: **Segment all** runs on the compute worker plus up to 2 helper compute workers (none below 6 cores or on low-memory devices; started one after another, only when Segment all is pressed, each loading the model from browser storage; thumbnails pause meanwhile), one object per worker at a time, and helpers hand their results to the exporting worker through Cache Storage. Imported files are checked on the thumbnail workers side by side too. To keep the page smooth, worker results are applied to the page at most once per frame and gallery cards re-render only when their own data changes.
- **No flashes.** The page is dark from its first frame (inline style), the tab in the address is known before the first render, and every tab stays laid out while hidden, so switching tabs never remounts or re-lays out a 3D view.
- **Models in numpy.** [py/nets.py](py/nets.py) and [py/pointmae.py](py/pointmae.py) re-implement the forward passes and load the `safetensors` weights directly.
- **Storage.** Model weights, your files and your trained segmenter live in the browser's Cache Storage; settings and painted labels live in localStorage. Nothing is written anywhere else.
- **Your own segmenter** ([py/segtrain.py](py/segtrain.py)). The pretrained Point-MAE encoder stays frozen. Each point is described by its patch features from encoder layers 3, 7 and 11, and a small scikit-learn MLP learns your parts from the points you painted. In a test on procedural chairs (back, seat, leg, arm), training on 5 painted objects gave 97% correct labels on an unseen chair.

## Project layout

```
index.html                 entry page (Vite)
public/favicon.svg         the logo
src/main.tsx, App.tsx      React entry and the app shell: header, tabs, status bar, drop zone
src/components/            Home, Recognize / Complete / Segment, Gallery, Train, Models, Weights, Credits
src/core/store.ts          global state (useSyncExternalStore), status / progress / busy
src/core/engine.ts         the page's side of the Python workers
src/core/py.worker.ts      Web Worker: boots Pyodide, loads the Python sources below
src/core/catalog.ts        model list from Hugging Face, downloads, loading models
src/core/files.ts          your files: import (files, folders, drops), names, categories, removal
src/core/runner.ts         the three demos (one run at a time)
src/core/gallery.ts        gallery: bulk segmentation, parallel thumbnails, batch settings, export
src/core/train.ts          painting, training and pre-painting your own segmenter
src/core/art.ts            the home page's animated point clouds (procedural shapes, canvas renderer; no model)
src/data/                  checkpoint sizes / scores and shape constants
src/styles.css             all styling
py/worker.py               compute worker: runs models, reads files, trains
py/thumbs.py               thumbnail worker: a few run side by side to draw gallery previews
py/nets.py                 PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt in numpy
py/pointmae.py             Point-MAE / ACT / PCP-MAE / Point-BERT in numpy
py/segtrain.py             custom part segmenter: frozen Point-MAE features + scikit-learn head
py/gallery.py              gallery thumbnails (numpy-drawn PNGs) and the bulk-results .zip
py/shapes.py               procedural example shapes and 3D file import (trimesh)
PLAN.md             status, design notes and what is left to port
```

## Limitations

- Part segmentation with the pretrained models covers the 16 ShapeNetPart categories, because that is the only part dataset the published checkpoints were trained on. The Train tab removes that limit for your own objects.
- Objects are segmented on 2,048 points, so very fine surface detail is coarse.
- A trained segmenter only knows objects that look and are oriented like the ones you painted.

## Using a downloaded segmenter

The Train tab's **Download segmenter** button saves one pickle with the scikit-learn `scaler` and `clf` (an `MLPClassifier`), the scikit-learn version it was made with (`sklearn_version`; install the same one to load it), the part names and colours, the encoder checkpoint id, and a `features` entry describing exactly how per-point features are computed. Loading it needs scikit-learn; computing features needs the Point-MAE encoder (see [py/segtrain.py](py/segtrain.py)).

```python
import pickle
seg = pickle.load(open("segmenter-back-seat-leg-arm.pkl", "rb"))
print(seg["parts"], seg["encoder"], seg["features"]["about"])
labels = seg["clf"].predict(seg["scaler"].transform(features))  # features: [N, 1155]
```

## Credits

The full list, with paper links and licenses, is on the site's Credits page (`#/credits`).

- Checkpoints: [torch-pointcloud](https://huggingface.co/torch-pointcloud), converted from the original authors' releases (each model card links the paper and the original code).
- Architectures: PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt, Point-BERT, Point-MAE, ACT, PCP-MAE (papers linked on the Credits page).
- Datasets: ModelNet40, ScanObjectNN, ShapeNet / ShapeNetPart. The Stanford bunny comes from the Stanford 3D Scanning Repository via [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models).
- Software: [React](https://react.dev) (MIT), [Vite](https://vite.dev) (MIT), [TypeScript](https://www.typescriptlang.org) (Apache-2.0), [Pyodide](https://pyodide.org) (MPL-2.0), [NumPy](https://numpy.org) (BSD-3), [scikit-learn](https://scikit-learn.org) (BSD-3), [trimesh](https://trimesh.org) (MIT), [safetensors](https://github.com/huggingface/safetensors) (Apache-2.0), [Plotly.js](https://plotly.com/javascript/) (MIT). Pyodide served by [jsDelivr](https://www.jsdelivr.com), trimesh by [PyPI](https://pypi.org); checkpoints hosted by [Hugging Face](https://huggingface.co).

## License

Apache-2.0, see [LICENSE](LICENSE). The pretrained checkpoints, datasets and libraries keep their own licenses (listed on the Credits page).

---

<div align="center">

**If this made you go "wait, that runs in my browser?", consider leaving a star. It helps other people find it.**

<sub>README figures are rendered from real model outputs: the project's own numpy ports running the torch-pointcloud checkpoints on the built-in procedural shapes.</sub>

</div>
