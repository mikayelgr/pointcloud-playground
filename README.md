# Point Cloud Playground

Pretrained 3D point-cloud networks running entirely in the browser, written in Python. You can recognize objects, rebuild hidden parts of a shape with Point-MAE, split objects into parts, and train your own part segmenter on your own 3D files. Nothing is uploaded and there is no server. The page is static files, and the Python runs in your browser through [PyScript](https://pyscript.net) and [Pyodide](https://pyodide.org).

The models are the pretrained checkpoints published by [torch-pointcloud](https://huggingface.co/torch-pointcloud) on Hugging Face. The browser downloads them once and keeps them in its own storage.

## What it does

| Tab | What happens |
|---|---|
| **Recognize** | Classifies an object into one of 40 ModelNet40 categories (or 15 ScanObjectNN ones). For max-pool networks it highlights the "critical points" that decide the answer. |
| **Complete** | Point-MAE hides up to 90% of an object's patches (at random, as one block, or by cutting off the top) and rebuilds them. The page reports the reconstruction error next to a naive baseline. |
| **Segment** | Labels every point with a part (wing, tail, seat, leg…) using the ShapeNetPart models, or with your own trained segmenter. |
| **Train** | Paint your own parts on your own objects, train a segmenter on frozen Point-MAE features in the browser, then let it pre-paint new objects. Download the trained segmenter as a `.pkl` file. |
| **Models** | All 274 torch-pointcloud checkpoints, with filters. Each one can be saved into browser storage. |
| **Weights** | Every tensor of a loaded checkpoint: name, shape, type and parameter count. |
| **Credits** | The papers, datasets, software and services this is built on, with licenses. |

Each tab has its own address (`#/recognize`, `#/complete`, `#/segment`, `#/train`, `#/models`, `#/weights`, `#/credits`), so back/forward, reload and bookmarks work.

You can drag your own files (`.obj .ply .stl .off .glb .gltf .xyz .npy .npz .pcd .txt .csv .pts`) anywhere onto the page. They stay in your browser, each under its own random id (two files may share a name), and can be removed from any tab, including the Train tab's object list. Removing a file also removes the paint on it.

42 of the 274 checkpoints run in the page. That covers ten families: PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt, Point-MAE, ACT, PCP-MAE and Point-BERT. Each forward pass is a numpy port, checked against the original checkpoints. The rest, mostly indoor and outdoor scene models, can be browsed and saved but are not ported yet. See [PLAN.md](PLAN.md).

## Run it locally

There is no build step and nothing to install: PyScript, Pyodide and Plotly load from the jsdelivr CDN. The page has to be served over HTTP; opening `index.html` as a `file://` URL will not work, because PyScript and Cache Storage need a real origin.

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

The first visit downloads the Python runtime (Pyodide, numpy, trimesh: about 40 MB). Each model is downloaded the first time you use it (3–118 MB). Training a segmenter adds scikit-learn the first time (about 30 MB). The browser keeps all of these, so later visits start in about a second.

## Deploy

It is a static site with no build step. On Vercel, import the repository and keep the defaults: no framework, no build command, and the project root as the output directory. Any other static host works too (GitHub Pages, Netlify, an S3 bucket). No special headers are needed: the app does not rely on `SharedArrayBuffer`.

Page views are counted with [Vercel Web Analytics](https://vercel.com/docs/analytics): enable **Analytics** in the Vercel project, and the script tag in `index.html` (`/_vercel/insights/script.js`) starts reporting after the next deploy. On any other host that path doesn't exist, so the tag does nothing.

## How it works

- **Two Python runtimes.** The UI runs on the page thread in MicroPython ([py/main.py](py/main.py)), which starts in a fraction of a second. Everything heavy runs in a Pyodide Web Worker ([py/worker.py](py/worker.py)) with numpy, trimesh and scikit-learn, so the page never freezes while a model runs. The page calls a single worker function, `run_op(op, args)`, and gets back a small JSON summary plus Plotly traces.
- **Models in numpy.** [py/nets.py](py/nets.py) and [py/pointmae.py](py/pointmae.py) re-implement the forward passes and load the `safetensors` weights directly.
- **Storage.** Model weights, your files and your trained segmenter live in the browser's Cache Storage; settings and painted labels live in localStorage. Nothing is written anywhere else.
- **Your own segmenter** ([py/segtrain.py](py/segtrain.py)). The pretrained Point-MAE encoder stays frozen. Each point is described by its patch features from encoder layers 3, 7 and 11, and a small scikit-learn MLP learns your parts from the points you painted. In a test on procedural chairs (back, seat, leg, arm), training on 5 painted objects gave 97% correct labels on an unseen chair.

## Project layout

```
index.html          page structure (HTML only)
favicon.svg         the logo
css/style.css       all styling
main.toml           MicroPython config for the page thread
py/main.py          UI: tabs, controls, downloads, storage, painting  (MicroPython)
py/worker.py        compute worker: runs models, reads files, trains   (Pyodide)
py/nets.py          PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt in numpy
py/pointmae.py      Point-MAE / ACT / PCP-MAE / Point-BERT in numpy
py/segtrain.py      custom part segmenter: frozen Point-MAE features + scikit-learn head
py/shapes.py        procedural example shapes and 3D file import (trimesh)
py/meta.py          size and score of each runnable checkpoint
py/uidata.py        constants the page thread needs without importing numpy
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
- Software: [PyScript](https://github.com/pyscript/pyscript) (Apache-2.0), [MicroPython](https://micropython.org) (MIT), [Pyodide](https://pyodide.org) (MPL-2.0), [NumPy](https://numpy.org) (BSD-3), [scikit-learn](https://scikit-learn.org) (BSD-3), [trimesh](https://trimesh.org) (MIT), [safetensors](https://github.com/huggingface/safetensors) (Apache-2.0), [Plotly.js](https://plotly.com/javascript/) (MIT). Served by [jsDelivr](https://www.jsdelivr.com); checkpoints hosted by [Hugging Face](https://huggingface.co).

## License

Apache-2.0, see [LICENSE](LICENSE). The pretrained checkpoints, datasets and libraries keep their own licenses (listed on the Credits page).
