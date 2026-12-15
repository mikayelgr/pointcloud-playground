"""Constants the page thread needs without importing numpy / trimesh (those only load in the compute worker).
Mirrors shapes.GENERATORS, pointmae.SHAPENETPART, nets.FAMILIES / RUNNABLE: keep in sync when those change."""
# name -> (group, ModelNet40 label or None, ShapeNetPart category index or None)
SHAPES = {
    "chair": ("Furniture", "chair", 4),
    "table": ("Furniture", "table", 15),
    "sofa": ("Furniture", "sofa", None),
    "bed": ("Furniture", "bed", None),
    "bookshelf": ("Furniture", "bookshelf", None),
    "airplane": ("Vehicles", "airplane", 0),
    "car": ("Vehicles", "car", 3),
    "rocket": ("Vehicles", None, 13),
    "lamp": ("Household", "lamp", 8),
    "mug": ("Household", "cup", 11),
    "bottle": ("Household", "bottle", None),
    "bowl": ("Household", "bowl", None),
    "plant": ("Household", "plant", None),
    "guitar": ("Objects", "guitar", 6),
    "laptop": ("Objects", "laptop", 9),
    "monitor": ("Objects", "monitor", None),
    "person": ("Objects", "person", None),
    "stairs": ("Architecture", "stairs", None),
    "tent": ("Architecture", "tent", None),
    "cone": ("Primitives", "cone", None),
    "sphere": ("Primitives", None, None),
    "cube": ("Primitives", None, None),
    "torus": ("Primitives", None, None),
    "capsule": ("Primitives", None, None),
}
SHAPE_ORDER = ['chair', 'table', 'sofa', 'bed', 'bookshelf', 'airplane', 'car', 'rocket', 'lamp', 'mug', 'bottle', 'bowl', 'plant', 'guitar', 'laptop', 'monitor', 'person', 'stairs', 'tent', 'cone', 'sphere', 'cube', 'torus', 'capsule']  # MicroPython dicts are unordered: tiles follow this list
SHAPENETPART = ['Airplane', 'Bag', 'Cap', 'Car', 'Chair', 'Earphone', 'Guitar', 'Knife', 'Lamp', 'Laptop', 'Motorbike', 'Mug', 'Pistol', 'Rocket', 'Skateboard', 'Table']
NET_ARCHS = ['pointnet', 'pointnet2', 'pointnet2-ssg', 'pointnet2-msg', 'dgcnn', 'pointmlp-base', 'pointmlp-elite', 'pct', 'pointnext-sm', 'pointnext-sm-c64', 'pointnext-sm-c160']  # architectures implemented in nets.py
PART_ARCHS = ["pointnet2-ssg", "pointnet2-msg", "dgcnn", "pointnext-sm", "pointnext-sm-c64", "pointnext-sm-c160"]
RUNNABLE = ({(a, "classification") for a in NET_ARCHS} | {(a, "part-segmentation") for a in PART_ARCHS}
            | {("point-mae-base", "classification"), ("act", "classification"), ("pcp-mae", "classification"),
               ("point-bert-base", "classification"), ("point-mae-base", "pretraining"), ("point-mae-base", "part-segmentation")})
FILE_TYPES = {"ply", "obj", "stl", "off", "glb", "gltf", "npy", "npz", "xyz", "txt", "csv", "pts", "pcd"}
