// Mirrors py/shapes.py GENERATORS, py/pointmae.py SHAPENETPART and the ported architectures: keep in sync.
export interface ShapeInfo { group: string; modelnet: string | null; snp: number | null }
export const SHAPES: Record<string, ShapeInfo> = {
 "chair": {
  "group": "Furniture",
  "modelnet": "chair",
  "snp": 4
 },
 "table": {
  "group": "Furniture",
  "modelnet": "table",
  "snp": 15
 },
 "sofa": {
  "group": "Furniture",
  "modelnet": "sofa",
  "snp": null
 },
 "bed": {
  "group": "Furniture",
  "modelnet": "bed",
  "snp": null
 },
 "bookshelf": {
  "group": "Furniture",
  "modelnet": "bookshelf",
  "snp": null
 },
 "airplane": {
  "group": "Vehicles",
  "modelnet": "airplane",
  "snp": 0
 },
 "car": {
  "group": "Vehicles",
  "modelnet": "car",
  "snp": 3
 },
 "rocket": {
  "group": "Vehicles",
  "modelnet": null,
  "snp": 13
 },
 "lamp": {
  "group": "Household",
  "modelnet": "lamp",
  "snp": 8
 },
 "mug": {
  "group": "Household",
  "modelnet": "cup",
  "snp": 11
 },
 "bottle": {
  "group": "Household",
  "modelnet": "bottle",
  "snp": null
 },
 "bowl": {
  "group": "Household",
  "modelnet": "bowl",
  "snp": null
 },
 "plant": {
  "group": "Household",
  "modelnet": "plant",
  "snp": null
 },
 "guitar": {
  "group": "Objects",
  "modelnet": "guitar",
  "snp": 6
 },
 "laptop": {
  "group": "Objects",
  "modelnet": "laptop",
  "snp": 9
 },
 "monitor": {
  "group": "Objects",
  "modelnet": "monitor",
  "snp": null
 },
 "person": {
  "group": "Objects",
  "modelnet": "person",
  "snp": null
 },
 "stairs": {
  "group": "Architecture",
  "modelnet": "stairs",
  "snp": null
 },
 "tent": {
  "group": "Architecture",
  "modelnet": "tent",
  "snp": null
 },
 "cone": {
  "group": "Primitives",
  "modelnet": "cone",
  "snp": null
 },
 "sphere": {
  "group": "Primitives",
  "modelnet": null,
  "snp": null
 },
 "cube": {
  "group": "Primitives",
  "modelnet": null,
  "snp": null
 },
 "torus": {
  "group": "Primitives",
  "modelnet": null,
  "snp": null
 },
 "capsule": {
  "group": "Primitives",
  "modelnet": null,
  "snp": null
 }
};
export const SHAPE_ORDER = ["chair", "table", "sofa", "bed", "bookshelf", "airplane", "car", "rocket", "lamp", "mug", "bottle", "bowl", "plant", "guitar", "laptop", "monitor", "person", "stairs", "tent", "cone", "sphere", "cube", "torus", "capsule"];
export const SHAPENETPART = ["Airplane", "Bag", "Cap", "Car", "Chair", "Earphone", "Guitar", "Knife", "Lamp", "Laptop", "Motorbike", "Mug", "Pistol", "Rocket", "Skateboard", "Table"];
export const NET_ARCHS = ["pointnet", "pointnet2", "pointnet2-ssg", "pointnet2-msg", "dgcnn", "pointmlp-base", "pointmlp-elite", "pct", "pointnext-sm", "pointnext-sm-c64", "pointnext-sm-c160"];
export const PART_ARCHS = ["pointnet2-ssg", "pointnet2-msg", "dgcnn", "pointnext-sm", "pointnext-sm-c64", "pointnext-sm-c160"];
export const RUNNABLE = new Set<string>([
  ...NET_ARCHS.map((a) => a + "|classification"), ...PART_ARCHS.map((a) => a + "|part-segmentation"),
  "point-mae-base|classification", "act|classification", "pcp-mae|classification", "point-bert-base|classification",
  "point-mae-base|pretraining", "point-mae-base|part-segmentation",
]);
export const FILE_TYPES = new Set(["csv", "glb", "gltf", "npy", "npz", "obj", "off", "pcd", "ply", "pts", "stl", "txt", "xyz"]);
