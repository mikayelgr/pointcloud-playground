// Download size (MB) and reported test metrics of the checkpoints that run in the browser (from their config.json /
// safetensors header on huggingface.co/torch-pointcloud). Labels the model pickers without extra requests.
export interface CheckpointMeta { mb: number; metrics: { OA?: number; mAcc?: number; ins_mIoU?: number; cls_mIoU?: number } }
export const META: Record<string, CheckpointMeta> = {
 "act.modelnet40.runpei-dong": {
  "mb": 88.4,
  "metrics": {
   "OA": 93.11,
   "mAcc": 89.74
  }
 },
 "act.scanobjectnn-hardest.runpei-dong": {
  "mb": 88.4,
  "metrics": {
   "OA": 88.27,
   "mAcc": 86.63
  }
 },
 "act.scanobjectnn-objbg.runpei-dong": {
  "mb": 88.4,
  "metrics": {
   "OA": 93.29,
   "mAcc": 91.48
  }
 },
 "act.scanobjectnn-objonly.runpei-dong": {
  "mb": 88.4,
  "metrics": {
   "OA": 91.22,
   "mAcc": 90.26
  }
 },
 "dgcnn.modelnet40-1024.an-tao": {
  "mb": 7.3,
  "metrics": {
   "OA": 93.27,
   "mAcc": 90.89
  }
 },
 "dgcnn.modelnet40-2048.an-tao": {
  "mb": 7.3,
  "metrics": {
   "OA": 93.6,
   "mAcc": 91.18
  }
 },
 "dgcnn.shapenetpart.an-tao": {
  "mb": 5.9,
  "metrics": {
   "ins_mIoU": 85.34,
   "cls_mIoU": 81.0
  }
 },
 "pcp-mae.modelnet40.xiangdong-zhang": {
  "mb": 89.4,
  "metrics": {
   "OA": 93.52,
   "mAcc": 90.5
  }
 },
 "pcp-mae.pretrain.xiangdong-zhang": {
  "mb": 118.0,
  "metrics": {}
 },
 "pcp-mae.scanobjectnn-hardest.xiangdong-zhang": {
  "mb": 89.4,
  "metrics": {
   "OA": 90.28,
   "mAcc": 89.42
  }
 },
 "pcp-mae.scanobjectnn-objbg.xiangdong-zhang": {
  "mb": 89.4,
  "metrics": {
   "OA": 95.52,
   "mAcc": 94.82
  }
 },
 "pcp-mae.scanobjectnn-objonly.xiangdong-zhang": {
  "mb": 89.4,
  "metrics": {
   "OA": 94.32,
   "mAcc": 94.06
  }
 },
 "pct.modelnet40.strawberry-eat-mango": {
  "mb": 11.5,
  "metrics": {
   "OA": 93.27,
   "mAcc": 89.99
  }
 },
 "point-bert-base.modelnet40-4k.xumin-yu": {
  "mb": 88.3,
  "metrics": {
   "OA": 92.99,
   "mAcc": 89.69
  }
 },
 "point-bert-base.modelnet40-8k.xumin-yu": {
  "mb": 88.3,
  "metrics": {
   "OA": 93.07,
   "mAcc": 89.92
  }
 },
 "point-bert-base.modelnet40.xumin-yu": {
  "mb": 88.3,
  "metrics": {
   "OA": 92.63,
   "mAcc": 89.56
  }
 },
 "point-bert-base.scanobjectnn-hardest.xumin-yu": {
  "mb": 88.3,
  "metrics": {
   "OA": 83.07,
   "mAcc": 79.33
  }
 },
 "point-bert-base.scanobjectnn-objbg.xumin-yu": {
  "mb": 88.3,
  "metrics": {
   "OA": 87.44,
   "mAcc": 84.01
  }
 },
 "point-bert-base.scanobjectnn-objonly.xumin-yu": {
  "mb": 88.3,
  "metrics": {
   "OA": 88.12,
   "mAcc": 85.93
  }
 },
 "point-mae-base.modelnet40-8k.yatian-pang": {
  "mb": 88.4,
  "metrics": {
   "OA": 93.35,
   "mAcc": 90.54
  }
 },
 "point-mae-base.modelnet40.yatian-pang": {
  "mb": 88.4,
  "metrics": {
   "OA": 92.83,
   "mAcc": 90.07
  }
 },
 "point-mae-base.pretrain.yatian-pang": {
  "mb": 116.0,
  "metrics": {}
 },
 "point-mae-base.scanobjectnn-hardest.yatian-pang": {
  "mb": 88.4,
  "metrics": {
   "OA": 85.05,
   "mAcc": 82.97
  }
 },
 "point-mae-base.scanobjectnn-objbg.yatian-pang": {
  "mb": 88.4,
  "metrics": {
   "OA": 90.19,
   "mAcc": 87.92
  }
 },
 "point-mae-base.scanobjectnn-objonly.yatian-pang": {
  "mb": 88.4,
  "metrics": {
   "OA": 88.3,
   "mAcc": 87.09
  }
 },
 "point-mae-base.shapenetpart.yatian-pang": {
  "mb": 108.3,
  "metrics": {
   "ins_mIoU": 86.2,
   "cls_mIoU": 84.22
  }
 },
 "pointmlp-base.modelnet40.xu-ma": {
  "mb": 53.1,
  "metrics": {
   "OA": 93.88,
   "mAcc": 90.51
  }
 },
 "pointmlp-base.scanobjectnn-hardest.xu-ma": {
  "mb": 53.1,
  "metrics": {
   "OA": 85.81,
   "mAcc": 84.29
  }
 },
 "pointmlp-elite.modelnet40.xu-ma": {
  "mb": 2.9,
  "metrics": {
   "OA": 92.79,
   "mAcc": 89.36
  }
 },
 "pointmlp-elite.scanobjectnn-hardest.xu-ma": {
  "mb": 2.9,
  "metrics": {
   "OA": 84.18,
   "mAcc": 81.77
  }
 },
 "pointnet.modelnet40.jiawei-ren": {
  "mb": 13.9,
  "metrics": {
   "OA": 90.68,
   "mAcc": 86.54
  }
 },
 "pointnet.scanobjectnn-hardest.openpoints": {
  "mb": 13.9,
  "metrics": {
   "OA": 75.16,
   "mAcc": 71.44
  }
 },
 "pointnet2-msg.modelnet40.xu-yan": {
  "mb": 7.0,
  "metrics": {
   "OA": 92.67,
   "mAcc": 90.6
  }
 },
 "pointnet2-msg.shapenetpart.mit-han-lab": {
  "mb": 7.1,
  "metrics": {
   "ins_mIoU": 85.24,
   "cls_mIoU": 82.84
  }
 },
 "pointnet2-ssg.modelnet40.xu-yan": {
  "mb": 5.9,
  "metrics": {
   "OA": 92.3,
   "mAcc": 88.23
  }
 },
 "pointnet2-ssg.shapenetpart.mit-han-lab": {
  "mb": 5.7,
  "metrics": {
   "ins_mIoU": 85.04,
   "cls_mIoU": 82.64
  }
 },
 "pointnet2.modelnet40.openpoints": {
  "mb": 5.9,
  "metrics": {
   "OA": 91.9,
   "mAcc": 88.88
  }
 },
 "pointnet2.scanobjectnn-hardest.openpoints": {
  "mb": 5.9,
  "metrics": {
   "OA": 86.16,
   "mAcc": 84.36
  }
 },
 "pointnext-sm-c160.shapenetpart.openpoints": {
  "mb": 90.2,
  "metrics": {
   "ins_mIoU": 87.12,
   "cls_mIoU": 85.27
  }
 },
 "pointnext-sm-c64.modelnet40.openpoints": {
  "mb": 18.2,
  "metrics": {
   "OA": 93.96,
   "mAcc": 91.14
  }
 },
 "pointnext-sm-c64.shapenetpart.openpoints": {
  "mb": 15.0,
  "metrics": {
   "ins_mIoU": 87.01,
   "cls_mIoU": 85.29
  }
 },
 "pointnext-sm.scanobjectnn-hardest.openpoints": {
  "mb": 5.5,
  "metrics": {
   "OA": 88.17,
   "mAcc": 86.8
  }
 },
 "pointnext-sm.shapenetpart.openpoints": {
  "mb": 4.0,
  "metrics": {
   "ins_mIoU": 86.9,
   "cls_mIoU": 84.51
  }
 }
};
