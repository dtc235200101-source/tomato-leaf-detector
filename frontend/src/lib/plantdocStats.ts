/**
 * Số liệu THẬT của dataset 2.300 ảnh (PlantDoc + Zenodo/Roboflow) và lần chạy
 * yolo11s_coco_2300 — cũng là checkpoint web đang phục vụ.
 *
 * Nguồn từng con số (không có giá trị nào được nhập tay/ước lượng):
 * - Số ảnh / số box mỗi lớp: đếm trực tiếp từ `data/processed/tomato_yolo/labels/{train,val,test}/*.txt`
 *   (định dạng YOLO `<class_id> <cx> <cy> <w> <h>`), trùng khớp `/api/dataset/stats`.
 *   Hằng số ở đây là nguồn dự phòng khi API không đọc được đĩa (bản deploy không kèm
 *   `data/processed`), nếu không thì trang sẽ trộn số live với số cũ.
 * - Split tổng: train 1.966 ảnh / 3.552 box, val 265 / 674, test 69 / 192.
 * - Chỉ số val: `runs/yolo11s_coco_2300/results.csv`, epoch tốt nhất (9/10).
 * - Latency: `reports/latency_2300.json` — `tdet bench`, ONNX Runtime CPU, imgsz 320,
 *   warm-up 5, 30 lượt đo (P50 17.82 ms, P95 19.45 ms).
 * - Cấu hình huấn luyện: `runs/yolo11s_coco_2300/args.yaml` + `meta.json`.
 * - Tên/màu lớp: `configs/classes.yaml` (đi qua backend `/api/classes`, không chép lại ở đây).
 *
 * Chưa có chỉ số test / AP theo lớp / ngưỡng vận hành cho checkpoint 2.300: các giá trị đó
 * để null thay vì giữ số của run smoke 719 ảnh, và UI ghi rõ là chưa đánh giá.
 */

export type SplitName = "train" | "val" | "test";

export const SPLIT_ORDER: SplitName[] = ["train", "val", "test"];

/** Số box gán nhãn theo từng split, chỉ số mảng = class_id (0..8). */
export const BOXES_BY_SPLIT: Record<SplitName, number[]> = {
  train: [312, 437, 328, 310, 337, 789, 357, 188, 494],
  val: [63, 77, 58, 56, 63, 160, 65, 34, 98],
  test: [19, 24, 14, 14, 36, 42, 16, 0, 27],
};

/** Số ảnh có chứa ít nhất một box của lớp, chỉ số mảng = class_id (0..8). */
export const IMAGES_BY_SPLIT: Record<SplitName, number[]> = {
  train: [233, 232, 217, 234, 191, 222, 208, 188, 254],
  val: [32, 27, 24, 27, 29, 32, 26, 34, 37],
  test: [9, 11, 9, 10, 10, 6, 6, 0, 8],
};

export const SPLIT_TOTALS: Record<SplitName, { images: number; boxes: number }> = {
  train: { images: 1966, boxes: 3552 },
  val: { images: 265, boxes: 674 },
  test: { images: 69, boxes: 192 },
};

export const DATASET_TOTALS = {
  images: 2300,
  boxes: 4418,
  classes: 9,
  plantdocImages: 719,
  externalImages: 1581,
  augmentationCopiesCollapsed: 12210,
  externalNearDuplicates: 177,
  droppedDuplicates: 12387,
  crossSplitGroups: 5,
  droppedTrainImages: 5,
  valFraction: 0.15,
  seed: 42,
  phashDistance: 6,
  sourceShort: "PlantDoc + Zenodo/Roboflow",
  source: "PlantDoc (CC BY 4.0) + Zenodo Tomato Leaf Disease Detection (CC BY 4.0)",
} as const;

export const TRAINING = {
  experimentId: "yolo11s_coco_2300",
  pretrained: "yolo11s.pt",
  checkpoint: "weights/yolo11s_coco/best.onnx",
  imageSize: 320,
  epochs: 10,
  batch: 4,
  workers: 0,
  device: "cpu",
  optimizer: "auto",
  seed: 42,
  artifactTimestamp: "2026-11-26T08:34:47Z",
} as const;

export const MODEL_METRICS = {
  /** `runs/yolo11s_coco_2300/results.csv`, epoch 9 — epoch tốt nhất theo mAP@0.5. */
  val: { map50: 0.50806, map50_95: 0.41456, precision: 0.60824, recall: 0.4569 },
  /** Chưa chạy eval test cho checkpoint 2.300 (tdet bắt buộc freeze trước khi eval test). */
  test: null,
  /** 0.15 là ngưỡng của run smoke; chưa chọn lại bằng F1 trên val cho run 2.300. */
  operatingPoint: null,
  /** `reports/latency_2300.json` — tdet bench, ONNX Runtime CPU, imgsz 320. */
  latency: { device: "cpu", imageSize: 320, warmup: 5, runs: 30, p50: 17.82, p95: 19.45 },
} as const;

export interface PerClassMetric {
  classId: number;
  support: number;
  ap50: number | null;
  ap50_95: number | null;
}

/**
 * `reports/per_class_metrics.csv` — vẫn là AP test của run smoke 719 ảnh, chưa có bản cho
 * checkpoint 2.300, nên để rỗng thay vì hiển thị số cũ dưới tên checkpoint mới.
 */
export const PER_CLASS_METRICS: PerClassMetric[] = [];

/** Ảnh/biểu đồ gốc của lần chạy thật, copy nguyên bản vào `frontend/public/metrics/`. */
export const METRIC_ARTIFACTS: { file: string; title: string; note: string }[] = [
  {
    file: "/metrics/confusion_matrix.png",
    title: "Confusion matrix (val)",
    note: "runs/yolo11s_coco_2300/confusion_matrix.png — 265 ảnh val",
  },
  {
    file: "/metrics/confusion_matrix_normalized.png",
    title: "Confusion matrix chuẩn hoá (val)",
    note: "runs/yolo11s_coco_2300/confusion_matrix_normalized.png",
  },
  {
    file: "/metrics/BoxPR_curve.png",
    title: "Đường Precision–Recall (val)",
    note: "runs/yolo11s_coco_2300/BoxPR_curve.png",
  },
  {
    file: "/metrics/results.png",
    title: "Đường loss/metric theo epoch",
    note: "runs/yolo11s_coco_2300/results.png",
  },
];

export function sumAcrossSplits(bySplit: Record<SplitName, number[]>): number[] {
  return bySplit.train.map((_, index) =>
    SPLIT_ORDER.reduce((total, split) => total + bySplit[split][index], 0),
  );
}

export function formatNumber(value: number): string {
  return value.toLocaleString("vi-VN");
}

export function formatPercent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

export interface EpochPoint {
  epoch: number;
  precision: number;
  recall: number;
  map50: number;
  map50_95: number;
}

/** `runs/yolo11s_coco_2300/results.csv` — đúng 10 epoch của lần chạy thật (Ultralytics ghi mỗi epoch). */
export const TRAINING_CURVE: EpochPoint[] = [
  { epoch: 1, precision: 0.24636, recall: 0.33768, map50: 0.23608, map50_95: 0.21312 },
  { epoch: 2, precision: 0.366, recall: 0.35281, map50: 0.2662, map50_95: 0.20821 },
  { epoch: 3, precision: 0.31553, recall: 0.36847, map50: 0.27787, map50_95: 0.21608 },
  { epoch: 4, precision: 0.24042, recall: 0.32343, map50: 0.25245, map50_95: 0.18894 },
  { epoch: 5, precision: 0.38305, recall: 0.37677, map50: 0.35781, map50_95: 0.29052 },
  { epoch: 6, precision: 0.41945, recall: 0.47068, map50: 0.40014, map50_95: 0.31045 },
  { epoch: 7, precision: 0.50365, recall: 0.40906, map50: 0.4375, map50_95: 0.3496 },
  { epoch: 8, precision: 0.56186, recall: 0.43638, map50: 0.46341, map50_95: 0.37273 },
  { epoch: 9, precision: 0.60824, recall: 0.4569, map50: 0.50806, map50_95: 0.41456 },
  { epoch: 10, precision: 0.58263, recall: 0.46937, map50: 0.50602, map50_95: 0.41431 },
];
