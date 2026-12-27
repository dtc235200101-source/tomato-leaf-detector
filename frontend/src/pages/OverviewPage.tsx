import { useEffect, useState } from "react";

import { datasetImage } from "../api/client";
import type { ClassInfo } from "../api/types";
import { DISEASE_GUIDE } from "../lib/diseaseGuide";
import { clearHistory, readHistory, subscribeHistory, type HistoryEntry } from "../lib/history";
import { DATASET_TOTALS, MODEL_METRICS, TRAINING, formatNumber, formatPercent } from "../lib/plantdocStats";

interface OverviewPageProps {
  classes: ClassInfo[];
  onGoDetect: (view: "upload" | "live") => void;
  onGoLibrary: () => void;
  ready: boolean;
  modelId: string;
}

const FEATURED = ["early_blight", "septoria_leaf_spot", "late_blight", "leaf_mold", "bacterial_spot", "yellow_virus"];

function formatTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("vi-VN", { hour12: false });
}

export function OverviewPage({ classes, onGoDetect, onGoLibrary, ready, modelId }: OverviewPageProps) {
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  useEffect(() => {
    setHistory(readHistory());
    return subscribeHistory(() => setHistory(readHistory()));
  }, []);

  return (
    <div className="overview overview-refresh">
      <section className="hero overview-hero">
        <div className="overview-hero-copy">
          <span className="hero-eyebrow">🌱 Nhận diện qua ảnh lá</span>
          <h1>Phát hiện bệnh lá cà chua</h1>
          <p>Tải ảnh hoặc dùng camera để khoanh vùng lá có dấu hiệu bệnh và xem hướng xử lý tham khảo.</p>
          <div className="hero-actions overview-actions">
            <button type="button" className="btn-cta" onClick={() => onGoDetect("upload")}>Tải ảnh nhận diện</button>
            <button type="button" className="btn-soft" onClick={() => onGoDetect("live")}>Mở camera</button>
          </div>
        </div>
        <figure className="overview-hero-image">
          <img src={datasetImage("train", DISEASE_GUIDE.early_blight.example)} alt="Ảnh lá cà chua có nhãn úa sớm trong dataset" />
          <figcaption>Ảnh mẫu từ dataset · nhãn úa sớm</figcaption>
        </figure>
      </section>

      <section className="overview-steps" aria-label="Cách sử dụng">
        {[ ["1", "Chọn ảnh", "Tải ảnh có sẵn hoặc mở camera."], ["2", "AI phân tích", "Khoanh vùng lá và đưa ra dự đoán."], ["3", "Xem kết quả", "Đọc kết quả và hướng xử lý tham khảo."] ].map(([number, title, detail]) => (
          <div className="overview-step" key={number}><b>{number}</b><span><strong>{title}</strong><small>{detail}</small></span></div>
        ))}
      </section>

      <section className="overview-facts" aria-label="Thông tin tổng quan">
        <article><span>Ảnh trong bộ dữ liệu</span><strong>{formatNumber(DATASET_TOTALS.images)}</strong><small>PlantDoc + Zenodo</small></article>
        <article><span>Các lớp nhận diện</span><strong>{DATASET_TOTALS.classes} lớp</strong><small>Bao gồm cả lá khỏe</small></article>
        <article><span>Trạng thái mô hình</span><strong className={ready ? "overview-online" : "overview-offline"}>{ready ? "Sẵn sàng" : "Chưa sẵn sàng"}</strong><small>{ready ? "Máy chủ báo model có sẵn" : "Kiểm tra kết nối máy chủ"}</small></article>
      </section>

      <section className="card overview-section">
        <div className="card-head"><div><h2 className="card-title">Bệnh thường gặp</h2><p className="card-sub">Ảnh mẫu theo nhãn trong dataset; xem thêm triệu chứng tại thư viện.</p></div><button type="button" className="link-button" onClick={onGoLibrary}>Xem thư viện →</button></div>
        <div className="overview-diseases">
          {FEATURED.map((slug) => {
            const item = classes.find((value) => value.slug === slug);
            const guide = DISEASE_GUIDE[slug];
            if (!item || !guide) return null;
            return <button type="button" className="overview-disease" key={slug} onClick={onGoLibrary}><img loading="lazy" src={datasetImage("train", guide.example)} alt={`Ảnh dataset: ${item.name_vi}`} /><span><strong>{item.name_vi}</strong><small>Xem trong thư viện →</small></span></button>;
          })}
        </div>
      </section>

      <section className="card overview-section">
        <div className="card-head"><div><h2 className="card-title">Lịch sử nhận diện</h2><p className="card-sub">Các lượt phân tích đã lưu trên trình duyệt này.</p></div>{history.length > 0 && <button type="button" className="link-button" onClick={clearHistory}>Xóa lịch sử</button>}</div>
        {history.length === 0 ? <div className="overview-empty"><p>Chưa có lượt nhận diện nào.</p><button type="button" className="btn-cta btn-cta-small" onClick={() => onGoDetect("upload")}>Thử nhận diện ảnh</button></div> : <div className="overview-history">{history.map((entry) => {
          const top = [...entry.detections].sort((a, b) => b.score - a.score)[0];
          const label = classes.find((item) => item.slug === top?.className)?.name_vi ?? top?.className;
          return <article key={entry.id}><strong>{label ?? "Không phát hiện vùng lá"}</strong><small>{formatTime(entry.at)} · {Math.round(entry.inferenceMs)} ms</small><span>{top ? `Độ tin cậy ${formatPercent(top.score)}` : "Không có box"}</span></article>;
        })}</div>}
      </section>

      <section className="card overview-section">
        <div className="card-head"><div><h2 className="card-title">Đánh giá mô hình</h2><p className="card-sub">Kết quả validation và tốc độ tham khảo từ lần chạy trên máy thử nghiệm.</p></div></div>
        <div className="overview-metrics">
          <div><small>mAP@0.5 · val</small><strong>{MODEL_METRICS.val.map50.toFixed(4)}</strong></div>
          <div><small>mAP@0.5:0.95 · val</small><strong>{MODEL_METRICS.val.map50_95.toFixed(4)}</strong></div>
          <div><small>Độ trễ P50 · CPU</small><strong>{MODEL_METRICS.latency.p50.toFixed(1)} ms</strong></div>
          <div><small>Độ trễ P95 · CPU</small><strong>{MODEL_METRICS.latency.p95.toFixed(1)} ms</strong></div>
        </div>
        <p className="overview-caution">Kết quả mAP từ epoch tốt nhất trên tập val; độ trễ đo trên máy Windows CPU, ảnh {MODEL_METRICS.latency.imageSize}px, 30 lượt sau 5 lượt làm nóng. Tốc độ trên Render và kết quả ảnh thực tế có thể khác. Chưa đánh giá test cho checkpoint này.</p>
      </section>

      <section className="card overview-section overview-model"><h2 className="card-title">Thông tin mô hình</h2><p>YOLO11s · ONNX Runtime · {modelId}</p><small>Huấn luyện {TRAINING.epochs} epoch trên CPU, kích thước huấn luyện {TRAINING.imageSize}px. Kích thước nhận diện có thể thay đổi trong phần điều khiển.</small></section>
    </div>
  );
}
