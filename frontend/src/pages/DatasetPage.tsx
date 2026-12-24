import { useEffect, useMemo, useState } from "react";

import {
  datasetImage,
  getDatasetImagePage,
  getDatasetSplits,
  getDatasetStats,
  type DatasetStats,
  type SplitSummary,
} from "../api/client";
import type { ClassInfo } from "../api/types";
import { BarChart, type BarRow } from "../components/BarChart";
import { LineChart } from "../components/LineChart";
import {
  BOXES_BY_SPLIT,
  DATASET_TOTALS,
  IMAGES_BY_SPLIT,
  METRIC_ARTIFACTS,
  MODEL_METRICS,
  PER_CLASS_METRICS,
  SPLIT_ORDER,
  SPLIT_TOTALS,
  TRAINING,
  TRAINING_CURVE,
  formatNumber,
  formatPercent,
  sumAcrossSplits,
  type SplitName,
} from "../lib/plantdocStats";

const GROUP_VI: Record<string, string> = {
  fungal_oomycete: "nấm",
  bacterial: "vi khuẩn",
  viral: "virus",
  pest: "côn trùng",
  healthy: "khỏe",
};

const SPLIT_VI: Record<SplitName, string> = { train: "train", val: "val", test: "test" };

type BoxFilter = SplitName | "all";

const FILTERS: { key: BoxFilter; label: string }[] = [
  { key: "all", label: "Tất cả split" },
  { key: "train", label: "train" },
  { key: "val", label: "val" },
  { key: "test", label: "test" },
];

export function DatasetPage({ classes }: { classes: ClassInfo[] }) {
  const [splits, setSplits] = useState<SplitSummary[]>([]);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState<string>("val");
  const [boxFilter, setBoxFilter] = useState<BoxFilter>("all");
  const [zoom, setZoom] = useState<string | null>(null);
  const [galleryImages, setGalleryImages] = useState<string[]>([]);
  const [gallerySplit, setGallerySplit] = useState("");
  const [galleryTotal, setGalleryTotal] = useState(0);
  const [galleryLoading, setGalleryLoading] = useState(false);
  const [showAll, setShowAll] = useState(false);
  // Gắn danh sách với split của nó để không bao giờ gọi ảnh val bằng split train.
  const [allImages, setAllImages] = useState<{ split: string; images: string[] }>({
    split: "",
    images: [],
  });
  const [allLoading, setAllLoading] = useState(false);
  const visibleAllImages = allImages.split === active ? allImages.images : [];

  const liveSplitCounts = useMemo(
    () => Object.fromEntries(splits.map((split) => [split.name, split.count])),
    [splits],
  );

  useEffect(() => {
    getDatasetSplits()
      .then(setSplits)
      .catch(() => setError("Không đọc được dữ liệu dataset — backend chưa chạy."));
    getDatasetStats()
      .then(setStats)
      .catch(() => setStats(null));
  }, []);

  /** Số liệu đếm trực tiếp từ label YOLO ở backend, chỉ dùng hằng số khi API lỗi. */
  const classStats = useMemo(
    () => new Map((stats?.per_class ?? []).map((item) => [item.class_id, item])),
    [stats],
  );
  // Bản deploy không kèm data/processed: API trả totals 0 chứ không báo lỗi. Chỉ tin số live khi
  // API thật sự đếm được ảnh, nếu không thì dùng hằng số đã đếm từ label của dataset 2.300.
  const hasLiveStats = (stats?.totals.images ?? 0) > 0;
  const totalImages = hasLiveStats ? stats!.totals.images : DATASET_TOTALS.images;
  const totalBoxes = hasLiveStats ? stats!.totals.boxes : DATASET_TOTALS.boxes;
  const splitImages = (name: SplitName) =>
    hasLiveStats ? liveSplitCounts[name] : SPLIT_TOTALS[name].images;
  const splitBoxes = (name: SplitName) =>
    hasLiveStats ? stats!.splits[name].boxes : SPLIT_TOTALS[name].boxes;
  const splitCount = (name: SplitName | "all", classId: number, kind: "boxes" | "images") => {
    const item = classStats.get(classId);
    if (!hasLiveStats || !item) {
      const fallback = kind === "boxes" ? BOXES_BY_SPLIT : IMAGES_BY_SPLIT;
      return name === "all"
        ? SPLIT_ORDER.reduce((total, split) => total + (fallback[split][classId] ?? 0), 0)
        : fallback[name][classId] ?? 0;
    }
    const values = kind === "boxes" ? item.boxes_by_split : item.images_by_split;
    return name === "all"
      ? SPLIT_ORDER.reduce((total, split) => total + (values[split] ?? 0), 0)
      : values[name] ?? 0;
  };

  const loadGallery = (split: string, offset: number, append: boolean) => {
    setGalleryLoading(true);
    getDatasetImagePage(split, offset)
      .then((page) => {
        setGalleryTotal(page.total);
        setGallerySplit(split);
        setGalleryImages((previous) => {
          if (!append) return page.images;
          return [...new Set([...previous, ...page.images])];
        });
      })
      .catch(() => setError("Không thể tải danh sách ảnh dataset."))
      .finally(() => setGalleryLoading(false));
  };

  useEffect(() => {
    if (splits.some((item) => item.name === active)) loadGallery(active, 0, false);
  }, [active, splits]);

  // "Xem tất cả": nạp lần lượt 120 ảnh/trang cho tới khi đủ toàn bộ split.
  useEffect(() => {
    if (!showAll) return;
    let cancelled = false;
    setAllImages({ split: active, images: [] });
    setAllLoading(true);
    const chunk = 120;
    const loadAll = async (offset: number): Promise<void> => {
      const page = await getDatasetImagePage(active, offset, chunk);
      if (cancelled) return;
      setAllImages((previous) =>
        previous.split === active
          ? { split: active, images: [...previous.images, ...page.images] }
          : { split: active, images: page.images },
      );
      const next = offset + page.images.length;
      if (page.images.length > 0 && next < page.total) {
        await loadAll(next);
      } else if (!cancelled) {
        setAllLoading(false);
      }
    };
    loadAll(0).catch(() => {
      if (cancelled) return;
      setError("Không thể tải toàn bộ ảnh dataset.");
      setAllLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [showAll, active]);

  useEffect(() => {
    if (!showAll && !zoom) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (zoom) setZoom(null);
      else {
        setShowAll(false);
        setAllImages({ split: "", images: [] });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showAll, zoom]);

  const visibleGallery = gallerySplit === active ? galleryImages : [];

  const boxRows: BarRow[] = useMemo(() => {
    const fallback =
      boxFilter === "all" ? sumAcrossSplits(BOXES_BY_SPLIT) : BOXES_BY_SPLIT[boxFilter];
    return classes.map((item) => {
      const value = hasLiveStats ? splitCount(boxFilter, item.id, "boxes") : fallback[item.id] ?? 0;
      return {
        key: item.slug,
        label: item.name_vi,
        value,
        color: item.color,
        hint:
          boxFilter === "all"
            ? `${formatNumber(value)} box / 3 split`
            : `${formatNumber(value)} box`,
      };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [boxFilter, classes, hasLiveStats]);

  const imageRows: BarRow[] = useMemo(
    () =>
      classes.map((item) => ({
        key: item.slug,
        label: item.name_vi,
        value: hasLiveStats
          ? splitCount("all", item.id, "images")
          : (IMAGES_BY_SPLIT.train[item.id] ?? 0) +
            (IMAGES_BY_SPLIT.val[item.id] ?? 0) +
            (IMAGES_BY_SPLIT.test[item.id] ?? 0),
        color: item.color,
        hint: `${splitCount("train", item.id, "images")} / ${splitCount("val", item.id, "images")} / ${splitCount("test", item.id, "images")}`,
      })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [classes, hasLiveStats],
  );

  const apRows: BarRow[] = useMemo(
    () =>
      PER_CLASS_METRICS.map((metric) => {
        const meta = classes.find((item) => item.id === metric.classId);
        return {
          key: String(metric.classId),
          label: `${metric.classId} · ${meta?.name_vi ?? meta?.slug ?? "?"}`,
          value: metric.ap50 ?? 0,
          color: meta?.color,
          display: metric.ap50 === null ? "—" : metric.ap50.toFixed(4),
          hint: metric.support === 0 ? "0 box GT" : `support ${metric.support}`,
        };
      }),
    [classes],
  );

  const bestPoint = useMemo(
    () =>
      TRAINING_CURVE.reduce(
        (best, point) => (point.map50 > best.map50 ? point : best),
        TRAINING_CURVE[0],
      ),
    [],
  );

  const closeZoom = () => setZoom(null);

  return (
    <main className="dataset-page">
      <section className="dataset-banner">
        <div>
          <span className="dataset-eyebrow">DATASET · PLANTDOC + ZENODO TOMATO</span>
          <h1>Dataset &amp; Biểu đồ huấn luyện</h1>
          <p className="card-sub">
            {DATASET_TOTALS.sourceShort} (CC BY 4.0) · đúng 9 lớp cà chua · seed{" "}
            {DATASET_TOTALS.seed}
          </p>
        </div>
        <div className="dataset-pops">
          <div className="dataset-pop accent">
            <span>ảnh</span>
            <b>{formatNumber(totalImages)}</b>
          </div>
          <div className="dataset-pop">
            <span>box nhãn</span>
            <b>{formatNumber(totalBoxes)}</b>
          </div>
          <div className="dataset-pop">
            <span>lớp</span>
            <b>{stats?.classes ?? DATASET_TOTALS.classes}</b>
          </div>
          <div className="dataset-pop">
            <span>ảnh trùng đã loại</span>
            <b>{formatNumber(DATASET_TOTALS.droppedDuplicates)}</b>
          </div>
        </div>
        <p className="dataset-note">
          Chia val {formatPercent(DATASET_TOTALS.valFraction, 0)} (seed {DATASET_TOTALS.seed}):
          train {splitImages("train")} ảnh / {splitBoxes("train")} box · val{" "}
          {splitImages("val")} / {splitBoxes("val")} · test {splitImages("test")} /{" "}
          {splitBoxes("test")}. Đã gộp{" "}
          {formatNumber(DATASET_TOTALS.augmentationCopiesCollapsed)} bản augmentation và loại{" "}
          {DATASET_TOTALS.externalNearDuplicates} ảnh gần trùng (pHash distance{" "}
          {DATASET_TOTALS.phashDistance}); test giữ nguyên {SPLIT_TOTALS.test.images} ảnh PlantDoc
          gốc để so sánh với kết quả cũ.
        </p>
        {stats && stats.sources.length > 1 && (
          <p className="dataset-note">
            Nguồn ảnh (đếm từ label trên đĩa):{" "}
            {stats.sources
              .map(
                (source) =>
                  `${source.source_id} ${formatNumber(source.images)} ảnh${source.license ? ` (${source.license})` : ""}`,
              )
              .join(" · ")}
            .
          </p>
        )}
      </section>

      <div className="chart-grid">
        <section className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Số box theo 9 lớp</h2>
              <p className="card-sub">Đếm trực tiếp từ labels ground-truth của từng split</p>
            </div>
            <div className="split-tabs split-tabs-small" role="tablist">
              {FILTERS.map((filter) => (
                <button
                  key={filter.key}
                  type="button"
                  role="tab"
                  aria-selected={boxFilter === filter.key}
                  className={boxFilter === filter.key ? "active" : ""}
                  onClick={() => setBoxFilter(filter.key)}
                >
                  {filter.label}
                </button>
              ))}
            </div>
          </div>
          <BarChart rows={boxRows} unit=" box" />
        </section>

        <section className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Đường huấn luyện theo epoch</h2>
              <p className="card-sub">
                {TRAINING.experimentId} · imgsz {TRAINING.imageSize} · device {TRAINING.device}
              </p>
            </div>
            <span className="card-tag">{TRAINING.epochs} epoch</span>
          </div>
          <LineChart
            labels={TRAINING_CURVE.map((point) => String(point.epoch))}
            series={[
              {
                key: "map50",
                label: "mAP@0.5",
                color: "#16a34a",
                values: TRAINING_CURVE.map((point) => point.map50),
              },
              {
                key: "map5095",
                label: "mAP@0.5:0.95",
                color: "#10b981",
                values: TRAINING_CURVE.map((point) => point.map50_95),
              },
              {
                key: "precision",
                label: "Precision",
                color: "#0ea5e9",
                values: TRAINING_CURVE.map((point) => point.precision),
              },
              {
                key: "recall",
                label: "Recall",
                color: "#f59e0b",
                values: TRAINING_CURVE.map((point) => point.recall),
              },
            ]}
          />
          <p className="note">
            Đọc từ <code>runs/{TRAINING.experimentId}/results.csv</code>: mAP@0.5 từ{" "}
            {TRAINING_CURVE[0].map50.toFixed(4)} lên {bestPoint.map50.toFixed(4)} ở epoch{" "}
            {bestPoint.epoch}, recall từ {TRAINING_CURVE[0].recall.toFixed(4)} lên{" "}
            {TRAINING_CURVE[TRAINING_CURVE.length - 1].recall.toFixed(4)}. {TRAINING.epochs} epoch
            trên CPU là cấu hình ngắn, đường cong còn tăng ở các epoch cuối nên chưa hội tụ.
          </p>
        </section>
      </div>

      <section className="panel">
        <div className="section-head">
          <h2>Số ảnh có chứa lớp (train / val / test)</h2>
        </div>
        <BarChart rows={imageRows} unit=" ảnh" />
        <p className="note">
          Một ảnh có thể chứa nhiều lớp, nên tổng theo lớp lớn hơn {formatNumber(totalImages)} ảnh.
          Dòng nhỏ dưới mỗi cột là thứ tự train / val / test.
        </p>
      </section>

      <section className="panel">
        <div className="section-head">
          <h2>Đánh giá mô hình gốc</h2>
          <span className="chip">
            checkpoint {TRAINING.experimentId} · train {formatNumber(SPLIT_TOTALS.train.images)} ảnh
            · chưa chạy eval test
          </span>
        </div>

        <div className="metric-table-wrap">
          <table className="metric-table">
            <thead>
              <tr>
                <th>Split</th>
                <th>mAP@0.5</th>
                <th>mAP@0.5:0.95</th>
                <th>Precision</th>
                <th>Recall</th>
              </tr>
            </thead>
            <tbody>
              {SPLIT_ORDER.filter((split) => split !== "train").map((split) => {
                const metrics = MODEL_METRICS[split];
                return (
                  <tr key={split}>
                    <td>{SPLIT_VI[split]}</td>
                    {metrics ? (
                      <>
                        <td>{metrics.map50.toFixed(4)}</td>
                        <td>{metrics.map50_95.toFixed(4)}</td>
                        <td>{formatPercent(metrics.precision, 2)}</td>
                        <td>{formatPercent(metrics.recall, 2)}</td>
                      </>
                    ) : (
                      <td colSpan={4}>chưa đánh giá checkpoint 2.300 trên test</td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="note">
          Val đọc từ <code>runs/{TRAINING.experimentId}/results.csv</code>, epoch{" "}
          {bestPoint.epoch}/{TRAINING.epochs}. Chưa chọn lại ngưỡng vận hành bằng F1 và chưa chạy
          eval test cho checkpoint này, nên bảng chỉ có số val. Latency inference-only đo bằng{" "}
          <code>tdet bench</code> trên CPU: P50 {MODEL_METRICS.latency.p50} ms, P95{" "}
          {MODEL_METRICS.latency.p95} ms (imgsz {MODEL_METRICS.latency.imageSize}, warm-up{" "}
          {MODEL_METRICS.latency.warmup}, {MODEL_METRICS.latency.runs} lượt đo).
        </p>

        <h3 className="sub-heading">AP@0.5 theo lớp (test)</h3>
        {apRows.length > 0 ? (
          <BarChart rows={apRows} />
        ) : (
          <p className="note">
            Chưa có AP theo lớp cho checkpoint <code>{TRAINING.experimentId}</code>:{" "}
            <code>reports/per_class_metrics.csv</code> hiện vẫn là của run smoke 719 ảnh. Số mới chỉ
            có sau khi chạy eval test (freeze → predict → eval-artifacts).
          </p>
        )}

        <h3 className="sub-heading">Biểu đồ gốc của lần chạy</h3>
        <div className="artifact-grid">
          {METRIC_ARTIFACTS.map((artifact) => (
            <figure key={artifact.file} className="artifact-card">
              <button type="button" onClick={() => setZoom(artifact.file)} aria-label={`Xem lớn: ${artifact.title}`}>
                <img src={artifact.file} alt={artifact.title} loading="lazy" />
              </button>
              <figcaption>
                <b>{artifact.title}</b>
                <small>{artifact.note}</small>
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      <section className="panel">
        <div className="section-head">
          <h2>Ảnh thật trong dataset</h2>
          <div className="split-tabs" role="tablist">
            {splits.map((item) => (
              <button
                key={item.name}
                type="button"
                role="tab"
                aria-selected={active === item.name}
                className={active === item.name ? "active" : ""}
                onClick={() => setActive(item.name)}
              >
                {item.name} ({item.count})
              </button>
            ))}
          </div>
        </div>
        {splits.length === 0 && !error && <p className="note">Đang tải ảnh từ backend…</p>}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <p className="note">
          Đang hiển thị {visibleGallery.length} / {galleryTotal} ảnh của split <b>{active}</b>.
          Mỗi lượt nạp 24 ảnh để trang vẫn nhanh; bấm <b>“Xem tất cả”</b> để mở đủ toàn bộ ảnh của
          split, hoặc nhấp một ảnh để xem lớn.
        </p>

        <div className="gallery">
          {visibleGallery.map((imageId) => {
            const src = datasetImage(active, imageId);
            return (
              <figure key={imageId} title={imageId}>
                <img
                  src={src}
                  alt={imageId}
                  loading="lazy"
                  onClick={() => setZoom(src)}
                  onError={(event) => {
                    const target = event.currentTarget;
                    target.parentElement!.classList.add("broken");
                    target.remove();
                  }}
                />
                <figcaption>{(imageId.split("/").pop() ?? "").slice(0, 26)}</figcaption>
              </figure>
            );
          })}
        </div>
        <div className="gallery-actions">
          {visibleGallery.length < galleryTotal && (
            <button
              type="button"
              className="secondary"
              onClick={() => loadGallery(active, visibleGallery.length, true)}
              disabled={galleryLoading}
            >
              {galleryLoading ? "Đang tải…" : `Xem thêm 24 ảnh (${visibleGallery.length}/${galleryTotal})`}
            </button>
          )}
          <button
            type="button"
            className="secondary"
            onClick={() => setShowAll(true)}
            disabled={galleryTotal === 0}
          >
            {`Xem tất cả ${formatNumber(galleryTotal)} ảnh của ${active}`}
          </button>
        </div>
        {galleryLoading && visibleGallery.length === 0 && <p className="note">Đang tải ảnh…</p>}
      </section>

      <section className="panel">
        <div className="section-head">
          <h2>9 lớp bệnh (configs/classes.yaml)</h2>
        </div>
        <table className="class-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Lớp</th>
              <th>Tên tiếng Việt</th>
              <th>Nhóm</th>
              <th>Box (train/val/test)</th>
            </tr>
          </thead>
          <tbody>
            {classes.map((item) => (
              <tr key={item.slug}>
                <td>{item.id}</td>
                <td>{item.slug}</td>
                <td>
                  <i className="dot" style={{ backgroundColor: item.color }} aria-hidden="true" />
                  {item.name_vi}
                </td>
                <td>
                  <span className="tag">{GROUP_VI[item.group] ?? item.group}</span>
                </td>
                <td>
                  {splitCount("train", item.id, "boxes")} /{" "}
                  {splitCount("val", item.id, "boxes")} / {splitCount("test", item.id, "boxes")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {showAll && (
        <div
          className="gallery-all"
          role="dialog"
          aria-modal="true"
          aria-label={`Toàn bộ ảnh split ${active}`}
        >
          <div className="gallery-all-panel">
            <div className="gallery-all-head">
              <div>
                <b>Toàn bộ ảnh · split {active}</b>
                <small>
                  Đã tải {formatNumber(visibleAllImages.length)} / {formatNumber(galleryTotal)} ảnh
                  {allLoading ? " · đang tải…" : " · đủ tất cả ảnh"} · nhấp ảnh để xem lớn
                </small>
              </div>
              <button
                type="button"
                onClick={() => {
                  setShowAll(false);
                  setAllImages({ split: "", images: [] });
                }}
              >
                Đóng ✕
              </button>
            </div>
            <div className="gallery-all-grid">
              {visibleAllImages.map((imageId) => {
                const src = datasetImage(active, imageId);
                return (
                  <figure key={imageId} title={imageId}>
                    <img
                      src={src}
                      alt={imageId}
                      loading="lazy"
                      onClick={() => setZoom(src)}
                      onError={(event) => {
                        const target = event.currentTarget;
                        target.parentElement!.classList.add("broken");
                        target.remove();
                      }}
                    />
                    <figcaption>{(imageId.split("/").pop() ?? "").slice(0, 26)}</figcaption>
                  </figure>
                );
              })}
            </div>
            {allLoading && <p className="note gallery-all-progress">Đang tải thêm ảnh…</p>}
          </div>
        </div>
      )}

      {zoom && (
        <div className="lightbox" role="dialog" onClick={closeZoom}>
          <button type="button" aria-label="Đóng">
            ✕
          </button>
          <img src={zoom} alt="phóng to" onClick={(event) => event.stopPropagation()} />
        </div>
      )}
    </main>
  );
}
