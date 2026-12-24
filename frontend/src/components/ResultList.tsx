import type { ClassInfo, Detection } from "../api/types";

interface ResultListProps {
  detections: Detection[];
  classes: ClassInfo[];
  threshold?: number;
  emptyText?: string;
}

interface DetectionGroup {
  className: string;
  nameVi: string;
  color: string;
  count: number;
  best: number;
}

export function ResultList({ detections, classes, threshold, emptyText }: ResultListProps) {
  const meta = new Map(classes.map((item) => [item.slug, item]));
  const groups: DetectionGroup[] = [];
  for (const detection of detections) {
    const info = meta.get(detection.class_name);
    const existing = groups.find((group) => group.className === detection.class_name);
    if (existing) {
      existing.count += 1;
      existing.best = Math.max(existing.best, detection.score);
    } else {
      groups.push({
        className: detection.class_name,
        nameVi: info?.name_vi ?? detection.class_name,
        color: info?.color ?? "#8a958c",
        count: 1,
        best: detection.score,
      });
    }
  }
  groups.sort((a, b) => b.best - a.best || b.count - a.count);
  const top = groups[0];

  if (!top) {
    return (
      <section className="result-list">
        <div className="detect-empty">
          <span className="detect-empty-icon" aria-hidden="true">🍃</span>
          <p>{emptyText ?? "Chưa có vùng lá nào được phát hiện."}</p>
          {threshold !== undefined && <small>Ngưỡng tin cậy đang dùng: {threshold.toFixed(2)}</small>}
        </div>
      </section>
    );
  }

  const bestPercent = top.best * 100;
  const regions = [...detections].sort((a, b) => b.score - a.score);

  return (
    <section className="result-list" aria-label="Kết quả nhận diện">
      <div className="detect-verdict">
        <span className="detect-verdict-swatch" style={{ backgroundColor: top.color }} aria-hidden="true" />
        <div className="detect-verdict-main">
          <span className="detect-verdict-label">Kết luận nổi bật</span>
          <strong>{top.nameVi}</strong>
          <code>{top.className}</code>
        </div>
        <div className="detect-verdict-score">
          <strong>
            {bestPercent.toFixed(0)}
            <small>%</small>
          </strong>
          <span>độ tin cậy</span>
        </div>
      </div>
      <div className="detect-meter" aria-hidden="true">
        <span style={{ width: `${bestPercent}%`, backgroundColor: top.color }} />
      </div>
      <div className="detect-tallies">
        <span>
          <b>{detections.length}</b> vùng phát hiện
        </span>
        <span>
          <b>{groups.length}</b> nhãn bệnh
        </span>
        <span>
          <b>{bestPercent.toFixed(0)}%</b> cao nhất
        </span>
      </div>
      <ul className="detect-groups">
        {groups.map((group) => (
          <li key={group.className} className="detect-group">
            <span className="detect-group-swatch" style={{ backgroundColor: group.color }} aria-hidden="true" />
            <div className="detect-group-body">
              <div className="detect-group-head">
                <strong>{group.nameVi}</strong>
                {group.count > 1 && <em className="detect-group-count">×{group.count}</em>}
                <b className="detect-group-score">{(group.best * 100).toFixed(1)}%</b>
              </div>
              <div className="detect-group-foot">
                <div className="detect-group-bar" aria-hidden="true">
                  <span style={{ width: `${group.best * 100}%`, backgroundColor: group.color }} />
                </div>
                <code>{group.className}</code>
              </div>
            </div>
          </li>
        ))}
      </ul>
      <div className="detect-regions">
        <div className="detect-regions-head">
          <span>Từng vùng phát hiện</span>
          <b>{regions.length}</b>
        </div>
        <ol className="detect-region-list">
          {regions.map((detection, index) => {
            const info = meta.get(detection.class_name);
            const color = info?.color ?? "#8a958c";
            return (
              <li key={`${detection.class_name}-${index}`} className="detect-region">
                <span className="detect-region-no">{String(index + 1).padStart(2, "0")}</span>
                <span className="detect-region-swatch" style={{ backgroundColor: color }} aria-hidden="true" />
                <span className="detect-region-name">{info?.name_vi ?? detection.class_name}</span>
                <span className="detect-region-bar" aria-hidden="true">
                  <span style={{ width: `${detection.score * 100}%`, backgroundColor: color }} />
                </span>
                <b className="detect-region-score">{(detection.score * 100).toFixed(0)}%</b>
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
