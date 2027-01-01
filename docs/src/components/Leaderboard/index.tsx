import React, {useEffect, useMemo, useRef, useState} from 'react';
import data from '../../data/leaderboard.json';
import styles from './styles.module.css';

type Row = (typeof data)[number];
type MetricKey =
  | 'bodyPos'
  | 'bodyOri'
  | 'globalRoot'
  | 'gpuHours'
  | 'wristPos'
  | 'wristOri'
  | 'trackingReturn'
  | 'progress';
type DatasetKey =
  | 'locomotion'
  | 'manipulation'
  | 'ground'
  | 'dance'
  | 'lafan'
  | 'phuma'
  | 'root90';

const columns: Array<{
  key: MetricKey;
  en: string;
  zh: string;
  unit: string;
  higher: boolean;
  digits: number;
}> = [
  {key: 'bodyPos', en: 'Body Pos', zh: '身体位置', unit: 'mm', higher: false, digits: 2},
  {key: 'bodyOri', en: 'Body Ori', zh: '身体姿态', unit: 'rad', higher: false, digits: 3},
  {key: 'globalRoot', en: 'Global Root', zh: '全局 Root', unit: 'm', higher: false, digits: 3},
  {key: 'gpuHours', en: 'GPU Hours', zh: 'GPU 时长', unit: 'h', higher: false, digits: 1},
  {key: 'wristPos', en: 'Wrist Pos', zh: '手腕位置', unit: 'mm', higher: false, digits: 2},
  {key: 'wristOri', en: 'Wrist Ori', zh: '手腕姿态', unit: 'rad', higher: false, digits: 3},
  {key: 'trackingReturn', en: 'Tracking Return', zh: 'Tracking Return', unit: '', higher: true, digits: 3},
  {key: 'progress', en: 'Progress', zh: '完成度', unit: '%', higher: true, digits: 1},
];

const datasets: Array<{key: DatasetKey; en: string; zh: string; short: string; count?: number}> = [
  {key: 'locomotion', en: 'Locomotion', zh: '移动', short: 'Loc', count: 80},
  {key: 'manipulation', en: 'Manipulation', zh: '操作', short: 'Man', count: 48},
  {key: 'ground', en: 'Ground', zh: '起身', short: 'Gnd', count: 60},
  {key: 'dance', en: 'Dance', zh: '舞蹈', short: 'Dnc', count: 40},
  {key: 'lafan', en: 'Legacy LAFAN-40', zh: '旧版 LAFAN-40', short: 'L'},
  {key: 'phuma', en: 'Legacy PHUMA-30', zh: '旧版 PHUMA-30', short: 'P'},
  {key: 'root90', en: 'Legacy Root-90', zh: '旧版 Root-90', short: 'R'},
];

const copy = {
  en: {
    rank: 'Rank', policy: 'Policy', rankHint: 'Click any metric header to rank.',
    plotTitle: 'Build a comparison', policies: 'Policies', metrics: 'Metrics', datasets: 'Datasets',
    plotHint: 'Each metric uses its own scale; GPU Hours is logarithmic. Missing values are n/a.',
    tableLabel: 'Scrollable policy leaderboard',
    export: 'Export', format: 'Export format', exporting: 'Exporting…', exportError: 'Export failed. Please try again.',
  },
  zh: {
    rank: '排名', policy: 'Policy', rankHint: '点击任意指标表头排序。',
    plotTitle: '自定义对比', policies: '策略', metrics: '指标', datasets: '数据集',
    plotHint: '每个指标使用独立坐标轴；GPU Hours 使用对数轴；缺失值标记为 n/a。',
    tableLabel: '可滚动策略排行榜',
    export: '导出', format: '导出格式', exporting: '正在导出…', exportError: '导出失败，请重试。',
  },
};

const defaultPolicies = new Set([
  'partymimic_mlp', 'supermimic_repro', 'mimic_lite_v1_1', 'heft', 'holomotion', 'sonic_g1',
]);
const defaultMetrics = new Set<MetricKey>([
  'bodyPos', 'globalRoot', 'gpuHours', 'wristPos', 'trackingReturn',
]);
const defaultDatasets = new Set<DatasetKey>([
  'locomotion', 'manipulation',
]);
const palette = [
  '#f1d36b', '#2f6236', '#5e9d5d', '#9eb875', '#d9826b', '#4f86a8', '#8b6bb1',
  '#d6a14d', '#4d8b7f', '#b96b71', '#7397bf', '#af8c72', '#7c9e52', '#6f6f6f', '#8a5a44',
  '#c45a3b', '#2d7d9a', '#6d4c9c', '#b5892b', '#3a7d6c', '#a84d69', '#5678a6',
  '#8c6d46', '#4f7a38', '#965d4f', '#3d5a80', '#7a8b55', '#a36b8e',
];

function policyColor(index: number): string {
  if (index < palette.length) return palette[index];
  const hue = (index * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 42%, 52%)`;
}

function metricValue(row: Row, key: MetricKey, selectedDatasets: Set<DatasetKey>): number | null {
  if (key === 'gpuHours') return row.metrics.gpuHours.mean;
  const values = [...selectedDatasets]
    .map((dataset) => row.metrics[key].datasets[dataset])
    .filter((value): value is number => value != null);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function formatValue(value: number | null, digits: number): string {
  return value == null ? '—' : value.toFixed(digits);
}

function metricLabel(row: Row, key: MetricKey, digits: number, selectedDatasets: Set<DatasetKey>): React.ReactNode {
  const value = metricValue(row, key, selectedDatasets);
  const text = formatValue(value, digits);
  if (key === 'gpuHours' && value != null && row.metrics.gpuHours.sourceUrl) {
    return <a href={row.metrics.gpuHours.sourceUrl} target="_blank" rel="noreferrer">{text}</a>;
  }
  return text;
}

function splitLine(row: Row, key: MetricKey, digits: number, selectedDatasets: Set<DatasetKey>): string {
  if (key === 'gpuHours') return '—';
  return datasets
    .filter((dataset) => selectedDatasets.has(dataset.key))
    .map((dataset) => `${dataset.short} ${formatValue(row.metrics[key].datasets[dataset.key], digits)}`)
    .join(' · ');
}

function toggleSet<T>(current: Set<T>, value: T): Set<T> {
  const next = new Set(current);
  next.has(value) ? next.delete(value) : next.add(value);
  return next.size ? next : current;
}

function sameSet<T>(left: Set<T>, right: Set<T>): boolean {
  if (left.size !== right.size) return false;
  for (const item of left) {
    if (!right.has(item)) return false;
  }
  return true;
}

function parseParamTokens(params: URLSearchParams, keys: string[]): string[] {
  const tokens: string[] = [];
  for (const key of keys) {
    for (const raw of params.getAll(key)) {
      for (const part of raw.split(',')) {
        const trimmed = part.trim();
        if (trimmed) tokens.push(trimmed);
      }
    }
  }
  return tokens;
}

const policyLookup = new Map<string, string>();
for (const row of data as Row[]) {
  policyLookup.set(row.key.toLowerCase(), row.key);
  policyLookup.set(row.name.toLowerCase(), row.key);
}
const metricLookup = new Map<string, MetricKey>(
  columns.map((column) => [column.key.toLowerCase(), column.key]),
);
const datasetLookup = new Map<string, DatasetKey>(
  datasets.map((dataset) => [dataset.key.toLowerCase(), dataset.key]),
);

function parsePoliciesFromSearch(search: string): Set<string> | null {
  const params = new URLSearchParams(search);
  const tokens = parseParamTokens(params, ['policies', 'policy']);
  if (!tokens.length) return null;
  const resolved = new Set<string>();
  for (const token of tokens) {
    const match = policyLookup.get(token.toLowerCase());
    if (match) resolved.add(match);
  }
  return resolved.size ? resolved : null;
}

function parseMetricsFromSearch(search: string): Set<MetricKey> | null {
  const params = new URLSearchParams(search);
  const tokens = parseParamTokens(params, ['metrics', 'metric']);
  if (!tokens.length) return null;
  const resolved = new Set<MetricKey>();
  for (const token of tokens) {
    const match = metricLookup.get(token.toLowerCase());
    if (match) resolved.add(match);
  }
  return resolved.size ? resolved : null;
}

function parseDatasetsFromSearch(search: string): Set<DatasetKey> | null {
  const params = new URLSearchParams(search);
  const tokens = parseParamTokens(params, ['datasets', 'dataset']);
  if (!tokens.length) return null;
  const resolved = new Set<DatasetKey>();
  for (const token of tokens) {
    const match = datasetLookup.get(token.toLowerCase());
    if (match) resolved.add(match);
  }
  return resolved.size ? resolved : null;
}

function parseSortFromSearch(search: string): MetricKey | null {
  const params = new URLSearchParams(search);
  const raw = params.get('sort')?.trim().toLowerCase();
  if (!raw) return null;
  return metricLookup.get(raw) ?? null;
}

function DatasetSelector({
  className,
  label,
  locale,
  selectedDatasets,
  onToggle,
}: {
  className: string;
  label: string;
  locale: 'en' | 'zh';
  selectedDatasets: Set<DatasetKey>;
  onToggle: (key: DatasetKey) => void;
}) {
  return <fieldset className={className}>
    <legend>{label}</legend>
    <div className={styles.datasetGroups}>
      <div className={styles.datasetGroup}>
        <strong>MotionDecode</strong>
        <div className={styles.chips}>{datasets.slice(0, 4).map((dataset) => <label key={dataset.key} className={styles.chip}>
          <input
            type="checkbox"
            checked={selectedDatasets.has(dataset.key)}
            onChange={() => onToggle(dataset.key)}
          />
          <span>{locale === 'zh' ? dataset.zh : dataset.en} ({dataset.count})</span>
        </label>)}</div>
      </div>
      <div className={styles.datasetGroup}>
        <strong>Legacy</strong>
        <div className={styles.chips}>{datasets.slice(4).map((dataset) => <label key={dataset.key} className={styles.chip}>
          <input
            type="checkbox"
            checked={selectedDatasets.has(dataset.key)}
            onChange={() => onToggle(dataset.key)}
          />
          <span>{locale === 'zh' ? dataset.zh : dataset.en}</span>
        </label>)}</div>
      </div>
    </div>
  </fieldset>;
}

type ComparisonOptions = {
  rows: Row[];
  selectedPolicies: Set<string>;
  selectedMetrics: Set<MetricKey>;
  selectedDatasets: Set<DatasetKey>;
  locale: 'en' | 'zh';
};

const legendFont = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
const legendInset = 28;
const legendLabelOffset = 26;
const legendLineHeight = 16;

function layoutLegend(ctx: CanvasRenderingContext2D, policies: Row[], maxWidth: number) {
  ctx.font = legendFont;
  let x = 0;
  let y = 0;
  let width = 0;
  let height = 0;
  const items = policies.map((row) => {
    const itemWidth = legendLabelOffset + Math.ceil(ctx.measureText(row.name).width);
    if (x > 0 && x + itemWidth > maxWidth) {
      x = 0;
      y = height;
    }
    // Only split a name if it cannot fit on a row of its own.
    const lines = [row.name];
    if (itemWidth > maxWidth) {
      const [first, ...words] = row.name.split(' ');
      lines[0] = first;
      for (const word of words) {
        const next = `${lines[lines.length - 1]} ${word}`;
        if (ctx.measureText(next).width + legendLabelOffset <= maxWidth) {
          lines[lines.length - 1] = next;
        } else {
          lines.push(word);
        }
      }
    }
    const item = {row, lines, x, y};
    width = Math.max(width, x + Math.min(itemWidth, maxWidth));
    height = Math.max(height, y + 30 + (lines.length - 1) * legendLineHeight);
    x += itemWidth + 20;
    return item;
  });
  return {items, width, height};
}

// Both preview and download use the same filtering, scales, colors and labels.
function drawComparison(
  canvas: HTMLCanvasElement,
  {rows, selectedPolicies, selectedMetrics, selectedDatasets, locale}: ComparisonOptions,
  targetWidth: number,
  targetHeight: number,
  exportPlot = false,
) {
  const policies = rows.filter((row) => selectedPolicies.has(row.key));
  const metrics = columns.filter((column) => selectedMetrics.has(column.key));
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const previewWidth = Math.max(240, targetWidth);
  // Downloads keep both metrics and the legend in a single row.
  const legend = layoutLegend(ctx, policies, exportPlot ? Infinity : previewWidth - 2 * legendInset);
  const width = exportPlot
    ? Math.max(
      32 + metrics.length * Math.max(320, policies.length * 36 + 80),
      2 * legendInset + legend.width,
    )
    : previewWidth;
  const compact = !exportPlot && width < 600;
  const leftInset = compact ? 12 : 58;
  const rightInset = compact ? 8 : 14;
  // Leave room for vertical labels when comparing many policies.
  const minPanelWidth = Math.max(compact ? 100 : 270, leftInset + rightInset + policies.length * (compact ? 9 : 12));
  const availableColumns = Math.max(1, Math.floor((width - 32) / minPanelWidth));
  const panelColumns = exportPlot ? metrics.length : Math.min(metrics.length, compact ? 2 : Infinity, availableColumns);
  const panelRows = Math.ceil(metrics.length / panelColumns);
  const panelWidth = (width - 32) / panelColumns;
  const footerHeight = 45 + legend.height;
  const panelHeight = exportPlot ? 340 : Math.max(100, (targetHeight - footerHeight) / panelRows);
  const legendTop = panelRows * panelHeight + 30;
  const height = legendTop + 15 + legend.height;
  const ratio = exportPlot ? 2 : window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  ctx.scale(ratio, ratio);
  ctx.fillStyle = '#f4f2ec';
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = 'rgba(55, 59, 52, 0.07)';
  ctx.lineWidth = 1;
  for (let x = 0; x <= width; x += 20) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
  }
  for (let y = 0; y <= height; y += 20) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
  }

  metrics.forEach((metric, metricIndex) => {
    const panelColumn = metricIndex % panelColumns;
    const panelRow = Math.floor(metricIndex / panelColumns);
    const x0 = 16 + panelColumn * panelWidth;
    const rowTop = panelRow * panelHeight;
    const top = rowTop + Math.min(54, panelHeight * .25);
    const bottom = rowTop + panelHeight - Math.min(36, panelHeight * .12);
    const chartHeight = bottom - top;
    const plotLeft = x0 + leftInset;
    const plotRight = x0 + panelWidth - rightInset;
    const values = policies
      .map((row) => metricValue(row, metric.key, selectedDatasets))
      .filter((value): value is number => value != null && value > 0);
    const logScale = metric.key === 'gpuHours';
    const maximum = Math.max(...values, 1) * 1.12;
    const logMinimumExponent = values.length
      ? Math.floor(Math.log10(Math.min(...values) / 1.12))
      : 0;
    const logMaximumExponent = values.length
      ? Math.max(logMinimumExponent + 1, Math.ceil(Math.log10(Math.max(...values) * 1.12)))
      : 1;
    ctx.font = `${compact ? '700 9px' : '700 15px'} ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.fillStyle = '#171913';
    ctx.textAlign = 'center';
    ctx.fillText(
      `${locale === 'zh' ? metric.zh : metric.en}${metric.unit ? ` / ${metric.unit}` : ''}`,
      (plotLeft + plotRight) / 2,
      rowTop + Math.min(28, panelHeight * .15),
    );
    ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
    const tickCount = logScale ? logMaximumExponent - logMinimumExponent : 4;
    if (compact || (logScale && !values.length)) {
      ctx.strokeStyle = '#171913';
      ctx.beginPath(); ctx.moveTo(plotLeft, bottom); ctx.lineTo(plotRight, bottom); ctx.stroke();
    } else {
      for (let tick = 0; tick <= tickCount; tick += 1) {
        const value = logScale
          ? 10 ** (logMinimumExponent + tick)
          : maximum * (tick / tickCount);
        const y = bottom - chartHeight * (tick / tickCount);
        ctx.strokeStyle = tick === 0 ? '#171913' : 'rgba(65, 67, 58, 0.18)';
        ctx.beginPath(); ctx.moveTo(plotLeft, y); ctx.lineTo(plotRight, y); ctx.stroke();
        ctx.fillStyle = '#6f716b';
        ctx.textAlign = 'right';
        const tickLabel = logScale && value >= 1000 ? `${value / 1000}k` : formatValue(value, metric.digits);
        ctx.fillText(tickLabel, plotLeft - 8, y + 4);
      }
    }
    const slot = (plotRight - plotLeft) / policies.length;
    const barWidth = Math.min(34, slot * 0.62);
    const drawVerticalLabel = (text: string, x: number, y: number) => {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'left';
      if (compact) ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText(text, 0, compact ? 3 : 4);
      ctx.restore();
    };
    policies.forEach((row, policyIndex) => {
      const value = metricValue(row, metric.key, selectedDatasets);
      const x = plotLeft + slot * policyIndex + (slot - barWidth) / 2;
      const center = x + barWidth / 2;
      if (value == null || (logScale && value === 0)) {
        // Zero has no log coordinate. Distinguish it from missing data even on small screens.
        if (value === 0) {
          ctx.fillStyle = policyColor(rows.indexOf(row));
          ctx.beginPath();
          ctx.arc(center, bottom, Math.min(4, barWidth / 2), 0, 2 * Math.PI);
          ctx.fill();
          ctx.strokeStyle = '#171913';
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        const label = value == null ? 'n/a' : formatValue(value, metric.digits);
        ctx.fillStyle = value == null ? '#7b7d76' : '#171913';
        if (slot < ctx.measureText(label).width + 6) {
          drawVerticalLabel(label, center, bottom - 8);
        } else {
          ctx.textAlign = 'center';
          ctx.fillText(label, center, bottom - 8);
        }
        return;
      }
      const barRatio = logScale
        ? (Math.log10(value) - logMinimumExponent) / (logMaximumExponent - logMinimumExponent)
        : value / maximum;
      const barHeight = chartHeight * Math.max(0, barRatio);
      const y = bottom - barHeight;
      ctx.fillStyle = '#171913';
      ctx.fillRect(x + 4, y + 5, barWidth, barHeight);
      ctx.fillStyle = policyColor(rows.indexOf(row));
      ctx.fillRect(x, y, barWidth, barHeight);
      ctx.strokeStyle = '#171913';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, barWidth, barHeight);
      if (!compact) {
        ctx.fillStyle = '#171913';
        drawVerticalLabel(formatValue(value, metric.digits), center, Math.max(top + 12, y - 7));
      }
    });
  });

  const legendLeft = exportPlot ? (width - legend.width) / 2 : legendInset;
  const maxLabelWidth = width - 2 * legendInset - legendLabelOffset;
  ctx.font = legendFont;
  ctx.textAlign = 'left';
  legend.items.forEach((item) => {
    const {row, lines} = item;
    const x = legendLeft + item.x;
    const y = legendTop + item.y;
    ctx.fillStyle = policyColor(rows.indexOf(row));
    ctx.fillRect(x, y - 13, 18, 18);
    ctx.strokeStyle = '#171913';
    ctx.strokeRect(x, y - 13, 18, 18);
    ctx.fillStyle = '#171913';
    lines.forEach((line, index) => {
      ctx.fillText(line, x + legendLabelOffset, y + 1 + index * legendLineHeight, maxLabelWidth);
    });
  });
}

function ComparisonCanvas({
  rows,
  selectedPolicies,
  selectedMetrics,
  selectedDatasets,
  locale,
}: {
  rows: Row[];
  selectedPolicies: Set<string>;
  selectedMetrics: Set<MetricKey>;
  selectedDatasets: Set<DatasetKey>;
  locale: 'en' | 'zh';
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const draw = () => {
      drawComparison(canvas, {rows, selectedPolicies, selectedMetrics, selectedDatasets, locale}, wrap.clientWidth, wrap.clientHeight);
    };

    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(wrap);
    return () => observer.disconnect();
  }, [locale, rows, selectedDatasets, selectedMetrics, selectedPolicies]);

  return <div ref={wrapRef} className={styles.canvasWrap}>
    <canvas ref={canvasRef} aria-label="Custom policy comparison bar chart" />
  </div>;
}

export default function Leaderboard({locale = 'en'}: {locale?: 'en' | 'zh'}) {
  const [exportFormat, setExportFormat] = useState<'png' | 'pdf'>('png');
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState('');
  const [sortKey, setSortKey] = useState<MetricKey>('bodyPos');
  const [selectedPolicies, setSelectedPolicies] = useState(defaultPolicies);
  const [selectedMetrics, setSelectedMetrics] = useState(defaultMetrics);
  const [selectedDatasets, setSelectedDatasets] = useState(defaultDatasets);
  const skipFirstUrlSyncRef = useRef(true);
  const plotStageRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLElement>(null);
  const tableStageRef = useRef<HTMLDivElement>(null);
  const tableRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const {search} = window.location;
    const urlPolicies = parsePoliciesFromSearch(search);
    if (urlPolicies) setSelectedPolicies(urlPolicies);
    const urlMetrics = parseMetricsFromSearch(search);
    if (urlMetrics) setSelectedMetrics(urlMetrics);
    const urlDatasets = parseDatasetsFromSearch(search);
    if (urlDatasets) setSelectedDatasets(urlDatasets);
    const urlSort = parseSortFromSearch(search);
    if (urlSort) setSortKey(urlSort);
  }, []);

  useEffect(() => {
    if (skipFirstUrlSyncRef.current) {
      skipFirstUrlSyncRef.current = false;
      return;
    }
    const params = new URLSearchParams(window.location.search);
    params.delete('policy');
    if (sameSet(selectedPolicies, defaultPolicies)) {
      params.delete('policies');
    } else {
      const ordered = (data as Row[])
        .map((row) => row.key)
        .filter((key) => selectedPolicies.has(key));
      params.set('policies', ordered.join(','));
    }
    const qs = params.toString();
    const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ''}${window.location.hash}`;
    window.history.replaceState(null, '', nextUrl);
  }, [selectedPolicies]);
  const text = copy[locale];
  const exportComparison = async () => {
    setExporting(true);
    setExportError('');
    try {
      const canvas = document.createElement('canvas');
      drawComparison(canvas, {
        rows: data as Row[], selectedPolicies, selectedMetrics, selectedDatasets, locale,
      }, 1320, 0, true);
      const filename = 'policy-comparison';
      if (exportFormat === 'pdf') {
        const {jsPDF} = await import('jspdf');
        const width = canvas.width / 2;
        const height = canvas.height / 2;
        const pdf = new jsPDF({
          orientation: width >= height ? 'landscape' : 'portrait',
          unit: 'pt', format: [width, height],
        });
        pdf.addImage(canvas, 'PNG', 0, 0, width, height);
        pdf.save(`${filename}.pdf`);
      } else {
        const blob = await new Promise<Blob>((resolve, reject) => {
          canvas.toBlob((result) => result ? resolve(result) : reject(new Error('PNG encoding failed')), 'image/png');
        });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `${filename}.png`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      }
    } catch (error) {
      console.error('Comparison export failed', error);
      setExportError(text.exportError);
    } finally {
      setExporting(false);
    }
  };
  const selected = columns.find((option) => option.key === sortKey)!;
  const rows = useMemo(() => [...(data as Row[])].sort((a, b) => {
    const left = metricValue(a, sortKey, selectedDatasets);
    const right = metricValue(b, sortKey, selectedDatasets);
    if (left == null) return 1;
    if (right == null) return -1;
    return selected.higher ? right - left : left - right;
  }), [selectedDatasets, sortKey, selected.higher]);

  const datasetLegend = datasets
    .filter((dataset) => selectedDatasets.has(dataset.key))
    .map((dataset) => `${dataset.short} = ${locale === 'zh' ? dataset.zh : dataset.en}`)
    .join(locale === 'zh' ? '，' : ', ');

  useEffect(() => {
    let animationFrame = 0;
    const updateScrollProgress = () => {
      animationFrame = 0;
      const plotStage = plotStageRef.current;
      const plot = plotRef.current;
      const tableStage = tableStageRef.current;
      const table = tableRef.current;
      if (!plotStage || !plot || !tableStage || !table) return;

      const navbarHeight =
        document.querySelector<HTMLElement>('.navbar')?.getBoundingClientRect().height ?? 0;
      const viewportHeight = Math.max(1, window.innerHeight - navbarHeight);
      const canvas = plot.querySelector('canvas')?.parentElement;
      const canvasTravel = canvas ? Math.max(0, canvas.scrollHeight - canvas.clientHeight) : 0;
      const plotTravel = viewportHeight * .35;
      plotStage.style.height = `${viewportHeight + canvasTravel + plotTravel}px`;
      const plotStart = plotStage.getBoundingClientRect().top + window.scrollY - navbarHeight;
      const plotOffset = Math.max(0, window.scrollY - plotStart);
      if (canvas) canvas.scrollTop = Math.min(canvasTravel, plotOffset);
      const plotProgress = Math.min(
        1,
        Math.max(0, (plotOffset - canvasTravel) / plotTravel),
      );
      const easedProgress = Math.min(
        1,
        Math.max(0, (plotProgress - .25) / .5),
      );
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        plot.style.transform = 'none';
        plot.style.opacity = '1';
      } else {
        plot.style.transform = `scale(${1 - easedProgress * .025}) translateY(${-easedProgress * 8}px)`;
        plot.style.opacity = `${1 - easedProgress * .12}`;
      }

      const tableTravel = Math.max(0, table.scrollHeight - table.clientHeight);
      tableStage.style.height = `${viewportHeight + tableTravel}px`;
      const tableStart = tableStage.getBoundingClientRect().top + window.scrollY - navbarHeight;
      table.scrollTop = Math.min(tableTravel, Math.max(0, window.scrollY - tableStart));
    };
    const scheduleUpdate = () => {
      if (!animationFrame) animationFrame = window.requestAnimationFrame(updateScrollProgress);
    };
    const observer = new ResizeObserver(scheduleUpdate);
    if (plotRef.current) observer.observe(plotRef.current);
    if (tableRef.current) observer.observe(tableRef.current);
    window.addEventListener('scroll', scheduleUpdate, {passive: true});
    window.addEventListener('resize', scheduleUpdate);
    updateScrollProgress();
    return () => {
      observer.disconnect();
      window.removeEventListener('scroll', scheduleUpdate);
      window.removeEventListener('resize', scheduleUpdate);
      if (animationFrame) window.cancelAnimationFrame(animationFrame);
    };
  }, []);

  return <>
    <div ref={plotStageRef} className={styles.plotStage}>
    <section ref={plotRef} className={styles.plotBuilder}>
      <div className={styles.plotHeader}>
        <h2>{text.plotTitle}</h2>
        <div className={styles.exportControls}>
          <select aria-label={text.format} value={exportFormat} disabled={exporting}
            onChange={(event) => setExportFormat(event.target.value as 'png' | 'pdf')}>
            <option value="png">PNG</option>
            <option value="pdf">PDF</option>
          </select>
          <button type="button" disabled={exporting} onClick={exportComparison}>
            {exporting ? text.exporting : text.export}
          </button>
        </div>
        {exportError && <span role="alert">{exportError}</span>}
        <p>{text.plotHint}</p>
      </div>
      <fieldset className={styles.selectorRow}>
        <legend>{text.policies}</legend>
        <div className={styles.chips}>{(data as Row[]).map((row) => <label key={row.key} className={styles.chip}>
          <input
            type="checkbox"
            checked={selectedPolicies.has(row.key)}
            onChange={() => setSelectedPolicies((current) => toggleSet(current, row.key))}
          />
          <span>{row.name}</span>
        </label>)}</div>
      </fieldset>
      <fieldset className={styles.selectorRow}>
        <legend>{text.metrics}</legend>
        <div className={styles.chips}>{columns.map((metric) => <label key={metric.key} className={styles.chip}>
          <input
            type="checkbox"
            checked={selectedMetrics.has(metric.key)}
            onChange={() => setSelectedMetrics((current) => toggleSet(current, metric.key))}
          />
          <span>{locale === 'zh' ? metric.zh : metric.en}</span>
        </label>)}</div>
      </fieldset>
      <DatasetSelector
        className={styles.selectorRow}
        label={text.datasets}
        locale={locale}
        selectedDatasets={selectedDatasets}
        onToggle={(key) => setSelectedDatasets((current) => toggleSet(current, key))}
      />
      <ComparisonCanvas
        rows={data as Row[]}
        selectedPolicies={selectedPolicies}
        selectedMetrics={selectedMetrics}
        selectedDatasets={selectedDatasets}
        locale={locale}
      />
    </section>
    </div>
    <DatasetSelector
      className={styles.datasetBar}
      label={text.datasets}
      locale={locale}
      selectedDatasets={selectedDatasets}
      onToggle={(key) => setSelectedDatasets((current) => toggleSet(current, key))}
    />
    <p className={styles.legend}>{datasetLegend} · {text.rankHint}</p>
    <div ref={tableStageRef} className={styles.tableStage}>
    <div
      ref={tableRef}
      className={styles.tableWrap}
      tabIndex={0}
      aria-label={text.tableLabel}
      onKeyDown={(event) => {
        const delta = event.key === 'ArrowDown' ? 48
          : event.key === 'ArrowUp' ? -48
          : event.key === 'PageDown' ? window.innerHeight * .8
          : event.key === 'PageUp' ? -window.innerHeight * .8
          : 0;
        if (delta) { event.preventDefault(); window.scrollBy(0, delta); }
      }}
    >
      <table className={styles.table}>
        <thead><tr>
          <th>{text.rank}</th>
          <th>{text.policy}</th>
          {columns.map((column) => <th key={column.key}>
            <button
              type="button"
              className={sortKey === column.key ? styles.sortButtonActive : styles.sortButton}
              onClick={() => setSortKey(column.key)}
            >
              {locale === 'zh' ? column.zh : column.en}
              {column.unit ? ` (${column.unit})` : ''}
              {column.higher ? ' ↑' : ' ↓'}
            </button>
          </th>)}
        </tr></thead>
        <tbody>{rows.map((row, index) => <tr key={row.key} className={index < 3 ? styles.podium : ''}>
          <td className={styles.rank}>{metricValue(row, sortKey, selectedDatasets) == null ? '—' : index + 1}</td>
          <td className={styles.policy}><a href={row.url} target="_blank" rel="noreferrer">{row.name}</a></td>
          {columns.map((column) => <td key={column.key} className={sortKey === column.key ? styles.sorted : ''}>
            <strong>{metricLabel(row, column.key, column.digits, selectedDatasets)}</strong>
            <small>{splitLine(row, column.key, column.digits, selectedDatasets)}</small>
          </td>)}
        </tr>)}</tbody>
      </table>
    </div>
    </div>
  </>;
}
