import { useCallback, useEffect, useRef, useState } from 'react';
import { Minus, Plus, RotateCcw } from 'lucide-react';
import { api, errorMessage } from '../services/api';

type Props = { analysisId: number; heatmap: boolean };
type LoadedImage = { image: HTMLImageElement; url: string };

function loadImage(blob: Blob): Promise<LoadedImage> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.onload = () => resolve({ image, url });
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Không đọc được ảnh từ máy chủ.'));
    };
    image.src = url;
  });
}

export function CanvasViewer({ analysisId, heatmap }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const baseRef = useRef<HTMLImageElement | null>(null);
  const heatRef = useRef<HTMLImageElement | null>(null);
  const drawRef = useRef<() => void>(() => undefined);
  const dragOrigin = useRef({ x: 0, y: 0, offsetX: 0, offsetY: 0 });
  const [zoom, setZoom] = useState(1);
  const [opacity, setOpacity] = useState(0.55);
  const [split, setSplit] = useState(50);
  const [showHeatmap, setShowHeatmap] = useState(heatmap);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [error, setError] = useState('');

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const image = baseRef.current;
    const stage = stageRef.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !image || !stage || !context) return;

    const width = stage.clientWidth;
    const height = stage.clientHeight;
    if (!width || !height) return;

    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    context.fillStyle = '#f1f3f1';
    context.fillRect(0, 0, width, height);

    const scale = Math.min(width / image.width, height / image.height) * zoom;
    const imageWidth = image.width * scale;
    const imageHeight = image.height * scale;
    const x = (width - imageWidth) / 2 + offset.x;
    const y = (height - imageHeight) / 2 + offset.y;
    context.drawImage(image, x, y, imageWidth, imageHeight);

    const heat = heatRef.current;
    if (showHeatmap && heat) {
      const divider = (width * split) / 100;
      context.save();
      context.beginPath();
      context.rect(divider, 0, width - divider, height);
      context.clip();
      context.globalAlpha = opacity;
      context.drawImage(heat, x, y, imageWidth, imageHeight);
      context.restore();

      context.fillStyle = 'rgba(255,255,255,.95)';
      context.fillRect(divider - 1, 0, 2, height);
    }
  }, [offset, opacity, showHeatmap, split, zoom]);
  drawRef.current = draw;

  useEffect(() => {
    let active = true;
    setError('');
    setShowHeatmap(heatmap);
    setZoom(1);
    setOffset({ x: 0, y: 0 });
    baseRef.current = null;
    heatRef.current = null;

    async function load() {
      try {
        const imageResponse = await api.get(`/api/analysis/${analysisId}/image`, { responseType: 'blob' });
        const base = await loadImage(imageResponse.data);
        if (!active) { URL.revokeObjectURL(base.url); return; }
        baseRef.current = base.image;
        drawRef.current();

        if (heatmap) {
          const heatResponse = await api.get(`/api/analysis/${analysisId}/heatmap`, { responseType: 'blob' });
          const overlay = await loadImage(heatResponse.data);
          if (!active) { URL.revokeObjectURL(overlay.url); return; }
          heatRef.current = overlay.image;
        }
        drawRef.current();
      } catch (loadError) {
        if (active) setError(errorMessage(loadError));
      }
    }

    void load();
    return () => {
      active = false;
      if (baseRef.current?.src.startsWith('blob:')) URL.revokeObjectURL(baseRef.current.src);
      if (heatRef.current?.src.startsWith('blob:')) URL.revokeObjectURL(heatRef.current.src);
      baseRef.current = null;
      heatRef.current = null;
    };
  }, [analysisId, heatmap]);

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const observer = new ResizeObserver(draw);
    observer.observe(stage);
    draw();
    return () => observer.disconnect();
  }, [draw]);

  function zoomBy(factor: number) {
    setZoom((current) => Math.min(10, Math.max(0.1, current * factor)));
  }

  function startPan(event: React.PointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    if ((event.target as HTMLElement).closest('button, input')) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    dragOrigin.current = {
      x: event.clientX,
      y: event.clientY,
      offsetX: offset.x,
      offsetY: offset.y,
    };
  }

  function pan(event: React.PointerEvent<HTMLDivElement>) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    setOffset({
      x: dragOrigin.current.offsetX + event.clientX - dragOrigin.current.x,
      y: dragOrigin.current.offsetY + event.clientY - dragOrigin.current.y,
    });
  }

  return (
    <div className="viewer">
      <div
        className="viewer-stage"
        ref={stageRef}
        onPointerDown={startPan}
        onPointerMove={pan}
        onWheel={(event) => {
          event.preventDefault();
          zoomBy(event.deltaY < 0 ? 1.1 : 0.9);
        }}
      >
        <canvas ref={canvasRef} aria-label="Ảnh gốc và bản đồ Grad-CAM" />
        <div className="viewer-badge left">ẢNH GỐC</div>
        <div className="viewer-badge right">{showHeatmap ? 'GRAD-CAM' : 'ẢNH GỐC'}</div>
        <div className="viewer-controls">
          <button aria-label="Thu nhỏ" onClick={() => zoomBy(0.9)}><Minus size={15} /></button>
          <span>{Math.round(zoom * 100)}%</span>
          <button aria-label="Phóng to" onClick={() => zoomBy(1.1)}><Plus size={15} /></button>
          <button aria-label="Đặt lại khung nhìn" onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }); }}>
            <RotateCcw size={14} />
          </button>
        </div>
        {error && <div className="viewer-error">{error}</div>}
      </div>
      <div className="viewer-tools">
        <label className="layer-toggle">
          <input type="checkbox" checked={showHeatmap} disabled={!heatmap} onChange={(event) => setShowHeatmap(event.target.checked)} />
          Grad-CAM overlay
        </label>
        <label className="slider-label">
          Độ mờ
          <input type="range" min="0" max="100" value={opacity * 100} disabled={!heatmap || !showHeatmap} onChange={(event) => setOpacity(Number(event.target.value) / 100)} />
        </label>
      </div>
      {heatmap && (
        <div className="split-control">
          <span>Ảnh gốc / Grad-CAM</span>
          <input aria-label="Thanh so sánh ảnh gốc và Grad-CAM" type="range" min="0" max="100" value={split} onChange={(event) => setSplit(Number(event.target.value))} />
        </div>
      )}
      <p className="viewer-caption">Grad-CAM giải thích vùng ảnh ảnh hưởng đến mô hình; đây không phải mặt nạ phân vùng tổn thương.</p>
    </div>
  );
}
