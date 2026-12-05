import { useEffect, useMemo, useState } from 'react';
import { Activity, ArrowRight, Check, FileSpreadsheet, FileText, ImagePlus, LoaderCircle } from 'lucide-react';
import { api, download, errorMessage } from '../services/api';
import { CanvasViewer } from '../components/CanvasViewer';

type Patient = { id: number; patient_code: string; full_name: string };
type ModelOption = { key: string; name: string; available: boolean };
type Diagnosis = { disease_class: string; probability: number; risk_level?: string | null };
type AnalysisResult = {
  id: number;
  created_at: string;
  predicted_class: string;
  confidence: number;
  analysis_status: string;
  details: Diagnosis[];
  heatmap_url?: string | null;
};

const CLASS_NAMES: Record<string, string> = {
  acne: 'Mụn trứng cá',
  eczema: 'Viêm da cơ địa',
  normal: 'Da bình thường',
  psoriasis: 'Vảy nến',
};

export function AnalysisStudio() {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [selected, setSelected] = useState('');
  const [selectedModel, setSelectedModel] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [preview, setPreview] = useState('');
  const [busy, setBusy] = useState(false);
  const [reportBusy, setReportBusy] = useState(false);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const [note, setNote] = useState('');

  const availableModels = useMemo(() => models.filter((model) => model.available), [models]);
  const sortedDiagnoses = useMemo(
    () => [...(result?.details ?? [])].sort((a, b) => b.probability - a.probability),
    [result],
  );

  useEffect(() => {
    let active = true;
    async function loadOptions() {
      const [patientsResult, modelsResult] = await Promise.allSettled([
        api.get('/api/patients', { params: { page: 1, page_size: 100 } }),
        api.get('/api/models'),
      ]);
      if (!active) return;
      if (patientsResult.status === 'fulfilled') {
        setPatients(patientsResult.value.data.items ?? []);
      } else {
        setLoadError(errorMessage(patientsResult.reason));
      }
      if (modelsResult.status === 'fulfilled') {
        const options: ModelOption[] = modelsResult.value.data.models ?? [];
        setModels(options);
        setSelectedModel(options.find((model) => model.available)?.key ?? '');
      } else {
        setLoadError((previous) => previous || errorMessage(modelsResult.reason));
      }
    }
    void loadOptions();
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function run(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !selected || !selectedModel) return;
    setBusy(true);
    setError('');
    setResult(null);
    setNote('');
    try {
      const form = new FormData();
      form.append('patient_id', selected);
      form.append('file', file);
      const uploaded = await api.post('/api/analysis/upload', form);
      const predicted = await api.post('/api/analysis/predict', {
        analysis_id: uploaded.data.id,
        model_name: selectedModel,
        explain: true,
      });
      setResult(predicted.data);
    } catch (runError) {
      setError(errorMessage(runError));
    } finally {
      setBusy(false);
    }
  }

  async function makeReport() {
    if (!result) return;
    setReportBusy(true);
    setError('');
    try {
      const { data } = await api.post('/api/reports', {
        analysis_id: result.id,
        doctor_notes: note.trim() || null,
      });
      await download(data.download_url, `bao-cao-${result.id}.pdf`);
    } catch (reportError) {
      setError(errorMessage(reportError));
    } finally {
      setReportBusy(false);
    }
  }

  const needsReview = result?.analysis_status === 'needs_review';

  return (
    <div className="page-content">
      <div className="page-heading">
        <div><div className="eyebrow">PHÒNG PHÂN TÍCH LÂM SÀNG</div><h1>Phân tích AI</h1><p>Tải ảnh, chọn checkpoint đã cài đặt và xem phần giải thích Grad-CAM.</p></div>
        <span className="secure-pill"><Activity size={15} /> Không gian bảo mật</span>
      </div>
      {loadError && <div className="notice error">{loadError}</div>}
      {error && <div className="notice error">{error}</div>}

      <div className="analysis-grid">
        <div className="panel upload-panel">
          <div className="panel-heading"><div><h3>Thông tin lượt phân tích</h3><p>Chọn hồ sơ và tải ảnh tổn thương</p></div><span className="step-number">01</span></div>
          <form onSubmit={run}>
            <label>Bệnh nhân
              <select required value={selected} onChange={(event) => setSelected(event.target.value)}>
                <option value="">Chọn hồ sơ bệnh nhân</option>
                {patients.map((patient) => <option key={patient.id} value={patient.id}>{patient.full_name} · {patient.patient_code}</option>)}
              </select>
            </label>
            <label>Mô hình đã cài đặt
              <select required value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)} disabled={!availableModels.length}>
                <option value="">{availableModels.length ? 'Chọn mô hình' : 'Chưa có checkpoint khả dụng'}</option>
                {availableModels.map((model) => <option key={model.key} value={model.key}>{model.name}</option>)}
              </select>
            </label>
            {!availableModels.length && <div className="notice">Chưa tìm thấy checkpoint trong thư mục <code>models/</code>. Hãy huấn luyện hoặc thêm checkpoint trước khi phân tích.</div>}
            <label className="dropzone">
              <input type="file" accept="image/png,image/jpeg" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
              {file ? <><div className="upload-icon selected"><Check /></div><b>{file.name}</b><small>{(file.size / 1024 / 1024).toFixed(2)} MB · Nhấn để thay ảnh</small></> : <><div className="upload-icon"><ImagePlus /></div><b>Kéo ảnh vào đây hoặc <span>duyệt tệp</span></b><small>JPG hoặc PNG · tối đa 10 MB</small></>}
            </label>
            {file && preview && <div className="selected-preview"><img src={preview} alt="Ảnh được chọn" /><div><b>Ảnh đã chọn</b><span>Ảnh được gửi riêng tư đến máy chủ</span></div></div>}
            <div className="model-select"><span>PHÂN LOẠI CD4</span><div><div className="model-dot" /><span><b>4 nhóm bệnh da</b><small>Mụn · Viêm da cơ địa · Bình thường · Vảy nến</small></span><span className="model-tag">4 LỚP</span></div></div>
            <button className="button primary full-width" disabled={busy || !file || !selected || !selectedModel}>
              {busy ? <><LoaderCircle className="spin" size={17} /> Đang phân tích…</> : <>Bắt đầu phân tích <ArrowRight size={17} /></>}
            </button>
            <div className="disclaimer"><span>ⓘ</span> Kết quả AI chỉ hỗ trợ đánh giá, cần được bác sĩ xác minh.</div>
          </form>
        </div>

        <div className="panel result-panel">
          <div className="panel-heading"><div><h3>Kết quả phân tích</h3><p>{result ? `Mã ca AN-${String(result.id).padStart(4, '0')} · ${new Date(result.created_at).toLocaleString('vi-VN')}` : 'Hình ảnh và kết quả sẽ xuất hiện ở đây'}</p></div>{result && <span className={`status ${needsReview ? 'review' : 'done'}`}><i />{needsReview ? 'Cần bác sĩ xem lại' : 'Hoàn tất'}</span>}</div>
          {result ? <>
            <CanvasViewer analysisId={result.id} heatmap={Boolean(result.heatmap_url)} />
            {needsReview && <div className="notice review-notice">Mô hình đánh dấu kết quả cần được bác sĩ xem lại. Không sử dụng riêng điểm tin cậy để đưa ra chẩn đoán.</div>}
            <div className="prediction-summary"><div className="prediction-main"><span className="eyebrow">NHÓM ĐƯỢC MÔ HÌNH XẾP CAO NHẤT</span><div><strong>{CLASS_NAMES[result.predicted_class] ?? result.predicted_class}</strong><span>{(result.confidence * 100).toFixed(1)}% điểm softmax</span></div><small>Điểm softmax chưa phải xác suất chẩn đoán đã hiệu chuẩn.</small></div></div>
            <div className="probability-list"><div className="subheading">XÁC SUẤT 4 NHÓM <span>{sortedDiagnoses.length} lớp</span></div>{sortedDiagnoses.map((diagnosis, index) => <div className="prob-row" key={diagnosis.disease_class}><span className="prob-index">0{index + 1}</span><b>{CLASS_NAMES[diagnosis.disease_class] ?? diagnosis.disease_class}</b><div className="prob-track"><i style={{ width: `${diagnosis.probability * 100}%` }} /></div><span className="prob-value">{(diagnosis.probability * 100).toFixed(1)}%</span></div>)}</div>
            <label className="clinical-note">Ghi chú lâm sàng của bác sĩ<textarea value={note} onChange={(event) => setNote(event.target.value)} placeholder="Ghi nhận quan sát lâm sàng, tiền sử hoặc đề xuất theo dõi…" rows={3} maxLength={5000} /><small>Ghi chú này sẽ được đưa vào PDF của lượt phân tích.</small></label>
            <div className="report-actions"><button className="button secondary" onClick={() => void download(`/api/reports/export-excel/${result.id}`, `phan-tich-${result.id}.xlsx`)}><FileSpreadsheet size={16} /> Xuất Excel</button><button className="button primary" onClick={() => void makeReport()} disabled={reportBusy}>{reportBusy ? <LoaderCircle className="spin" size={16} /> : <FileText size={16} />}{reportBusy ? 'Đang tạo PDF…' : 'Tạo & tải PDF'}</button></div>
          </> : <div className="result-empty"><div className="result-art"><div><Activity size={32} /></div><i /><i /><i /></div><h3>Sẵn sàng phân tích</h3><p>Chọn bệnh nhân, checkpoint khả dụng và ảnh để bắt đầu. Ảnh gốc cùng Grad-CAM sẽ xuất hiện sau khi backend xử lý.</p><div className="empty-steps"><span><i>1</i> Chọn hồ sơ</span><span><i>2</i> Chọn mô hình</span><span><i>3</i> Tải ảnh</span></div></div>}
        </div>
      </div>
    </div>
  );
}
