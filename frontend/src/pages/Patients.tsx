import { useEffect, useState } from 'react';
import { Edit2, Plus, Search, Trash2, UserRound, Users, LoaderCircle, X } from 'lucide-react';
import { api, errorMessage } from '../services/api';

type Patient = {
  id: number;
  patient_code: string;
  full_name: string;
  date_of_birth?: string | null;
  gender?: string | null;
  notes?: string | null;
  skin_phototype?: string | null;
};

export function Patients() {
  const [rows, setRows] = useState<Patient[]>([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [edit, setEdit] = useState<Patient | null>(null);
  const [modal, setModal] = useState(false);
  const [busy, setBusy] = useState(false);

  async function load() {
    setLoading(true);
    try {
      const { data } = await api.get('/api/patients', { params: { q: query || undefined, page: 1, page_size: 100 } });
      setRows(data.items ?? []);
      setError('');
    } catch (loadError) {
      setError(errorMessage(loadError));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const timer = window.setTimeout(() => { void load(); }, 200);
    return () => window.clearTimeout(timer);
  }, [query]);

  function open(patient?: Patient) {
    setEdit(patient ?? null);
    setModal(true);
  }

  async function save(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError('');
    const values = new FormData(event.currentTarget);
    const body = {
      full_name: String(values.get('name') ?? '').trim(),
      patient_code: String(values.get('code') ?? '').trim() || undefined,
      date_of_birth: values.get('dob') || null,
      gender: values.get('gender') || null,
      skin_phototype: values.get('skin') || null,
      notes: String(values.get('notes') ?? '').trim() || null,
    };
    try {
      if (edit) await api.put(`/api/patients/${edit.id}`, body);
      else await api.post('/api/patients', body);
      setModal(false);
      await load();
    } catch (saveError) {
      setError(errorMessage(saveError));
    } finally {
      setBusy(false);
    }
  }

  async function remove(patient: Patient) {
    if (!window.confirm(`Xóa hồ sơ ${patient.full_name}?`)) return;
    try {
      await api.delete(`/api/patients/${patient.id}`);
      await load();
    } catch (removeError) {
      setError(errorMessage(removeError));
    }
  }

  return (
    <div className="page-content">
      <div className="page-heading"><div><div className="eyebrow">QUẢN LÝ HỒ SƠ</div><h1>Bệnh nhân</h1><p>Quản lý hồ sơ và thông tin phục vụ các lượt phân tích.</p></div><button className="button primary" onClick={() => open()}><Plus size={17} /> Thêm bệnh nhân</button></div>
      {error && <div className="notice error">{error}</div>}
      <div className="toolbar panel"><div className="search-box"><Search size={17} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Tìm theo tên hoặc mã hồ sơ…" /></div><div className="toolbar-count"><Users size={16} />{rows.length} hồ sơ</div></div>
      <div className="panel table-panel"><div className="table-scroll"><table>
        <thead><tr><th>BỆNH NHÂN</th><th>MÃ HỒ SƠ</th><th>NGÀY SINH</th><th>GIỚI TÍNH</th><th>FITZPATRICK</th><th>GHI CHÚ</th><th /></tr></thead>
        <tbody>{rows.map((patient, index) => <tr key={patient.id}>
          <td><div className="patient-cell"><span className={`patient-avatar tint-${index % 4}`}><UserRound size={17} /></span><span><b>{patient.full_name}</b><small>Hồ sơ bệnh nhân</small></span></div></td>
          <td className="mono">{patient.patient_code}</td>
          <td>{patient.date_of_birth ? new Date(`${patient.date_of_birth}T00:00:00`).toLocaleDateString('vi-VN') : '—'}</td>
          <td>{patient.gender === 'male' ? 'Nam' : patient.gender === 'female' ? 'Nữ' : patient.gender === 'other' ? 'Khác' : '—'}</td>
          <td>{patient.skin_phototype ? `Loại ${patient.skin_phototype}` : '—'}</td>
          <td className="notes-cell">{patient.notes || '—'}</td>
          <td><div className="row-actions"><button className="icon-button" title="Chỉnh sửa" onClick={() => open(patient)}><Edit2 size={16} /></button><button className="icon-button danger-icon" title="Xóa hồ sơ" onClick={() => void remove(patient)}><Trash2 size={16} /></button></div></td>
        </tr>)}</tbody>
      </table>
      {loading && <div className="empty-state"><LoaderCircle className="spin" /> Đang tải hồ sơ…</div>}
      {!loading && !error && rows.length === 0 && <div className="empty-state">Chưa tìm thấy hồ sơ bệnh nhân.</div>}
      </div></div>

      {modal && <div className="modal-backdrop" onClick={() => setModal(false)}><form className="modal-card" onSubmit={save} onClick={(event) => event.stopPropagation()}>
        <div className="modal-heading"><div><span className="eyebrow">HỒ SƠ BỆNH NHÂN</span><h2>{edit ? 'Cập nhật hồ sơ' : 'Thêm bệnh nhân'}</h2></div><button type="button" className="icon-button" aria-label="Đóng" onClick={() => setModal(false)}><X size={18} /></button></div>
        <label>Họ và tên<input required name="name" maxLength={255} defaultValue={edit?.full_name} placeholder="Nguyễn Văn An" /></label>
        <div className="form-row"><label>Mã hồ sơ<input name="code" maxLength={32} defaultValue={edit?.patient_code} placeholder="Để trống để tự tạo" /></label><label>Ngày sinh<input name="dob" type="date" defaultValue={edit?.date_of_birth ?? ''} /></label></div>
        <div className="form-row"><label>Giới tính<select name="gender" defaultValue={edit?.gender ?? ''}><option value="">Chưa xác định</option><option value="female">Nữ</option><option value="male">Nam</option><option value="other">Khác</option></select></label><label>Fitzpatrick<select name="skin" defaultValue={edit?.skin_phototype ?? ''}><option value="">Chưa xác định</option>{['I', 'II', 'III', 'IV', 'V', 'VI'].map((type) => <option key={type} value={type}>{type}</option>)}</select></label></div>
        <label>Ghi chú<textarea name="notes" maxLength={2000} defaultValue={edit?.notes ?? ''} rows={3} /></label>
        <div className="modal-actions"><button type="button" className="button secondary" onClick={() => setModal(false)}>Hủy</button><button className="button primary" disabled={busy}>{busy ? 'Đang lưu…' : 'Lưu hồ sơ'}</button></div>
      </form></div>}
    </div>
  );
}
