import { useCallback, useEffect, useState } from 'react';
import { Activity, Edit2, LoaderCircle, Plus, Search, ShieldCheck, Stethoscope, Trash2, UserRound, Users, X } from 'lucide-react';
import { api, errorMessage } from '../services/api';

type Doctor = { id: number; username: string; email: string; role: string; is_active: boolean; created_at: string };
type Patient = { id: number; patient_code: string; full_name: string; date_of_birth?: string | null; gender?: string | null; notes?: string | null; skin_phototype?: string | null };
type Tab = 'doctors' | 'patients';

export function Admin() {
  const [tab, setTab] = useState<Tab>('doctors');
  const [query, setQuery] = useState('');
  const [doctors, setDoctors] = useState<Doctor[]>([]);
  const [patients, setPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [patientModal, setPatientModal] = useState(false);
  const [doctorModal, setDoctorModal] = useState(false);
  const [editingPatient, setEditingPatient] = useState<Patient | null>(null);
  const [editingDoctor, setEditingDoctor] = useState<Doctor | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      if (tab === 'doctors') {
        const { data } = await api.get('/api/users', { params: { q: query || undefined, page: 1, page_size: 100 } });
        setDoctors((data.items ?? []).filter((item: Doctor) => item.role !== 'admin'));
      } else {
        const { data } = await api.get('/api/patients', { params: { q: query || undefined, page: 1, page_size: 100 } });
        setPatients(data.items ?? []);
      }
      setError('');
    } catch (e) { setError(errorMessage(e)); }
    finally { setLoading(false); }
  }, [tab, query]);

  useEffect(() => { const timer = window.setTimeout(() => { void load(); }, 200); return () => window.clearTimeout(timer); }, [load]);

  async function saveDoctor(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError('');
    const values = new FormData(event.currentTarget);
    const body: Record<string, unknown> = { username: String(values.get('username')).trim(), email: String(values.get('email')).trim() };
    if (!editingDoctor) body.password = values.get('password');
    try {
      if (editingDoctor) await api.patch(`/api/users/${editingDoctor.id}`, { is_active: values.get('active') === 'true' });
      else await api.post('/api/users', body);
      setDoctorModal(false); setEditingDoctor(null); await load();
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }

  async function savePatient(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError('');
    const values = new FormData(event.currentTarget);
    const body = { full_name: String(values.get('name') ?? '').trim(), patient_code: String(values.get('code') ?? '').trim() || undefined, date_of_birth: values.get('dob') || null, gender: values.get('gender') || null, skin_phototype: values.get('skin') || null, notes: String(values.get('notes') ?? '').trim() || null };
    try {
      if (editingPatient) await api.put(`/api/patients/${editingPatient.id}`, body);
      else await api.post('/api/patients', body);
      setPatientModal(false); setEditingPatient(null); await load();
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }

  async function deactivate(doctor: Doctor) {
    if (!window.confirm(`Vô hiệu hóa tài khoản bác sĩ ${doctor.username}? Lịch sử báo cáo được giữ lại.`)) return;
    try { await api.delete(`/api/users/${doctor.id}`); await load(); } catch (e) { setError(errorMessage(e)); }
  }
  async function removePatient(patient: Patient) {
    if (!window.confirm(`Xóa hồ sơ bệnh nhân ${patient.full_name}?`)) return;
    try { await api.delete(`/api/patients/${patient.id}`); await load(); } catch (e) { setError(errorMessage(e)); }
  }

  return <div className="page-content">
    <div className="page-heading"><div><div className="eyebrow">QUẢN TRỊ HỆ THỐNG</div><h1>Quản lý tài khoản &amp; bệnh nhân</h1><p>Tạo, cập nhật, tìm kiếm và quản lý quyền truy cập hồ sơ.</p></div></div>
    <div className="admin-tabs panel"><button className={tab === 'doctors' ? 'active' : ''} onClick={() => { setTab('doctors'); setQuery(''); }}><Stethoscope size={17} /> Bác sĩ</button><button className={tab === 'patients' ? 'active' : ''} onClick={() => { setTab('patients'); setQuery(''); }}><Users size={17} /> Bệnh nhân</button></div>
    {error && <div className="notice error">{error}</div>}
    <div className="toolbar panel"><div className="search-box"><Search size={17} /><input value={query} onChange={e => setQuery(e.target.value)} placeholder={tab === 'doctors' ? 'Tìm username hoặc email bác sĩ…' : 'Tìm tên hoặc mã bệnh nhân…'} /></div><div className="toolbar-count">{tab === 'doctors' ? <Stethoscope size={16} /> : <Users size={16} />}{tab === 'doctors' ? doctors.length : patients.length} kết quả</div><button className="button primary" onClick={() => { if (tab === 'doctors') { setEditingDoctor(null); setDoctorModal(true); } else { setEditingPatient(null); setPatientModal(true); } }}><Plus size={16} /> Thêm {tab === 'doctors' ? 'bác sĩ' : 'bệnh nhân'}</button></div>
    <div className="panel table-panel"><div className="table-scroll"><table><thead>{tab === 'doctors' ? <tr><th>BÁC SĨ</th><th>EMAIL</th><th>VAI TRÒ</th><th>TRẠNG THÁI</th><th /><th /></tr> : <tr><th>BỆNH NHÂN</th><th>MÃ HỒ SƠ</th><th>NGÀY SINH</th><th>GIỚI TÍNH</th><th>FITZPATRICK</th><th>GHI CHÚ</th><th /></tr>}</thead><tbody>
      {tab === 'doctors' ? doctors.map((doctor, i) => <tr key={doctor.id}><td><div className="patient-cell"><span className={`patient-avatar tint-${i % 4}`}><Stethoscope size={17} /></span><span><b>{doctor.username}</b><small>Tài khoản bác sĩ</small></span></div></td><td>{doctor.email}</td><td>Bác sĩ</td><td><span className={`status-pill ${doctor.is_active ? 'active' : 'inactive'}`}>{doctor.is_active ? 'Hoạt động' : 'Đã khóa'}</span></td><td><button className="icon-button" title="Cập nhật trạng thái" onClick={() => { setEditingDoctor(doctor); setDoctorModal(true); }}><Edit2 size={16} /></button></td><td><button className="icon-button danger-icon" title="Vô hiệu hóa" disabled={!doctor.is_active} onClick={() => void deactivate(doctor)}><Trash2 size={16} /></button></td></tr>) : patients.map((patient, i) => <tr key={patient.id}><td><div className="patient-cell"><span className={`patient-avatar tint-${i % 4}`}><UserRound size={17} /></span><span><b>{patient.full_name}</b><small>Hồ sơ bệnh nhân</small></span></div></td><td className="mono">{patient.patient_code}</td><td>{patient.date_of_birth ? new Date(`${patient.date_of_birth}T00:00:00`).toLocaleDateString('vi-VN') : '—'}</td><td>{patient.gender === 'male' ? 'Nam' : patient.gender === 'female' ? 'Nữ' : patient.gender === 'other' ? 'Khác' : '—'}</td><td>{patient.skin_phototype ? `Loại ${patient.skin_phototype}` : '—'}</td><td className="notes-cell">{patient.notes || '—'}</td><td><div className="row-actions"><button className="icon-button" title="Chỉnh sửa" onClick={() => { setEditingPatient(patient); setPatientModal(true); }}><Edit2 size={16} /></button><button className="icon-button danger-icon" title="Xóa hồ sơ" onClick={() => void removePatient(patient)}><Trash2 size={16} /></button></div></td></tr>)}</tbody></table>
      {loading && <div className="empty-state"><LoaderCircle className="spin" /> Đang tải…</div>}{!loading && !error && (tab === 'doctors' ? doctors.length : patients.length) === 0 && <div className="empty-state">Không tìm thấy dữ liệu phù hợp.</div>}
    </div></div>
    {doctorModal && <div className="modal-backdrop" onClick={() => { setDoctorModal(false); setEditingDoctor(null); }}><form className="modal-card" onSubmit={saveDoctor} onClick={e => e.stopPropagation()}><div className="modal-heading"><div><span className="eyebrow">TÀI KHOẢN BÁC SĨ</span><h2>{editingDoctor ? 'Cập nhật trạng thái' : 'Thêm bác sĩ'}</h2></div><button type="button" className="icon-button" onClick={() => { setDoctorModal(false); setEditingDoctor(null); }}><X size={18} /></button></div>{editingDoctor ? <><p>{editingDoctor.username} · {editingDoctor.email}</p><label>Trạng thái<select name="active" defaultValue={String(editingDoctor.is_active)}><option value="true">Hoạt động</option><option value="false">Vô hiệu hóa</option></select></label></> : <><label>Tên đăng nhập<input required name="username" minLength={3} maxLength={32} pattern="[A-Za-z0-9_.-]+" /></label><label>Email<input required name="email" type="email" maxLength={255} /></label><label>Mật khẩu<input required name="password" type="password" minLength={6} maxLength={128} /><small>Tối thiểu 6 ký tự.</small></label></>}<div className="modal-actions"><button type="button" className="button secondary" onClick={() => { setDoctorModal(false); setEditingDoctor(null); }}>Hủy</button><button className="button primary" disabled={busy}>{busy ? 'Đang lưu…' : 'Lưu'}</button></div></form></div>}
    {patientModal && <div className="modal-backdrop" onClick={() => { setPatientModal(false); setEditingPatient(null); }}><form className="modal-card" onSubmit={savePatient} onClick={e => e.stopPropagation()}><div className="modal-heading"><div><span className="eyebrow">HỒ SƠ BỆNH NHÂN</span><h2>{editingPatient ? 'Cập nhật hồ sơ' : 'Thêm bệnh nhân'}</h2></div><button type="button" className="icon-button" onClick={() => { setPatientModal(false); setEditingPatient(null); }}><X size={18} /></button></div><label>Họ và tên<input required name="name" maxLength={255} defaultValue={editingPatient?.full_name} /></label><div className="form-row"><label>Mã hồ sơ<input name="code" maxLength={32} defaultValue={editingPatient?.patient_code} /></label><label>Ngày sinh<input name="dob" type="date" defaultValue={editingPatient?.date_of_birth ?? ''} /></label></div><div className="form-row"><label>Giới tính<select name="gender" defaultValue={editingPatient?.gender ?? ''}><option value="">Chưa xác định</option><option value="female">Nữ</option><option value="male">Nam</option><option value="other">Khác</option></select></label><label>Fitzpatrick<select name="skin" defaultValue={editingPatient?.skin_phototype ?? ''}><option value="">Chưa xác định</option>{['I','II','III','IV','V','VI'].map(t => <option key={t}>{t}</option>)}</select></label></div><label>Ghi chú<textarea name="notes" maxLength={2000} defaultValue={editingPatient?.notes ?? ''} rows={3} /></label><div className="modal-actions"><button type="button" className="button secondary" onClick={() => { setPatientModal(false); setEditingPatient(null); }}>Hủy</button><button className="button primary" disabled={busy}>{busy ? 'Đang lưu…' : 'Lưu hồ sơ'}</button></div></form></div>}
  </div>;
}
