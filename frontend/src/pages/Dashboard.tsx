import { useCallback, useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Activity, ArrowUpRight, Clock3, Plus, RefreshCw, Users } from 'lucide-react';
import { api, errorMessage } from '../services/api';
import type { Page } from '../App';

type RecentAnalysis = {
  id: number;
  patient_name?: string | null;
  patient_code?: string | null;
  predicted_class?: string | null;
  analysis_status: string;
  created_at: string;
};

type DashboardStats = {
  total_patients: number;
  total_analyses: number;
  analyses_by_class: Record<string, number>;
  analyses_by_model: Record<string, number>;
  analyses_by_status: Record<string, number>;
  recent_analyses: RecentAnalysis[];
};

const CLASSES = [
  { key: 'acne', label: 'Mụn trứng cá', color: '#df765e' },
  { key: 'eczema', label: 'Viêm da cơ địa', color: '#7b8ec1' },
  { key: 'normal', label: 'Da bình thường', color: '#6c8f7c' },
  { key: 'psoriasis', label: 'Vảy nến', color: '#dda54d' },
];

export function Dashboard({ onNavigate }: { onNavigate: (page: Page) => void }) {
  const [data, setData] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const response = await api.get<DashboardStats>('/api/dashboard/statistics');
      setData(response.data);
      setError('');
    } catch (loadError) {
      setError(errorMessage(loadError));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  const classCounts = CLASSES.map((item) => ({ ...item, count: data?.analyses_by_class?.[item.key] ?? 0 }));
  const modelCounts = Object.entries(data?.analyses_by_model ?? {}).map(([name, count]) => ({ name, count }));
  const completed = (data?.analyses_by_status?.completed ?? 0) + (data?.analyses_by_status?.needs_review ?? 0);
  const pending = (data?.analyses_by_status?.pending ?? 0) + (data?.analyses_by_status?.processing ?? 0);

  return (
    <div className="page-content">
      <div className="page-heading">
        <div>
          <div className="eyebrow">TỔNG HỢP DỮ LIỆU THỰC</div>
          <h1>Tổng quan</h1>
          <p>Theo dõi hồ sơ bệnh nhân và các lượt phân tích đã lưu.</p>
        </div>
        <div className="heading-actions">
          <button className="button secondary" onClick={() => void load()} disabled={loading}>
            <RefreshCw size={16} /> Làm mới
          </button>
          <button className="button primary" onClick={() => onNavigate('analysis')}>
            <Plus size={17} /> Phân tích mới
          </button>
        </div>
      </div>

      {error && <div className="notice error"><span>{error}</span><button onClick={() => void load()}>Thử lại</button></div>}

      <div className="stat-grid">
        <Stat icon={Users} label="Hồ sơ bệnh nhân" value={data?.total_patients ?? '—'} caption="Hồ sơ bạn được phép xem" tone="mint" />
        <Stat icon={Activity} label="Lượt phân tích" value={data?.total_analyses ?? '—'} caption="Tổng lượt đã lưu" tone="lavender" />
        <Stat icon={ArrowUpRight} label="Có kết quả" value={data ? completed : '—'} caption="Đã hoàn tất hoặc cần xem lại" tone="peach" />
        <Stat icon={Clock3} label="Đang chờ" value={data ? pending : '—'} caption="Đang xử lý hoặc chờ xử lý" tone="gold" />
      </div>

      <div className="chart-grid">
        <div className="panel chart-panel">
          <div className="panel-heading"><div><h3>Phân bố theo nhóm bệnh</h3><p>Số lượt có kết quả phân loại</p></div><span className="soft-tag">4 NHÓM</span></div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classCounts} margin={{ top: 12, right: 10, left: -24, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#edf0ed" />
                <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: '#87918b' }} interval={0} />
                <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#87918b' }} />
                <Tooltip />
                <Bar dataKey="count" name="Lượt phân tích" radius={[5, 5, 0, 0]} barSize={34}>
                  {classCounts.map((item) => <Cell key={item.key} fill={item.color} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="legend">{classCounts.map((item) => <span key={item.key}><i style={{ background: item.color }} />{item.label}</span>)}</div>
        </div>

        <div className="panel chart-panel">
          <div className="panel-heading"><div><h3>Lượt dùng mô hình</h3><p>Thống kê từ lịch sử phân tích</p></div><span className="chart-icon"><Activity size={17} /></span></div>
          <div className="chart-box">
            {modelCounts.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modelCounts} margin={{ top: 12, right: 10, left: -24, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#edf0ed" />
                  <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: '#87918b' }} />
                  <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#87918b' }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Lượt phân tích" fill="#72947f" radius={[5, 5, 0, 0]} barSize={40} />
                </BarChart>
              </ResponsiveContainer>
            ) : <div className="chart-empty">Chưa có lượt phân tích gắn với mô hình.</div>}
          </div>
          <div className="chart-caption"><span><i className="live-dot" />Số liệu từ cơ sở dữ liệu</span></div>
        </div>
      </div>

      <div className="panel recent-panel">
        <div className="panel-heading"><div><h3>Phân tích gần đây</h3><p>Các lượt phân tích mới nhất trong hồ sơ của bạn</p></div><button className="text-button" onClick={() => onNavigate('reports')}>Xem báo cáo <ArrowUpRight size={15} /></button></div>
        <div className="table-scroll">
          <table><thead><tr><th>MÃ CA</th><th>BỆNH NHÂN</th><th>NHÓM DỰ ĐOÁN</th><th>TRẠNG THÁI</th><th>THỜI GIAN</th></tr></thead>
            <tbody>{(data?.recent_analyses ?? []).map((row, index) => <tr key={row.id}>
              <td className="mono">AN-{String(row.id).padStart(4, '0')}</td>
              <td><div className="patient-cell"><span className={`tiny-avatar tint-${index % 4}`}>{(row.patient_name || 'B').slice(0, 1)}</span><span><b>{row.patient_name || 'Hồ sơ bệnh nhân'}</b><small>{row.patient_code || '—'}</small></span></div></td>
              <td>{row.predicted_class ? <span className="class-chip">{row.predicted_class}</span> : <span className="muted">Chưa có kết quả</span>}</td>
              <td><Status value={row.analysis_status} /></td>
              <td>{new Date(row.created_at).toLocaleDateString('vi-VN')}</td>
            </tr>)}</tbody>
          </table>
          {loading && <div className="empty-state">Đang tải dữ liệu…</div>}
          {!loading && !error && data?.recent_analyses.length === 0 && <div className="empty-state">Chưa có lượt phân tích. Tạo hồ sơ và tải ảnh để bắt đầu.</div>}
        </div>
      </div>
    </div>
  );
}

function Status({ value }: { value: string }) {
  const labels: Record<string, string> = { completed: 'Hoàn tất', needs_review: 'Cần xem lại', pending: 'Đang chờ', processing: 'Đang xử lý', failed: 'Thất bại' };
  const tone = value === 'completed' ? 'done' : value === 'failed' ? 'failed' : value === 'needs_review' ? 'review' : 'pending';
  return <span className={`status ${tone}`}><i />{labels[value] ?? value}</span>;
}

function Stat({ icon: Icon, label, value, caption, tone }: { icon: typeof Users; label: string; value: string | number; caption: string; tone: string }) {
  return <div className="stat-card"><div className="stat-top"><div className={`stat-icon ${tone}`}><Icon size={19} /></div><span className="stat-kicker">CD4</span></div><div className="stat-value">{value}</div><div className="stat-label">{label}</div><div className="stat-foot"><span>{caption}</span></div></div>;
}
