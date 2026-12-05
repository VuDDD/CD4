import { useState } from 'react';
import { Activity, ChartNoAxesColumn, FileText, LogOut, Menu, ShieldCheck, Users, X, ChevronRight, LoaderCircle } from 'lucide-react';
import { useAuth } from './context/AuthContext';
import { Dashboard } from './pages/Dashboard';
import { Patients } from './pages/Patients';
import { AnalysisStudio } from './pages/AnalysisStudio';
import { Reports } from './pages/Reports';
import { Admin } from './pages/Admin';
import { Login } from './pages/Login';

export type Page = 'dashboard' | 'patients' | 'analysis' | 'reports' | 'admin';
const navItems: [Page, string, typeof Activity][] = [
  ['dashboard', 'Tổng quan', ChartNoAxesColumn], ['patients', 'Bệnh nhân', Users],
  ['analysis', 'Phân tích AI', Activity], ['reports', 'Báo cáo', FileText], ['admin', 'Quản trị', ShieldCheck],
];

export default function App() {
  const { user, loading, logout } = useAuth();
  const [page, setPage] = useState<Page>('dashboard');
  const [menu, setMenu] = useState(false);
  if (loading) return <div className="loading-screen"><LoaderCircle className="spin" /> Đang tải không gian làm việc…</div>;
  if (!user) return <Login />;
  const visibleItems = navItems.filter(([id]) => id !== 'admin' || user.role === 'admin');
  return <div className="app-shell">
    <aside className={`sidebar ${menu ? 'open' : ''}`}>
      <div className="brand"><div className="brand-mark"><Activity size={21} /></div><span>derma<span className="brand-light">sight</span><small>CLINICAL WORKSPACE</small></span><button className="icon-button mobile-close" onClick={() => setMenu(false)}><X /></button></div>
      <div className="workspace-label">KHÔNG GIAN LÀM VIỆC</div>
      <nav>{visibleItems.map(([id, label, Icon]) => <button key={id} className={`nav-link ${page === id ? 'active' : ''}`} onClick={() => { setPage(id); setMenu(false); }}><Icon size={19} /><span>{label}</span></button>)}</nav>
      <div className="sidebar-bottom"><div className="privacy-note"><ShieldCheck size={18} /><div><b>Dữ liệu được bảo vệ</b><span>Phiên làm việc bảo mật</span></div></div><button className="user-card" onClick={logout}><div className="avatar">{user.username.slice(0, 1).toUpperCase()}</div><div className="user-info"><b>{user.username}</b><span>{user.role === 'admin' ? 'Quản trị viên' : 'Bác sĩ'}</span></div><LogOut size={17} /></button></div>
    </aside>
    <main className="main-area"><header className="topbar"><button className="icon-button mobile-menu" onClick={() => setMenu(true)}><Menu /></button><div className="breadcrumbs">Không gian làm việc <ChevronRight size={14} /><b>{visibleItems.find(x => x[0] === page)?.[1]}</b></div><div className="top-actions"><span className="live-dot" /> <span>Hệ thống hoạt động</span><div className="top-avatar">{user.username.slice(0, 1).toUpperCase()}</div></div></header>
      <section className="page-area">{page === 'dashboard' ? <Dashboard onNavigate={setPage} /> : page === 'patients' ? <Patients /> : page === 'analysis' ? <AnalysisStudio /> : page === 'admin' && user.role === 'admin' ? <Admin /> : <Reports />}</section>
      <footer className="footer"><span>DermaSight <span className="muted">· Hệ thống hỗ trợ quyết định lâm sàng</span></span><span className="footer-right"><ShieldCheck size={14} /> Hỗ trợ bác sĩ · Không thay thế chẩn đoán chuyên môn</span></footer>
    </main>
  </div>;
}
