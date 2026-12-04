import axios from 'axios';
export const api=axios.create({baseURL:import.meta.env.VITE_API_URL||'',timeout:30000});
api.interceptors.request.use(config=>{const token=localStorage.getItem('skin_token');if(token)config.headers.Authorization=`Bearer ${token}`;return config;});
api.interceptors.response.use(r=>r,e=>{if(e.response?.status===401){localStorage.removeItem('skin_token');window.dispatchEvent(new Event('auth-expired'));}return Promise.reject(e);});
export function errorMessage(error:unknown){if(axios.isAxiosError(error)){const d=error.response?.data?.detail;if(Array.isArray(d))return d.map((x:any)=>`${x.loc?.slice(-1)[0]||'Giá trị'}: ${x.msg}`).join(' · ');return d||'Không kết nối được máy chủ. Hãy kiểm tra backend.';}return 'Đã xảy ra lỗi. Vui lòng thử lại.';}
export async function download(path:string,name:string){const res=await api.get(path,{responseType:'blob'});const url=URL.createObjectURL(res.data);const a=document.createElement('a');a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();window.setTimeout(()=>URL.revokeObjectURL(url),1000);}
