"""Portable observational resource recording. Missing measurements remain null."""
import os,sys,time,json,csv,threading,platform,statistics,math,ctypes
from pathlib import Path

def rss_bytes():
 try:
  import psutil
  return psutil.Process().memory_info().rss,'psutil_current_process'
 except ImportError:pass
 try:
  if sys.platform.startswith('linux'):
   return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE'),'proc_statm_current_process'
  if os.name=='nt':
   from ctypes import wintypes
   class Counters(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
   k=ctypes.WinDLL('kernel32',use_last_error=True);p=ctypes.WinDLL('psapi',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE;p.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];c=Counters();c.cb=ctypes.sizeof(c)
   if p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(c),c.cb):return c.WorkingSetSize,'windows_working_set_current_process'
 except Exception:pass
 return None,'unavailable'
def total_ram():
 try:
  import psutil
  return psutil.virtual_memory().total
 except ImportError:pass
 try:
  if sys.platform.startswith('linux'):return os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
  if os.name=='nt':
   class Mem(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended']]
   m=Mem();m.length=ctypes.sizeof(m)
   if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):return m.total_phys
 except Exception:pass
 return None
class Recorder:
 def __init__(self,out,interval=.1):
  self.out=Path(out);self.interval=interval;self.rows=[];self.active={};self.lock=threading.RLock();self.stop=threading.Event();self.started=time.perf_counter();self.initial_rss,self.rss_method=rss_bytes();self.thread=threading.Thread(target=self._sample,daemon=True);self.thread.start()
 def _sample(self):
  while not self.stop.wait(self.interval):
   r,_=rss_bytes()
   if r is not None:
    with self.lock:
     for a in self.active.values():a['peak']=max(a['peak'] or 0,r);a['samples']+=1
 def cuda(self):
  t=sys.modules.get('torch')
  return t if t is not None and t.cuda.is_available() else None
 def call(self,phase,fn,*,count=None,unit=None,cuda_peak=False,**tags):
  t=self.cuda()
  if t:t.cuda.synchronize()
  if t and cuda_peak:t.cuda.reset_peak_memory_stats()
  r0,_=rss_bytes();token=object()
  with self.lock:self.active[token]={'peak':r0,'samples':1 if r0 is not None else 0}
  start=time.perf_counter();cpu=time.process_time();success=False
  try:result=fn();success=True;return result
  finally:
   if t:t.cuda.synchronize()
   elapsed=time.perf_counter()-start;cpu_elapsed=time.process_time()-cpu;r1,_=rss_bytes()
   with self.lock:
    sampled=self.active.pop(token)
   peak=max([v for v in [sampled['peak'],r1] if v is not None],default=None)
   self.rows.append({'phase':phase,'tags_json':json.dumps(tags,sort_keys=True),'success':success,'wall_seconds':elapsed,'cpu_seconds':cpu_elapsed,'cpu_percent_one_core_basis':100*cpu_elapsed/elapsed if elapsed else None,'count':count,'unit':unit,'throughput_per_second':count/elapsed if count is not None and elapsed else None,'rss_start_bytes':r0,'rss_end_bytes':r1,'rss_sampled_peak_bytes':peak,'rss_peak_increase_over_start_bytes':max(0,peak-r0) if peak is not None and r0 is not None else None,'rss_samples':sampled['samples']+(r1 is not None),'cuda_peak_allocated_bytes':t.cuda.max_memory_allocated() if t and cuda_peak else None,'cuda_peak_reserved_bytes':t.cuda.max_memory_reserved() if t and cuda_peak else None,'energy_joules':None,'flops':None})
 def repeat(self,phase,fn,*,warmups=2,repeats=5,count=None,unit=None,**tags):
  for _ in range(warmups):fn()
  for rep in range(repeats):self.call(phase,fn,count=count,unit=unit,cuda_peak=True,repetition=rep,regime='warm_repeated_same_workload',**tags)
 def finish(self):
  self.stop.set();self.thread.join(timeout=2)
  t=self.cuda();gpu=None
  if t:
   p=t.cuda.get_device_properties(t.cuda.current_device());gpu={'name':p.name,'total_memory_bytes':p.total_memory,'torch':t.__version__,'cuda_runtime':t.version.cuda,'cudnn':t.backends.cudnn.version()}
  driver=None
  try:
   import subprocess
   driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version,name,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=5,check=True).stdout.strip()
  except Exception:pass
  packages={}
  import importlib.metadata as im
  for n in ['numpy','scipy','scikit-learn','torch','sentence-transformers','transformers','huggingface-hub','psutil']:
   try:packages[n]=im.version(n)
   except im.PackageNotFoundError:packages[n]=None
  env={'python':sys.version,'platform':platform.platform(),'cpu_description':platform.processor() or None,'logical_cpus':os.cpu_count(),'total_ram_bytes':total_ram(),'gpu':gpu,'nvidia_driver_device_summary':driver,'torch_cpu_threads':sys.modules['torch'].get_num_threads() if 'torch' in sys.modules else None,'thread_environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},'packages':packages,'rss_method':self.rss_method,'sampling_interval_seconds':self.interval,'observer_wall_seconds':time.perf_counter()-self.started,'energy_status':'not_measured_no_energy_instrument','flops_status':'not_measured_no_operator_profiler','limitations':['RSS is current process only, sampled; brief peaks between samples may be missed.','CUDA peaks measure PyTorch allocator only, not total board VRAM or other applications.','CPU percent uses one core=100 percent and can exceed 100 on multithreaded workloads.','Phase timings synchronize CUDA when available and include monitor overhead.','Nested phase timings overlap: do not add them to estimate end-to-end runtime.','Warm benchmark repeats identical selected texts; not cold-start or single-query service latency.','No isolated energy, FLOPs, GPU utilization or retrospective graph-construction cost is claimed.']}
  (self.out/'resource_environment.json').write_text(json.dumps(env,indent=2))
  if self.rows:
   with (self.out/'resource_phases.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
  groups={}
  for r in self.rows:
   tags=json.loads(r['tags_json'])
   if 'repetition' not in tags:continue
   tags.pop('repetition');k=(r['phase'],json.dumps(tags,sort_keys=True));groups.setdefault(k,[]).append(r)
  summaries=[]
  for (phase,tags),rr in groups.items():
   v=sorted(r['wall_seconds'] for r in rr);n=len(v);idx=.95*(n-1);lo=int(idx);hi=min(n-1,lo+1);p95=v[lo]+(idx-lo)*(v[hi]-v[lo]);count=rr[0]['count']
   summaries.append({'phase':phase,'tags_json':tags,'repeats':n,'median_seconds':statistics.median(v),'p95_seconds':p95,'min_seconds':min(v),'max_seconds':max(v),'sample_stdev_seconds':statistics.stdev(v) if n>1 else None,'count_per_repeat':count,'unit':rr[0]['unit'],'aggregate_throughput_per_second':count*n/sum(v) if count is not None else None,'latency_scope':'whole_selected_workload_not_individual_query'})
  (self.out/'resource_benchmarks.json').write_text(json.dumps(summaries,indent=2))
