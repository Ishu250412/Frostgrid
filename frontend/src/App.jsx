import { useEffect, useRef, useState } from 'react';
import { Activity, CalendarClock, LayoutDashboard, RefreshCw, Scale, ScrollText } from 'lucide-react';
import Sidebar from './components/Sidebar.jsx';
import TopBar from './components/TopBar.jsx';
import Overview from './pages/Overview.jsx';
import ForecastSchedule from './pages/ForecastSchedule.jsx';
import Appliances from './pages/Appliances.jsx';
import Replanning from './pages/Replanning.jsx';
import Benchmark from './pages/Benchmark.jsx';
import DecisionLog from './pages/DecisionLog.jsx';
import { API_BASE_URL, FACILITY_ID, USE_MOCK, getBenchmark, getScenario, listScenarios } from './api.js';

const PAGES = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'schedule', label: 'Forecast & Schedule', icon: Activity },
  { key: 'appliances', label: 'Appliances', icon: CalendarClock },
  { key: 'replanning', label: 'Replanning', icon: RefreshCw },
  { key: 'benchmark', label: 'Benchmark', icon: Scale },
  { key: 'log', label: 'Decision log', icon: ScrollText },
];

function errorText(err) {
  if (!err) return '';
  return err.response ? `${err.message} (${err.config?.url ?? 'request'})` : err.message ?? String(err);
}

export default function App() {
  const [page, setPage] = useState('overview');
  const [navOpen, setNavOpen] = useState(false);
  const [scenarios, setScenarios] = useState([]);
  const [scenarioId, setScenarioId] = useState(null);
  const [scenario, setScenario] = useState(null);
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([listScenarios(), getBenchmark()])
      .then(([list, bench]) => {
        if (cancelled) return;
        setScenarios(list);
        setBenchmark(bench);
        setScenarioId(list.find((s) => s.id === 'normal')?.id ?? list[0]?.id ?? null);
        if (!list.length) setLoading(false);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(errorText(err));
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!scenarioId) return undefined;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getScenario(scenarioId)
      .then((data) => {
        if (!cancelled) setScenario(data);
      })
      .catch((err) => {
        if (!cancelled) setError(errorText(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [scenarioId]);

  const contentRef = useRef(null);

  // Start every page (and every scenario) at the top instead of keeping the old scroll offset.
  useEffect(() => {
    if (contentRef.current) contentRef.current.scrollTop = 0;
    window.scrollTo(0, 0);
  }, [page, scenarioId]);

  const pageMeta = PAGES.find((p) => p.key === page) ?? PAGES[0];
  const primary = scenario?.runs?.[scenario.primaryKey];
  const facilityId = primary?.forecast?.facility_id ?? FACILITY_ID;

  function selectPage(key) {
    setPage(key);
    setNavOpen(false);
  }

  function renderPage() {
    if (page === 'benchmark') return <Benchmark benchmark={benchmark} />;
    if (!scenario) return null;
    const k = scenario.id;
    switch (page) {
      case 'schedule':
        return <ForecastSchedule key={k} scenario={scenario} />;
      case 'appliances':
        return <Appliances key={k} scenario={scenario} />;
      case 'replanning':
        return <Replanning key={k} scenario={scenario} scenarios={scenarios} onScenarioChange={setScenarioId} />;
      case 'log':
        return <DecisionLog key={k} scenario={scenario} />;
      default:
        return <Overview key={k} scenario={scenario} />;
    }
  }

  return (
    <div className="min-h-screen bg-frost-bg">
      <Sidebar
        pages={PAGES}
        current={page}
        onSelect={selectPage}
        open={navOpen}
        onClose={() => setNavOpen(false)}
        dataModeLabel={USE_MOCK ? 'Mock JSON (src/mock)' : `API: ${API_BASE_URL}`}
      />
      <div ref={contentRef} className="lg:pl-64">
        <TopBar
          facilityId={facilityId}
          pageLabel={pageMeta.label}
          simulated={scenario?.source === 'simulation'}
          scenarios={scenarios}
          scenarioId={scenarioId}
          onScenarioChange={setScenarioId}
          onOpenNav={() => setNavOpen(true)}
        />
        <main className="mx-auto max-w-[1600px] space-y-5 px-4 py-5 sm:px-6">
          {error && (
            <div role="alert" className="rounded-2xl bg-frost-alert/15 p-4 text-sm text-frost-text ring-1 ring-frost-alert/50">
              <span className="font-semibold text-frost-alert">Could not load data: </span>
              {error}
            </div>
          )}
          {loading && !scenario && <p className="text-sm text-frost-muted">Loading…</p>}
          {renderPage()}
        </main>
      </div>
    </div>
  );
}
