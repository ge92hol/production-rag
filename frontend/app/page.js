"use client";

import { useEffect, useState } from "react";
import CitationPanel from "../components/CitationPanel";
import Documents from "../components/Documents";
import ResultView from "../components/ResultView";
import { ask, getConfig, getHealth, MODE_LABELS } from "../lib/api";

const pct = (v) => (v === null || v === undefined ? "n/a" : `${Math.round(v * 100)}%`);

function CompareSummary({ left, right }) {
  const ids = (r) => new Set(r.evidence.map((e) => e.chunk_id));
  const shared = [...ids(left)].filter((id) => ids(right).has(id)).length;
  const row = (label, f) => (
    <tr><th>{label}</th><td>{f(left)}</td><td>{f(right)}</td></tr>
  );
  const claims = (r) => r.citation_verification
    ? `${r.citation_verification.summary.supported}/${r.citation_verification.summary.total_claims}`
    : "—";
  return (
    <table className="compare-table">
      <thead><tr><th /><th>{MODE_LABELS[left.retrieval_mode]}</th><th>{MODE_LABELS[right.retrieval_mode]}</th></tr></thead>
      <tbody>
        {row("Status", (r) => r.status.replace("_", " "))}
        {row("Composite confidence", (r) => pct(r.confidence.composite))}
        {row("Retrieval / citation / completeness", (r) => {
          const c = r.confidence.components;
          return `${pct(c.retrieval)} / ${pct(c.citation_support)} / ${pct(c.completeness)}`;
        })}
        {row("Claims supported", claims)}
        {row("Chunks cited", (r) => r.evidence.filter((e) => e.cited).map((e) => `[${e.ref}]`).join(" ") || "—")}
        {row("Top source", (r) => r.evidence[0] ? `${r.evidence[0].source_document}` : "—")}
        {row("Latency", (r) => `${(r.latency_ms / 1000).toFixed(1)} s`)}
      </tbody>
      <tfoot><tr><td colSpan={3} className="muted small">
        {shared} of {left.evidence.length} retrieved chunks are shared by both modes.
      </td></tr></tfoot>
    </table>
  );
}

export default function Home() {
  const [config, setConfig] = useState(null);
  const [health, setHealth] = useState(null);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("hybrid_rerank");
  const [correction, setCorrection] = useState(true);
  const [loading, setLoading] = useState(null); // "ask" | "compare"
  const [results, setResults] = useState([]);    // one result, or two when comparing
  const [error, setError] = useState(null);
  const [selection, setSelection] = useState(null);

  useEffect(() => {
    getConfig().then((c) => {
      setConfig(c);
      setMode(c.default_retrieval_mode);
      setCorrection(c.correction_default);
    }).catch((e) => setError(e.message));
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  async function run(kind) {
    if (!question.trim()) {
      setError("Enter a question.");
      return;
    }
    setLoading(kind);
    setError(null);
    setSelection(null);
    try {
      if (kind === "compare") {
        // Same pipeline, two retrieval settings: dense-only vs the selected hybrid variant.
        const hybridMode = mode === "dense" ? "hybrid" : mode;
        setResults(await Promise.all([
          ask(question, "dense", correction),
          ask(question, hybridMode, correction),
        ]));
      } else {
        setResults([await ask(question, mode, correction)]);
      }
    } catch (e) {
      setResults([]);
      setError(e.message);
    } finally {
      setLoading(null);
      getHealth().then(setHealth).catch(() => {});
    }
  }

  const onCite = (item, itemMode) => setSelection({ item, mode: itemMode });

  return (
    <main className={selection ? "with-panel" : ""}>
      <header>
        <h1>Prod_RAG</h1>
        <p className="muted">
          Hybrid search RAG · dense + BM25 · RRF · cross-encoder reranking · corrective retrieval ·
          grounded citations · citation verification · confidence
        </p>
        {health && (
          <p className="small">
            <span className={`badge ${health.status === "ok" ? "ok" : "warn"}`}>API {health.status}</span>{" "}
            index {health.index.chroma_chunks} chunks{health.index.in_sync ? "" : " (Chroma/BM25 out of sync)"} ·
            LLM gateway {health.llm_gateway_reachable ? "reachable" : "unreachable"}
            {config && ` · ${config.embedding_model} · ${config.reranker_model}`}
          </p>
        )}
      </header>

      <div className="layout">
        <Documents config={config} />

        <section className="card main">
          <h2>Ask</h2>
          <form onSubmit={(e) => { e.preventDefault(); run("ask"); }} className="stack">
            <textarea
              rows={3}
              value={question}
              placeholder="e.g. During a SEV-1 incident, can I roll back a deployment, who has to approve it, and when is the postmortem due?"
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run("ask");
              }}
            />
            <div className="row wrap">
              <label className="row">
                Retrieval
                <select value={mode} onChange={(e) => setMode(e.target.value)}>
                  {(config?.retrieval_modes || Object.keys(MODE_LABELS)).map((m) => (
                    <option key={m} value={m}>{MODE_LABELS[m] || m}</option>
                  ))}
                </select>
              </label>
              <label className="row">
                <input type="checkbox" checked={correction} onChange={(e) => setCorrection(e.target.checked)} />
                Corrective retrieval
              </label>
              <button type="submit" disabled={!!loading}>{loading === "ask" ? "Answering…" : "Ask"}</button>
              <button type="button" className="secondary" disabled={!!loading} onClick={() => run("compare")}>
                {loading === "compare" ? "Comparing…" : `Compare dense vs ${mode === "dense" ? "hybrid" : MODE_LABELS[mode].toLowerCase()}`}
              </button>
            </div>
          </form>
          {loading && <p className="muted small">Retrieving, generating and verifying citations… (usually 10–60 s)</p>}
          {error && <p className="error">{error}</p>}

          {results.length === 2 && <CompareSummary left={results[0]} right={results[1]} />}
          <div className={results.length === 2 ? "compare" : ""}>
            {results.map((r) => <ResultView key={r.retrieval_mode} result={r} onCite={onCite} />)}
          </div>
        </section>
      </div>

      {selection && <CitationPanel selection={selection} onClose={() => setSelection(null)} />}
    </main>
  );
}
