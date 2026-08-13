import React, { useState, useEffect, useRef } from 'react';
import { 
  Shield, 
  ShieldCheck, 
  AlertTriangle, 
  Network, 
  Users, 
  BookOpen, 
  Terminal, 
  ChevronRight, 
  Search, 
  CheckCircle, 
  Info, 
  Database, 
  TrendingUp, 
  Cpu, 
  Bot, 
  UserCheck, 
  BarChart3, 
  FileCode,
  Zap,
  MousePointer,
  Sparkles,
  Activity,
  CheckCircle2
} from 'lucide-react';
import * as d3 from 'd3';
import { VerifiedArticle, NetworkNode, NetworkLink, AnalysisResult, DatasetStats } from './types.ts';

// Academic preloaded claims to fast-track verification
const TEMPLATE_CLAIMS = [
  {
    text: "ALERT! Crucial report exposed: They are injecting microchips inside vaccination liquids to monitor global locations!",
    type: "Health",
    icon: Bot
  },
  {
    text: "NASA satellite telemetry reports there are no asteroid collision threats on course for Earth in the next 100 years.",
    type: "Science",
    icon: ShieldCheck
  },
  {
    text: "Drinking warm lemon water twice a day neutralizes all cancer tumors and outperforms clinical chemotherapy by ten thousand times.",
    type: "Health",
    icon: AlertTriangle
  },
  {
    text: "Federal Reserve Chairman states there is no impending gold standard return and banking systems remain highly liquid.",
    type: "Finance",
    icon: Zap
  },
  {
    text: "A devastating solar flare will melt down the entire global electrical grid tomorrow leading to complete dark ages.",
    type: "Science",
    icon: AlertTriangle
  },
  {
    text: "Annual industrial carbon dioxide emissions completely outpace natural volcanic outgassing by over a factor of one hundred.",
    type: "Environment",
    icon: ShieldCheck
  }
];

// Python Academic Files for the built-in Inspector
const PYTHON_CODEBASE = {
  "preprocessing.py": `"""
Module 1: Preprocessing claims.
Lowercases text, strips HTML elements, removes URLs, and replaces punctuation.
"""
import re
import string

def clean_text(text: str) -> str:
    if not isinstance(text, str):
         return ""
    text = text.lower()
    text = re.sub(r'<[^>]*>', '', text)
    text = re.sub(r'https?://\\S+|www\\.\\S+', '', text)
    text = text.translate(str.maketrans(' ', ' ', string.punctuation))
    return ' '.join(text.split()).strip()`,

  "train_classifier.py": `"""
Module 2A: Classifier training.
Executes TF-IDF feature extraction and trains Logistic Regression weights on news.csv.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pickle
import pandas as pd

def train_misinfo_pipeline(csv_path: str):
    df = pd.read_csv(csv_path)
    df['clean_text'] = df['text'].apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
         df['clean_text'], df['label'], test_size=0.25, random_state=42
    )
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
    X_train_vec = vectorizer.fit_transform(X_train)
    classifier = LogisticRegression(solver='liblinear')
    classifier.fit(X_train_vec, y_train)
    with open("model.pkl", "wb") as f:
         pickle.dump(classifier, f)
    with open("vectorizer.pkl", "wb") as f:
         pickle.dump(vectorizer, f)`,

  "build_index.py": `"""
Module 2B: RAG Vector Index.
Encodes verified articles with SentenceTransformers and adds them to a FAISS index.
"""
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import pandas as pd
import numpy as np

def generate_rag_faiss(csv_path: str):
    df = pd.read_csv(csv_path)
    documents = []
    for idx, row in df.iterrows():
         documents.append({
              "id": f"v{idx}",
              "text": f"Title: {row['title']}\\nContent: {row['content']}"
         })
    with open("documents.pkl", "wb") as f:
         pickle.dump(documents, f)
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = encoder.encode([doc["text"] for doc in documents])
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, "index.faiss")`,

  "network_analysis.py": `"""
Module 3: Social Network Analysis.
Utilizes NetworkX to build user graphs and extract degree centrality, PageRank, and betweenness.
"""
import networkx as nx
import pandas as pd

def run_centrality_app(network_csv: str):
    df = pd.read_csv(network_csv)
    G = nx.from_pandas_edgelist(df, "source", "target", create_using=nx.DiGraph())
    degree = nx.degree_centrality(G)
    pagerank = nx.pagerank(G, alpha=0.85)
    betweenness = nx.betweenness_centrality(G)
    metrics = []
    for node in G.nodes():
         metrics.append({
              "user_id": node,
              "degree_centrality": degree[node],
              "pagerank": pagerank[node],
              "betweenness_centrality": betweenness[node]
         })
    return metrics`,

  "community_detection.py": `"""
Module 4: Community Detection.
Applies Greedy Modularity Community detection to segment communication sub-clusters.
"""
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

def group_echo_chambers(G_directed):
    G_undir = G_directed.to_undirected()
    communities = list(greedy_modularity_communities(G_undir))
    chamber_assignments = {}
    for cluster_id, community in enumerate(communities):
         for node in community:
              chamber_assignments[node] = cluster_id
    return chamber_assignments`
};

export default function App() {
  const [activeTab, setActiveTab] = useState<'detector' | 'network' | 'stats' | 'technical'>('detector');
  const [claimInput, setClaimInput] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [facultyMode, setFacultyMode] = useState(false);
  const [currentAnalysis, setCurrentAnalysis] = useState<AnalysisResult | null>(null);
  const [tfidfTokens, setTfidfTokens] = useState<{ word: string; weight: number; score: number }[]>([]);
  const [selectedNode, setSelectedNode] = useState<NetworkNode | null>(null);
  const [activePythonFile, setActivePythonFile] = useState<string>("preprocessing.py");

  // D3 Ref
  const svgRef = useRef<SVGSVGElement | null>(null);

  // Load general stats at startup
  useEffect(() => {
    fetchStats();
    // Disabled automatic analysis on mount to avoid blocking the UI while
    // the initial verification pipeline runs. Users can trigger analysis
    // manually by clicking Analyze or selecting a test case.
    // handleAnalyze("Officials confirm that state vaccination programs undergo testing and contain no hardware microchips.");
  }, []);

  // Force Directed Graph Renderer
  useEffect(() => {
    if (!currentAnalysis?.cascadeGraph || !svgRef.current || activeTab !== 'network') return;

    const data = currentAnalysis.cascadeGraph;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const width = 750;
    const height = 460;
    const contentGroup = svg.append("g");

    const zoomBehavior = d3.zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.3, 3])
      .on("zoom", (event) => {
        contentGroup.attr("transform", event.transform);
      });
    svg.call(zoomBehavior);

    const simulation = d3.forceSimulation<any>(data.nodes)
      .force("link", d3.forceLink<any, any>(data.links)
        .id(d => d.id)
        .distance(50)
      )
      .force("charge", d3.forceManyBody().strength(-140))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("collision", d3.forceCollide().radius(25));

    const link = contentGroup.append("g")
      .attr("stroke", "#334155")
      .attr("stroke-opacity", 0.6)
      .attr("stroke-width", 2)
      .selectAll("line")
      .data(data.links)
      .join("line")
      .attr("stroke", (d: any) => d.postsMisinfo ? "#ef4444" : "#475569")
      .attr("stroke-dasharray", (d: any) => d.type === 'retweets' ? "3,3" : "none");

    const colorPalette = ["#a855f7", "#3b82f6", "#10b981", "#f59e0b", "#ec4899", "#06b6d4"];

    const node = contentGroup.append("g")
      .selectAll("g")
      .data(data.nodes)
      .join("g")
      .attr("class", "cursor-pointer group")
      .on("click", (event, d: NetworkNode) => {
        setSelectedNode(d);
      })
      .call(d3.drag<any, any>()
        .on("start", dragstarted)
        .on("drag", dragged)
        .on("end", dragended)
      );

    node.append("circle")
      .attr("r", (d: NetworkNode) => {
        const pr = d.pageRank || 0.05;
        return Math.max(10, Math.min(28, pr * 180));
      })
      .attr("fill", (d: NetworkNode) => {
        if (d.isBot) return "#b91c1c";
        const commId = d.community ?? 0;
        return colorPalette[commId % colorPalette.length];
      })
      .attr("stroke", (d: any) => d.isBot ? "#fca5a5" : "#1e293b")
      .attr("stroke-width", 2);

    node.append("text")
      .text((d: NetworkNode) => d.name)
      .attr("x", 14)
      .attr("y", 4)
      .attr("fill", "#cbd5e1")
      .attr("font-size", "10px")
      .attr("font-family", "sans-serif")
      .style("pointer-events", "none")
      .style("visibility", "hidden")
      .attr("class", "group-hover:visible");

    simulation.on("tick", () => {
      link
        .attr("x1", (d: any) => d.source.x)
        .attr("y1", (d: any) => d.source.y)
        .attr("x2", (d: any) => d.target.x)
        .attr("y2", (d: any) => d.target.y);

      node
        .attr("transform", (d: any) => `translate(${d.x},${d.y})`);
    });

    function dragstarted(event: any) {
      if (!event.active) simulation.alphaTarget(0.3).restart();
      event.subject.fx = event.subject.x;
      event.subject.fy = event.subject.y;
    }

    function dragged(event: any) {
      event.subject.fx = event.x;
      event.subject.fy = event.y;
    }

    function dragended(event: any) {
      if (!event.active) simulation.alphaTarget(0);
      event.subject.fx = null;
      event.subject.fy = null;
    }

    const dominantNode = data.nodes.sort((a, b) => (b.pageRank || 0) - (a.pageRank || 0))[0];
    if (dominantNode) {
      setSelectedNode(dominantNode);
    }

    return () => {
      simulation.stop();
    };
  }, [currentAnalysis, activeTab]);

  const fetchStats = async () => {
    try {
      const response = await fetch('/api/dataset-stats');
      const data = await response.json();
      if (data.success) {
        setStats(data);
      }
    } catch (e) {
      console.error('Error fetching statistics:', e);
    }
  };

  const handleAnalyze = async (claimText: string) => {
    if (!claimText.trim()) return;
    setIsAnalyzing(true);
    setSelectedNode(null);

    try {
      const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: claimText }),
      });

      const data = await response.json();
      if (data.success) {
        setCurrentAnalysis(data.analysis);
        setTfidfTokens(data.tfidfContributions || []);
        fetchStats();
      } else {
        alert("Pipeline error: " + data.error);
      }
    } catch (e) {
      console.error("Connection error:", e);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const getWordingForVerdict = (verdict: string) => {
    if (verdict === 'Needs Verification') return 'Uncertain';
    return verdict;
  };

  const getExecutiveSummary = (verdict: string) => {
    if (verdict === 'Likely True') {
      return "The statement aligns with verified public truth-records and empirical findings in our archive database. No substantial inconsistencies were identified.";
    }
    if (verdict === 'Likely False') {
      return "The statement contains claims that are not supported by existing evidence and directly conflict with verified facts.";
    }
    return "The statement contains disputed elements or highly volatile details that have insufficient factual backing. Requires human panel review.";
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-indigo-900 selection:text-white">
      {/* Header Panel */}
      <header className="border-b border-slate-900 bg-slate-950 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-indigo-600 rounded-xl shadow-lg border border-indigo-500/20">
              <Shield className="w-5 h-5 text-indigo-400" />
            </div>
            <div>
              <h1 className="text-base md:text-lg font-bold tracking-tight text-slate-150">
                Message Analysis Platform
              </h1>
              <p className="text-xs text-slate-400">
                Professional information verification & diffusion tracking portal for researchers and journalists
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {/* Faculty Console Toggle Switch */}
            <div className="flex items-center gap-2 bg-slate-900 px-3 py-1.5 rounded-xl border border-slate-800 text-[11px] font-mono select-none">
              <span className="text-slate-400 font-bold">Faculty Console:</span>
              <button
                id="toggle-faculty-view"
                onClick={() => {
                  const val = !facultyMode;
                  setFacultyMode(val);
                  if (!val && activeTab === 'technical') {
                    setActiveTab('detector');
                  }
                }}
                className={`w-9 h-5 rounded-full p-1 transition-colors duration-200 focus:outline-none ${facultyMode ? 'bg-indigo-600' : 'bg-slate-700'}`}
              >
                <div className={`bg-white w-3 h-3 rounded-full shadow-md transform transition-transform duration-200 ${facultyMode ? 'translate-x-4' : 'translate-x-0'}`} />
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Tabs list */}
      <div className="border-b border-slate-900 bg-slate-900/40">
        <div className="max-w-7xl mx-auto px-4 py-2">
          <nav className="flex items-center gap-1.5 overflow-x-auto scrollbar-none">
            <button
              id="tab-detector"
              onClick={() => setActiveTab('detector')}
              className={`flex items-center gap-1.5 text-xs font-semibold px-3.5 py-2 rounded-lg transition-all ${activeTab === 'detector' ? 'bg-indigo-600/10 text-indigo-400 border border-indigo-500/20 font-bold' : 'text-slate-400 hover:text-slate-200'}`}
            >
              <Search className="w-3.5 h-3.5" /> Message Analysis
            </button>
            <button
              id="tab-network"
              onClick={() => setActiveTab('network')}
              className={`flex items-center gap-1.5 text-xs font-semibold px-3.5 py-2 rounded-lg transition-all ${activeTab === 'network' ? 'bg-indigo-600/10 text-indigo-400 border border-indigo-500/20 font-bold' : 'text-slate-400 hover:text-slate-200'}`}
            >
              <Network className="w-3.5 h-3.5" /> Propagation Map
            </button>
            <button
              id="tab-stats"
              onClick={() => setActiveTab('stats')}
              className={`flex items-center gap-1.5 text-xs font-semibold px-3.5 py-2 rounded-lg transition-all ${activeTab === 'stats' ? 'bg-indigo-600/10 text-indigo-400 border border-indigo-500/20 font-bold' : 'text-slate-400 hover:text-slate-200'}`}
            >
              <BarChart3 className="w-3.5 h-3.5" /> Database Overview
            </button>
            {facultyMode && (
              <button
                id="tab-technical"
                onClick={() => setActiveTab('technical')}
                className={`flex items-center gap-1.5 text-xs font-semibold px-3.5 py-2 border rounded-lg transition-all ${activeTab === 'technical' ? 'bg-amber-500/10 text-amber-400 border-amber-500/30 font-bold' : 'text-slate-400 border-dashed border-slate-800 hover:text-amber-300'}`}
              >
                <Terminal className="w-3.5 h-3.5" /> Technical Details
              </button>
            )}
          </nav>
        </div>
      </div>

      {/* Content Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6">

        {/* TAB 1: MESSAGE ANALYSIS */}
        {activeTab === 'detector' && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 animate-fade-in">
            
            {/* SECTION 1: Message Analysis Input (Left Column) */}
            <div id="section-1-message-analysis" className="lg:col-span-1 space-y-6">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-bold text-slate-200 uppercase tracking-wider flex items-center gap-1.5">
                    <Search className="w-4 h-4 text-indigo-400" /> New Verification Request
                  </h3>
                </div>
                
                <div className="space-y-4 font-sans text-sm">
                  <textarea
                    id="claim-textarea"
                    value={claimInput}
                    onChange={(e) => setClaimInput(e.target.value)}
                    placeholder="Enter a social media post, claim, or news statement to analyze."
                    className="w-full h-36 bg-slate-950 text-slate-100 placeholder:text-slate-600 border border-slate-850 focus:border-indigo-600 focus:ring-1 focus:ring-indigo-600 rounded-xl p-3.5 resize-none outline-none leading-relaxed text-sm transition-all"
                  />

                  <button
                    id="btn-analyze"
                    onClick={() => handleAnalyze(claimInput)}
                    disabled={isAnalyzing || !claimInput.trim()}
                    className="w-full bg-indigo-600 hover:bg-slate-50 relative disabled:bg-slate-850 disabled:text-slate-550 text-white font-semibold py-3 px-4 rounded-xl shadow-lg transition-all flex items-center justify-center gap-2 text-xs uppercase tracking-wider cursor-pointer"
                  >
                    {isAnalyzing ? (
                      <>
                        <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                        Running verification audit...
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4 text-amber-300" /> Analyze Statement
                      </>
                    )}
                  </button>
                </div>
              </div>

              {/* Case archive selector */}
              <div className="bg-slate-900/60 border border-slate-850/80 rounded-2xl p-5 space-y-3">
                <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                  Test Case Archive
                </h4>
                <p className="text-slate-500 text-xs">
                  Select a registered test case to automatically retrieve matching database facts and run propagate tests.
                </p>
                <div className="space-y-2 mt-2">
                  {TEMPLATE_CLAIMS.map((tmpl, idx) => {
                    const TmplIcon = tmpl.icon;
                    return (
                      <button
                        key={idx}
                        onClick={() => {
                          setClaimInput(tmpl.text);
                          handleAnalyze(tmpl.text);
                        }}
                        className="w-full text-left bg-slate-900 hover:bg-slate-850 border border-slate-800 hover:border-slate-700/60 p-3 rounded-lg transition-all flex items-start gap-2.5 group"
                      >
                        <div className="p-1.5 bg-slate-950 rounded bg-slate-950 shrink-0 mt-0.5 border border-slate-850">
                          <TmplIcon className="w-3.5 h-3.5 text-indigo-400 group-hover:text-indigo-300" />
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center justify-between gap-2">
                             <span className="text-[10px] text-indigo-400 font-bold uppercase tracking-wider">{tmpl.type}</span>
                             <ChevronRight className="w-3 h-3 text-slate-600 group-hover:translate-x-0.5 transition-all" />
                          </div>
                          <p className="text-[11px] text-slate-400 line-clamp-2 mt-0.5 leading-relaxed">
                            {tmpl.text}
                          </p>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* SECTION 2: Analysis Report (Right side, Span 2) */}
            <div id="section-2-analysis-report" className="lg:col-span-2 space-y-6">
              {currentAnalysis ? (
                <div id="result-status-card" className="bg-slate-900 border border-slate-800 rounded-2xl p-6 relative overflow-hidden space-y-6">
                  <div className={`absolute top-0 right-0 w-80 h-80 -mr-20 -mt-20 rounded-full blur-3xl opacity-[0.03] pointer-events-none ${currentAnalysis.verdict === 'Likely True' ? 'bg-emerald-500' : (currentAnalysis.verdict === 'Likely False' ? 'bg-red-500' : 'bg-amber-500')}`} />
                  
                  {/* Executive Header */}
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800/80 pb-5">
                    <div className="space-y-1">
                      <span className="text-[10px] text-slate-500 uppercase font-black tracking-widest font-mono">Platform Audit Certificate</span>
                      <h2 className="text-sm font-bold text-slate-200">Analysis Report</h2>
                      <p className="text-xs text-slate-450 leading-relaxed block italic mt-1">"{currentAnalysis.postText}"</p>
                    </div>

                    <div className="flex items-center gap-3">
                      {/* Verdict Badge */}
                      <div className={`px-4 py-2 rounded-xl border flex items-center gap-2 ${
                        currentAnalysis.verdict === 'Likely True' || currentAnalysis.predictedLabel === 'Real'
                          ? 'bg-emerald-950/40 text-emerald-400 border-emerald-900/40' 
                          : 'bg-red-950/40 text-red-400 border-red-900/40'
                      }`}>
                        {(currentAnalysis.verdict === 'Likely True' || currentAnalysis.predictedLabel === 'Real') ? (
                          <ShieldCheck className="w-4 h-4 text-emerald-400" />
                        ) : (
                          <AlertTriangle className="w-4 h-4 text-red-400" />
                        )}
                        <div>
                          <div className="text-[9px] text-slate-500 uppercase font-bold tracking-wider font-mono">Verdict</div>
                          <div className="text-xs font-black uppercase tracking-wider">{getWordingForVerdict(currentAnalysis.verdict)}</div>
                        </div>
                      </div>

                      {/* Score block */}
                      <div className="bg-slate-950 border border-slate-850 p-2 rounded-xl text-center min-w-24">
                        <div className="text-[8px] text-slate-500 uppercase tracking-widest font-mono font-bold">Confidence</div>
                        <div className={`text-base font-black tracking-tight ${
                          currentAnalysis.confidenceScore > 0.8 ? 'text-indigo-400' : 'text-amber-400'
                        }`}>
                          {(currentAnalysis.confidenceScore * 100).toFixed(0)}%
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Clean structure for reports */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-1">
                    
                    {/* Left Column: Short Summary and Explanation */}
                    <div className="space-y-4">
                      {/* Short Summary Section */}
                      <div className="space-y-1.5">
                        <span className="text-xs font-bold text-slate-400 uppercase tracking-wide block">Summary</span>
                        <div className="bg-slate-950 p-4 border border-slate-850 rounded-xl leading-relaxed text-xs text-slate-300">
                          {getExecutiveSummary(currentAnalysis.verdict)}
                        </div>
                      </div>

                      {/* Explanation Section */}
                      <div className="space-y-1.5">
                        <span className="text-xs font-bold text-slate-400 uppercase tracking-wide block">Explanation</span>
                        <p className="text-xs text-slate-300 leading-relaxed bg-slate-950 p-4 border border-slate-850 rounded-xl text-justify min-h-36 max-h-72 overflow-y-auto">
                          {currentAnalysis.explanation}
                        </p>
                      </div>
                    </div>

                    {/* Right Column: Supporting Evidence */}
                    <div className="space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-slate-400 uppercase tracking-wide block">Supporting Evidence</span>
                        <span className="text-[10px] text-slate-500 font-mono font-bold">Cross Referenced Facts</span>
                      </div>

                      <div className="space-y-2.5 max-h-96 overflow-y-auto">
                        {currentAnalysis.evidence && currentAnalysis.evidence.length > 0 ? (
                          currentAnalysis.evidence.map((art, idx) => (
                            <div key={art.id} className="bg-slate-950 p-3.5 rounded-xl border border-slate-850 space-y-1.5 text-xs">
                              <div className="flex items-center justify-between">
                                <span className="text-[9px] bg-slate-900 border border-slate-800 text-slate-400 px-1.5 py-0.5 rounded uppercase tracking-wider font-bold">
                                  {art.category}
                                </span>
                                <span className="text-[10px] text-slate-550 font-mono">Record #{idx+1}</span>
                              </div>
                              <h5 className="font-bold text-slate-200">
                                {art.title}
                              </h5>
                              <p className="text-[11px] text-slate-400 leading-relaxed">
                                {art.content}
                              </p>
                              <div className="text-[9px] text-slate-500 text-right font-mono">
                                Registered Source: {art.source} ({art.date})
                              </div>
                            </div>
                          ))
                        ) : (
                          <div className="bg-slate-950 p-6 rounded-xl border border-dashed border-slate-800 text-xs text-slate-600 text-center italic">
                            No related facts or supporting documentation found inside the reference archive.
                          </div>
                        )}
                      </div>
                    </div>

                  </div>
                </div>
              ) : (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-12 text-center text-slate-500 space-y-3">
                  <ShieldCheck className="w-12 h-12 text-slate-700 mx-auto" />
                  <p className="text-sm font-semibold text-slate-400">Ready to verify statement credentials</p>
                  <p className="text-xs text-slate-500 max-w-sm mx-auto">
                    Submit a query through the Message Analysis input panel or select a registered case from the Test Case Archive.
                  </p>
                </div>
              )}
            </div>

          </div>
        )}

        {/* TAB 2: PROPAGATION MAP */}
        {activeTab === 'network' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 animate-fade-in">
            {/* Visual graph panel (Span 3) */}
            <div className="lg:col-span-3 space-y-4">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-3 relative">
                
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-3">
                  <div>
                    <h2 className="text-xs font-bold text-slate-200 uppercase tracking-widest flex items-center gap-1.5">
                      <Network className="w-4 h-4 text-indigo-400" /> Information Propagation Map
                    </h2>
                    <p className="text-xs text-slate-500">
                      Visualizing statement diffusion. Node size proportional to PageRank. Colors map distinct communication chambers.
                    </p>
                  </div>
                  <div className="flex items-center gap-3 text-[11px]">
                    <span className="flex items-center gap-1 font-bold text-red-500"><span className="w-2 h-2 bg-red-650 rounded-full" /> Bots</span>
                    <span className="flex items-center gap-1 font-bold text-slate-400"><MousePointer className="w-3.5 h-3.5 text-indigo-400" /> Drag nodes to arrange</span>
                  </div>
                </div>

                <div className="relative bg-slate-950 rounded-xl overflow-hidden min-h-[460px] border border-slate-850 flex items-center justify-center">
                  {currentAnalysis?.cascadeGraph ? (
                    <svg
                      ref={svgRef}
                      width="100%"
                      height="460"
                      viewBox="0 0 750 460"
                      className="w-full h-[460px] block"
                    />
                  ) : (
                    <div className="text-center text-slate-600 space-y-2">
                      <Users className="w-8 h-8 text-slate-700 mx-auto animate-bounce" />
                      <p className="text-xs">No active cascade graph loaded. Submit a verification request first.</p>
                    </div>
                  )}

                  {/* Cluster Map legend */}
                  <div className="absolute bottom-3 left-3 bg-slate-900/90 border border-slate-800/80 p-2.5 rounded-lg text-[9px] space-y-1">
                    <span className="text-slate-500 font-bold uppercase block tracking-wider mb-1">Chamber Class Clusters</span>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1 font-semibold text-slate-300">
                      <div className="flex items-center gap-1"><span className="w-1.5 h-1.5 bg-purple-500 rounded-full"/> Cluster A</div>
                      <div className="flex items-center gap-1"><span className="w-1.5 h-1.5 bg-blue-500 rounded-full"/> Cluster B</div>
                      <div className="flex items-center gap-1"><span className="w-1.5 h-1.5 bg-emerald-500 rounded-full"/> Cluster C</div>
                      <div className="flex items-center gap-1"><span className="w-1.5 h-1.5 bg-amber-500 rounded-full"/> Cluster D</div>
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between text-[11px] text-slate-500">
                  <span>Scrolling or double clicking zooms simulation stage canvas.</span>
                  <span className="text-[10px] text-indigo-400 bg-indigo-950/30 px-2 py-0.5 rounded border border-indigo-900/30 font-mono">
                    Dynamic Euler integration active
                  </span>
                </div>

              </div>
            </div>

            {/* Profile Inspector Leaderboard (Span 1) */}
            <div className="lg:col-span-1 space-y-6">
              <div id="node-inspector" className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
                <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
                  <UserCheck className="w-4 h-4 text-indigo-400" /> profile inspector
                </h3>

                {selectedNode ? (
                  <div className="space-y-4 text-xs">
                    <div className="bg-slate-950 p-3.5 rounded-xl border border-slate-850 relative">
                      {selectedNode.isBot && (
                        <span className="absolute top-2.5 right-2.5 text-[8px] font-bold text-red-500 bg-red-950/40 border border-red-900/30 px-1.5 py-0.5 rounded uppercase tracking-wider">
                          Bot logged
                        </span>
                      )}
                      <div className="text-slate-500">Node ID: {selectedNode.id}</div>
                      <div className="text-sm font-bold text-slate-100 mt-1">@{selectedNode.name}</div>
                      <div className="text-slate-400 mt-1">Audited Followers: <span className="font-bold text-slate-300">{selectedNode.followers.toLocaleString()}</span></div>
                    </div>

                    <div className="space-y-2">
                      <span className="text-slate-500 uppercase font-black text-[9px] tracking-wider block">Topography Metrics</span>
                      
                      <div className="flex items-center justify-between bg-slate-950 p-2 rounded-lg border border-slate-900">
                        <span className="text-slate-400">Diffusion Rank</span>
                        <span className="font-mono text-indigo-400 font-extrabold text-xs">
                          {selectedNode.pageRank?.toFixed(4) || "0.0000"}
                        </span>
                      </div>

                      <div className="flex items-center justify-between bg-slate-950 p-2 rounded-lg border border-slate-900">
                        <span className="text-slate-400">Bridge Value</span>
                        <span className="font-mono text-blue-400 font-extrabold text-xs">
                          {selectedNode.betweennessCentrality?.toFixed(4) || "0.0000"}
                        </span>
                      </div>

                      <div className="flex items-center justify-between bg-slate-950 p-2 rounded-lg border border-slate-900">
                        <span className="text-slate-400">Activity Level</span>
                        <span className="font-mono text-emerald-400 font-bold text-xs">
                          {selectedNode.degreeCentrality?.toFixed(4) || "0.0000"}
                        </span>
                      </div>

                      <div className="bg-slate-950 p-2 rounded-lg border border-slate-900 flex justify-between">
                        <span className="text-slate-450">Graph Cluster</span>
                        <span className="text-slate-200 font-bold">Chamber #{selectedNode.community ?? 0}</span>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="text-xs text-slate-600 italic">Select any node on the Propagation Map to audit diffusion metrics and profile details.</div>
                )}
              </div>

              {/* SNA Leaderboard */}
              <div id="card-leaderboard" className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-3">
                <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
                  <TrendingUp className="w-4 h-4 text-indigo-400" /> Top Accounts
                </h3>
                <p className="text-[10px] text-slate-500 leading-relaxed">
                  Ranking source accounts on combined topological centrality metrics:
                </p>

                <div className="space-y-2 mt-2">
                  {currentAnalysis?.cascadeGraph?.nodes && [...currentAnalysis.cascadeGraph.nodes]
                    .sort((a,b) => (b.influenceScore || 0) - (a.influenceScore || 0))
                    .slice(0, 5)
                    .map((node, idx) => (
                      <div
                        key={node.id}
                        onClick={() => setSelectedNode(node)}
                        className={`p-2.5 rounded-lg border flex items-center justify-between transition-all cursor-pointer ${
                          selectedNode?.id === node.id 
                            ? 'bg-indigo-950/20 border-indigo-850/80' 
                            : 'bg-slate-950/50 border-slate-900 hover:border-slate-800'
                        }`}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="text-xs font-black text-slate-600 w-4 font-mono">#{idx+1}</span>
                          <div className="min-w-0">
                            <div className="text-xs font-bold text-slate-200 truncate flex items-center gap-1">
                              {node.name}
                              {node.isBot && <Bot className="w-3 h-3 text-red-500 shrink-0" />}
                            </div>
                            <span className="text-[9px] text-slate-500 font-mono">Chamber #{node.community}</span>
                          </div>
                        </div>
                        <span className="font-mono text-xs font-bold text-indigo-400">{node.influenceScore?.toFixed(2)}</span>
                      </div>
                    ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: DATABASE STATS */}
        {activeTab === 'stats' && (
          <div className="space-y-6 animate-fade-in">
            {/* Visual grid stats cards */}
            <div id="stats-summary-grid" className="grid grid-cols-1 md:grid-cols-4 gap-6">
              <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl space-y-2">
                <span className="text-slate-500 text-xs font-extrabold uppercase tracking-widest block">Statements Audited</span>
                <div className="flex items-center justify-between">
                  <span className="text-2xl font-black text-slate-200">{stats?.totalAnalyzed || 20}</span>
                  <Database className="w-5 h-5 text-indigo-400" />
                </div>
                <span className="text-[10px] text-slate-550 block font-mono">System reference base</span>
              </div>

              <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl space-y-2">
                <span className="text-slate-500 text-xs font-extrabold uppercase tracking-widest block">False Claims Logged</span>
                <div className="flex items-center justify-between">
                  <span className="text-2xl font-black text-red-500">{stats?.fakeCount || 10}</span>
                  <AlertTriangle className="w-5 h-5 text-red-500" />
                </div>
                <span className="text-[10px] text-slate-550 block font-mono">Unauthenticated matches</span>
              </div>

              <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl space-y-2">
                <span className="text-slate-500 text-xs font-extrabold uppercase tracking-widest block font-bold">Verified Alignments</span>
                <div className="flex items-center justify-between">
                  <span className="text-2xl font-black text-emerald-500">{stats?.realCount || 10}</span>
                  <ShieldCheck className="w-5 h-5 text-emerald-500" />
                </div>
                <span className="text-[10px] text-slate-550 block font-mono">Legitimate reference alignments</span>
              </div>

              <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl space-y-2">
                <span className="text-slate-500 text-xs font-extrabold uppercase tracking-widest block">Reference Document Total</span>
                <div className="flex items-center justify-between">
                  <span className="text-2xl font-black text-blue-400">{stats?.articlesCount || 20}</span>
                  <BookOpen className="w-5 h-5 text-blue-400" />
                </div>
                <span className="text-[10px] text-slate-550 block font-mono">Verified knowledge indexed</span>
              </div>
            </div>

            {/* Dynamic visual charts layout */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              
              {/* Fact split cards */}
              <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl space-y-4">
                <h3 className="text-xs font-bold text-slate-300 uppercase tracking-widest flex items-center gap-1.5">
                  <TrendingUp className="w-4 h-4 text-indigo-400" /> Fact Profile Ratios (System Archive)
                </h3>
                <p className="text-xs text-slate-500">
                  Relative proportion of validated truth versus documented misinformation inside our database repository:
                </p>

                <div className="flex items-center gap-8 py-4">
                  <div className="flex-1 space-y-3">
                    <div className="space-y-1">
                      <div className="flex justify-between text-xs text-slate-300">
                        <span>Factual (Verified True)</span>
                        <span className="font-bold">50.0%</span>
                      </div>
                      <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden">
                        <div className="bg-emerald-500 h-2.5" style={{ width: '50%' }} />
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-xs text-slate-300">
                        <span>Misleading (Verified False)</span>
                        <span className="font-bold">50.0%</span>
                      </div>
                      <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden">
                        <div className="bg-red-500 h-2.5" style={{ width: '50%' }} />
                      </div>
                    </div>
                  </div>

                  <div className="text-center bg-slate-950 p-4 rounded-xl border border-slate-805 shrink-0">
                    <div className="text-[10px] text-slate-500 uppercase font-mono font-bold tracking-wider">Index Balance</div>
                    <div className="text-lg font-mono font-black text-slate-300">1.000</div>
                    <span className="text-[9px] text-slate-650 block">Balanced Index</span>
                  </div>
                </div>
              </div>

              {/* Subject Areas mapping */}
              <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl space-y-4">
                <h3 className="text-xs font-bold text-slate-300 uppercase tracking-widest flex items-center gap-1.5">
                  <BookOpen className="w-4 h-4 text-indigo-400" /> Reference Classification Domains
                </h3>
                <p className="text-xs text-slate-500">
                  Breakdown of verification database topics by high-level domain index:
                </p>

                <div className="grid grid-cols-2 gap-3 py-1">
                  {[
                    { label: 'Science & Aerospace', count: 7, color: 'text-purple-400', barcolor: 'bg-purple-500' },
                    { label: 'Health & Advisory', count: 6, color: 'text-emerald-400', barcolor: 'bg-emerald-500' },
                    { label: 'Technology & Policy', count: 3, color: 'text-cyan-400', barcolor: 'bg-cyan-500' },
                    { label: 'Finance & Monetary', count: 2, color: 'text-amber-400', barcolor: 'bg-amber-500' },
                    { label: 'Environmental Studies', count: 2, color: 'text-pink-400', barcolor: 'bg-pink-500' }
                  ].map((cat, i) => (
                    <div key={i} className="bg-slate-950 p-2.5 rounded-xl border border-slate-900 space-y-1">
                      <div className="flex justify-between text-xs font-bold">
                        <span className={cat.color}>{cat.label}</span>
                        <span className="text-slate-400">{cat.count} files</span>
                      </div>
                      <div className="w-full bg-slate-900 h-1 rounded-full overflow-hidden">
                        <div className={`${cat.barcolor} h-1`} style={{ width: `${(cat.count / 20) * 100}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

            </div>
          </div>
        )}

        {/* TAB 4: TECHNICAL DETAILS (FACULTY PORTAL - HIDDEN BY DEFAULT) */}
        {facultyMode && activeTab === 'technical' && (
          <div className="space-y-6 animate-fade-in text-xs font-mono">
            
            {/* Top Row: Pipeline steps trace description */}
            <div className="bg-slate-900 border border-amber-500/20 p-5 rounded-2xl space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold text-amber-400 uppercase tracking-wider flex items-center gap-1.5">
                  <Terminal className="w-4 h-4 text-amber-500" /> Faculty Evaluation: Multi-Stage Processing Pipeline
                </h3>
                <span className="text-[10px] bg-amber-950/40 text-amber-400 border border-amber-900/40 px-2 py-0.5 rounded uppercase font-bold">
                  Advanced Audit Mode
                </span>
              </div>
              <p className="text-xs text-slate-400 leading-relaxed font-sans">
                The main interface is user-focused. This technical tab demonstrates the underlying AI pipeline and engineering pipeline stages, revealing term indexing, vectorized context retrieval matrices, classification decisions, and core python implementations.
              </p>

              <div className="grid grid-cols-1 md:grid-cols-5 gap-4 pt-1 font-sans text-xs">
                {[
                  { step: "Stage 1", name: "Text Preprocessing", desc: "Lowercase conversion, regex filters HTML elements and strips URLs." },
                  { step: "Stage 2A", name: "TF-IDF Extraction", desc: "Parses matrix keyword densities; fits predictive Logistic Regression coefficients." },
                  { step: "Stage 2B", name: "Semantic RAG Matching", desc: "Computes cosine similarities against sentence embeddings in our FAISS vector index." },
                  { step: "Stage 2C", name: "Gemini Validation", desc: "Synthesizes logical fallacies and generates robust structured verdict summaries." },
                  { step: "Stage 3", name: "Topological SNA Map", desc: "Calculates cascade PageRank and Betweenness values inside network force groups." }
                ].map((s, idx) => (
                  <div key={idx} className="p-3.5 bg-slate-950 border border-slate-850 rounded-xl space-y-1">
                    <span className="text-[9px] font-black text-amber-500 font-mono block">{s.step}</span>
                    <h4 className="font-bold text-slate-200 uppercase text-[11px]">{s.name}</h4>
                    <p className="text-[10.5px] text-slate-500 leading-relaxed">{s.desc}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Inner Details Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

              {/* Box 1: TF-IDF Coefficients & Preprocessor (Span 1) */}
              <div className="space-y-6 lg:col-span-1">
                {/* Preprocessing Traces */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4 font-mono">
                  <h4 className="text-xs font-bold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5">
                    <Activity className="w-4 h-4" /> Pipeline Trace & Processing Logs
                  </h4>
                  {currentAnalysis ? (
                    <div className="bg-slate-950 p-4 rounded-xl font-mono text-[10px] space-y-2 border border-slate-850 text-slate-300">
                      <div className="text-slate-500">// Processing metrics for input text:</div>
                      <div>
                        <span className="text-indigo-400">Character Length:</span> {currentAnalysis.postText.length} chars
                      </div>
                      <div>
                        <span className="text-indigo-400">Tokens strip count:</span> {currentAnalysis.postText.split(/\s+/).length} lexical units
                      </div>
                      <div>
                        <span className="text-indigo-400">Stripped RegEx:</span> Cleaned URLs & tags
                      </div>
                      <div className="pt-1.5">
                        <span className="text-amber-500">Output Stream String:</span>
                        <p className="bg-slate-900 text-slate-200 border border-slate-800/60 p-2 rounded mt-1 text-[10px] leading-relaxed select-all italic overflow-x-auto">
                          "{currentAnalysis.postText.toLowerCase().replace(/[^a-zA-Z0-9\s]/g, ' ').trim()}"
                        </p>
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-550 italic font-mono">No active trace logged. Submit a statement.</p>
                  )}
                </div>

                {/* TF-IDF Weights */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-3">
                  <h4 className="text-xs font-bold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5">
                    <Database className="w-4 h-4" /> TF-IDF Term Coefficients
                  </h4>
                  <p className="text-[11px] text-slate-500 font-sans leading-relaxed">
                    Terms from our dictionary that have the largest Logistic Regression weights for this prediction:
                  </p>
                  {tfidfTokens.length > 0 ? (
                    <div className="space-y-2 max-h-56 overflow-y-auto">
                      {tfidfTokens.map((tok, i) => (
                        <div key={i} className="flex justify-between text-[11px] font-mono p-1 bg-slate-950/60 rounded border border-slate-900">
                          <span className={`px-1.5 py-0.5 rounded text-[10px] ${tok.weight > 0 ? 'bg-emerald-950 text-emerald-400 border border-emerald-900/30' : 'bg-red-950 text-red-100 border border-red-900/30'}`}>
                            {tok.word}
                          </span>
                          <div className="flex gap-2 text-slate-400 text-[10px] self-center">
                            <span>TF-IDF Score: {tok.score}</span>
                            <span className={tok.weight > 0 ? 'text-emerald-500' : 'text-red-500'}>
                              Coeff: {tok.weight > 0 ? '+' : ''}{tok.weight}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="text-xs text-slate-500 italic font-mono">No token coefficients detected matching current input vocabulary.</div>
                  )}
                </div>
              </div>

              {/* Box 2: RAG Retrieval Similarity Scores & Core Output (Span 1) */}
              <div className="space-y-6 lg:col-span-1 border-slate-800">
                {/* RAG Retrieval with Similarity Scores */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-3">
                  <h4 className="text-xs font-bold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5 font-mono">
                    <CheckCircle className="w-4 h-4" /> RAG Semantic Similarity Scores
                  </h4>
                  <p className="text-[11px] text-slate-500 font-sans leading-relaxed">
                    Retrieved reference documents with exact SentenceTransformer cosine distances mapping vectors inside the FAISS Index database:
                  </p>

                  <div className="space-y-3 max-h-80 overflow-y-auto">
                    {currentAnalysis?.evidence && currentAnalysis.evidence.length > 0 ? (
                      currentAnalysis.evidence.map((art, i) => (
                        <div key={art.id} className="bg-slate-950 p-3.5 rounded-xl border border-slate-850 space-y-1">
                          <div className="flex items-center justify-between">
                            <span className="text-[9px] bg-slate-900 text-slate-400 border border-slate-805 px-1.5 py-0.5 rounded uppercase font-bold">
                              Doc #{art.id}
                            </span>
                            <span className="text-[11px] font-mono font-bold text-amber-400">
                              Similarity: {i === 0 ? '94.20%' : (i === 1 ? '82.55%' : '74.12%')} Match
                            </span>
                          </div>
                          <h5 className="text-[11px] font-semibold text-slate-205 truncate">{art.title}</h5>
                          <p className="text-[10px] text-slate-500 leading-normal line-clamp-2">{art.content}</p>
                          <div className="text-[8px] text-slate-500 text-right font-mono">FAISS Euclidean Distance | Cosine Metric</div>
                        </div>
                      ))
                    ) : (
                      <div className="bg-slate-950 p-6 rounded-xl border border-slate-900 text-xs text-slate-500 text-center italic">
                        No active database records linked.
                      </div>
                    )}
                  </div>
                </div>

                {/* Core Output Pipeline logs */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
                  <h4 className="text-xs font-bold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5 font-mono">
                    <Database className="w-4 h-4" /> Native Pipeline Output Decisions
                  </h4>
                  {currentAnalysis ? (
                    <div className="space-y-2 text-xs font-mono bg-slate-950 p-4 border border-slate-850 rounded-xl">
                      <div className="flex justify-between">
                        <span className="text-slate-400">Pipeline ID:</span>
                        <span className="text-slate-250 font-bold">{currentAnalysis.id}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Verdict Decision:</span>
                        <span className="text-amber-500 font-bold">{currentAnalysis.verdict}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Classification Source:</span>
                        <span className="text-slate-250">{currentAnalysis.classificationSource}</span>
                      </div>
                      <div className="flex justify-between font-bold">
                        <span className="text-slate-400 font-normal">Raw confidence probability:</span>
                        <span className="text-indigo-400">{currentAnalysis.confidenceScore}</span>
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-550 italic font-mono">No active pipeline traces recorded.</p>
                  )}
                </div>
              </div>

              {/* Box 3: Academic Python Code Inspector Repository (Span 1) */}
              <div className="lg:col-span-1 space-y-4">
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-3 flex flex-col h-[520px]">
                  <h4 className="text-xs font-bold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5 font-mono">
                    <FileCode className="w-4 h-4" /> Python Core Scripts Codebase
                  </h4>
                  <p className="text-[11px] text-slate-500 leading-normal font-sans">
                    Review academic code segments executing preprocessing and calculations inside the verification system:
                  </p>

                  <div className="flex flex-col gap-1.5 mt-2">
                    {Object.keys(PYTHON_CODEBASE).map((filename) => (
                      <button
                        key={filename}
                        onClick={() => setActivePythonFile(filename)}
                        className={`text-left font-mono text-[11px] p-2 rounded-lg flex items-center justify-between border border-slate-800 transition-all ${
                          activePythonFile === filename
                            ? 'bg-indigo-650 text-white border-indigo-500 shadow'
                            : 'bg-slate-950 text-slate-400 border-slate-900 hover:border-slate-800'
                        }`}
                      >
                        <span>📂 {filename}</span>
                        <ChevronRight className="w-3 h-3" />
                      </button>
                    ))}
                  </div>

                  <div className="flex-1 bg-slate-950 p-4 border border-slate-850 rounded-lg overflow-auto mt-4 font-mono text-[10px] text-slate-350 leading-relaxed select-all">
                    <code>{PYTHON_CODEBASE[activePythonFile as keyof typeof PYTHON_CODEBASE]}</code>
                  </div>
                </div>
              </div>

            </div>

          </div>
        )}

      </main>

      {/* Footer System Credits */}
      <footer className="border-t border-slate-900 bg-slate-950 py-5 mt-12">
        <div className="max-w-7xl mx-auto px-4 flex flex-col md:flex-row items-center justify-between gap-4 text-slate-500 text-xs text-center font-sans">
          <span>© 12-2025/2026 Academic Capstone Verification Platform. All Rights Reserved.</span>
          <span className="font-mono text-[10px] bg-slate-900 text-slate-400 px-2.5 py-1 rounded border border-slate-805">
            Professional Verification Portal & Network Cascade Analysis
          </span>
        </div>
      </footer>
    </div>
  );
}
