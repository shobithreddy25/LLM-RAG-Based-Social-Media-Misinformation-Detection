export interface VerifiedArticle {
  id: string;
  title: string;
  content: string;
  category: string;
  source: string;
  date: string;
}

export interface NetworkNode {
  id: string;
  label: string;
  name: string;
  followers: number;
  isBot: boolean;
  x?: number;
  y?: number;
  fx?: number | null;
  fy?: number | null;
  degreeCentrality?: number;
  pageRank?: number;
  betweennessCentrality?: number;
  community?: number;
  influenceScore?: number;
}

export interface NetworkLink {
  source: string | any;
  target: string | any;
  type: 'shares' | 'retweets' | 'mentions';
  weight: number;
  postsMisinfo?: boolean;
}

export interface NetworkData {
  nodes: NetworkNode[];
  links: NetworkLink[];
}

export interface AnalysisResult {
  id: string;
  postText: string;
  predictedLabel: 'Real' | 'Fake';
  confidenceScore: number;
  classificationSource: 'ml_model' | 'llm_integrated';
  explanation: string;
  verdict: 'Likely True' | 'Likely False' | 'Needs Verification';
  evidence: VerifiedArticle[];
  timestamp: string;
  cascadeGraph?: NetworkData;
}

export interface DatasetStats {
  success: boolean;
  totalAnalyzed: number;
  realCount: number;
  fakeCount: number;
  avgConfidence: number;
  communityCount: number;
  articlesCount: number;
}
