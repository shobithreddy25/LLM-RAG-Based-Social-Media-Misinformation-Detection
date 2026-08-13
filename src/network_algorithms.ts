/**
 * Network Algorithms in TypeScript.
 * Provides custom implementations of:
 * 1. PageRank Centrality
 * 2. Betweenness Centrality (Brandes' Algorithm)
 * 3. Degree Centrality
 * 4. Label Propagation Community Detection
 */

import { NetworkNode, NetworkLink, NetworkData } from './types.ts';

// Calculates Degree Centrality
export function calculateDegreeCentrality(nodes: NetworkNode[], links: NetworkLink[]): Record<string, number> {
  const degreeMap: Record<string, number> = {};
  nodes.forEach(node => {
    degreeMap[node.id] = 0;
  });

  links.forEach(link => {
    if (degreeMap[link.source] !== undefined) degreeMap[link.source]++;
    if (degreeMap[link.target] !== undefined) degreeMap[link.target]++;
  });

  const N = nodes.length;
  const centralities: Record<string, number> = {};
  nodes.forEach(node => {
    centralities[node.id] = N > 1 ? degreeMap[node.id] / (N - 1) : 0;
  });

  return centralities;
}

// Calculates PageRank using Power Iteration
export function calculatePageRank(
  nodes: NetworkNode[],
  links: NetworkLink[],
  damping: number = 0.85,
  maxIterations: number = 25,
  tolerance: number = 1e-5
): Record<string, number> {
  const N = nodes.length;
  if (N === 0) return {};

  const nodeIds = nodes.map(n => n.id);
  let pageRank: Record<string, number> = {};
  
  // Initialize uniformly
  nodes.forEach(node => {
    pageRank[node.id] = 1 / N;
  });

  // Calculate out-degrees and adjacencies
  const outDegree: Record<string, number> = {};
  const inEdges: Record<string, string[]> = {};
  
  nodeIds.forEach(id => {
    outDegree[id] = 0;
    inEdges[id] = [];
  });

  links.forEach(link => {
    outDegree[link.source] = (outDegree[link.source] || 0) + 1;
    if (inEdges[link.target]) {
      inEdges[link.target].push(link.source);
    }
  });

  for (let iter = 0; iter < maxIterations; iter++) {
    const nextPageRank: Record<string, number> = {};
    let danglingSum = 0;

    // Calculate dangling sum (for nodes with 0 outbound links)
    nodeIds.forEach(id => {
      if (outDegree[id] === 0) {
        danglingSum += pageRank[id];
      }
    });

    nodeIds.forEach(id => {
      let sum = 0;
      // Sum over in-links
      (inEdges[id] || []).forEach(srcId => {
        sum += pageRank[srcId] / outDegree[srcId];
      });

      // PageRank general formula
      nextPageRank[id] = ((1 - damping) / N) + damping * (sum + danglingSum / N);
    });

    // Check convergence
    let err = 0;
    nodeIds.forEach(id => {
      err += Math.abs(nextPageRank[id] - pageRank[id]);
    });

    pageRank = nextPageRank;
    if (err < tolerance) {
      break;
    }
  }

  return pageRank;
}

// Calculates Betweenness Centrality using Brandes' Algorithm O(V*E)
export function calculateBetweennessCentrality(nodes: NetworkNode[], links: NetworkLink[]): Record<string, number> {
  const N = nodes.length;
  const centralities: Record<string, number> = {};
  nodes.forEach(node => {
    centralities[node.id] = 0;
  });

  // Assemble adjacency list
  const adj: Record<string, string[]> = {};
  nodes.forEach(node => {
    adj[node.id] = [];
  });
  links.forEach(link => {
    if (adj[link.source]) adj[link.source].push(link.target);
    // Standard social linkages can be treated as undirected or directed for cascade betweenness
    // To match NetworkX standard, let's treat undirected shortest paths
    if (adj[link.target]) adj[link.target].push(link.source);
  });

  nodes.forEach(s => {
    const stack: string[] = [];
    const pred: Record<string, string[]> = {};
    const sigma: Record<string, number> = {};
    const d: Record<string, number> = {};
    
    nodes.forEach(w => {
      pred[w.id] = [];
      sigma[w.id] = 0;
      d[w.id] = -1;
    });

    sigma[s.id] = 1;
    d[s.id] = 0;

    const queue: string[] = [s.id];

    while (queue.length > 0) {
      const v = queue.shift()!;
      stack.push(v);

      (adj[v] || []).forEach(w => {
        // Path discovery
        if (d[w] < 0) {
          queue.push(w);
          d[w] = d[v] + 1;
        }
        // Path counting
        if (d[w] === d[v] + 1) {
          sigma[w] += sigma[v];
          pred[w].push(v);
        }
      });
    }

    const delta: Record<string, number> = {};
    nodes.forEach(w => {
      delta[w.id] = 0;
    });

    while (stack.length > 0) {
      const w = stack.pop()!;
      (pred[w] || []).forEach(v => {
        delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w]);
      });
      if (w !== s.id) {
        centralities[w] += delta[w];
      }
    }
  });

  // Normalize (divide by (N-1)*(N-2) for undirected nodes where N > 2)
  const normFactor = N > 2 ? (N - 1) * (N - 2) : 1;
  nodes.forEach(node => {
    // Brandes accumulates twice for undirected, so divide by 2
    centralities[node.id] = centralities[node.id] / (normFactor * 2);
  });

  return centralities;
}

// Label Propagation Community Detection
export function detectCommunitiesLabelPropagation(
  nodes: NetworkNode[],
  links: NetworkLink[],
  maxIterations: number = 20
): Record<string, number> {
  const communityMap: Record<string, number> = {};
  
  // Assign initial unique labels
  nodes.forEach((node, idx) => {
    communityMap[node.id] = idx;
  });

  // Compile undirected neighbors lookup lists
  const neighbors: Record<string, string[]> = {};
  nodes.forEach(node => {
    neighbors[node.id] = [];
  });
  links.forEach(link => {
    if (neighbors[link.source]) neighbors[link.source].push(link.target);
    if (neighbors[link.target]) neighbors[link.target].push(link.source);
  });

  for (let iter = 0; iter < maxIterations; iter++) {
    let changed = false;
    
    // Shuffle nodes list for randomization of label priorities
    const shuffledNodes = [...nodes].sort(() => Math.random() - 0.5);

    shuffledNodes.forEach(node => {
      const neighborList = neighbors[node.id] || [];
      if (neighborList.length === 0) return;

      // Count neighbor labels
      const labelCounts: Record<number, number> = {};
      neighborList.forEach(nbrId => {
        const lbl = communityMap[nbrId];
        labelCounts[lbl] = (labelCounts[lbl] || 0) + 1;
      });

      // Find label with max occurrences
      let maxLabel = communityMap[node.id];
      let maxCount = 0;
      Object.entries(labelCounts).forEach(([lbl, count]) => {
        const labelInt = parseInt(lbl, 10);
        if (count > maxCount || (count === maxCount && labelInt < maxLabel)) {
          maxCount = count;
          maxLabel = labelInt;
        }
      });

      if (communityMap[node.id] !== maxLabel) {
        communityMap[node.id] = maxLabel;
        changed = true;
      }
    });

    if (!changed) {
      break;
    }
  }

  // Renumber labels to sequentially rank 0, 1, 2...
  const uniqueLabels = Array.from(new Set(Object.values(communityMap)));
  const labelRemap: Record<number, number> = {};
  uniqueLabels.forEach((lbl, idx) => {
    labelRemap[lbl] = idx;
  });

  const finalPartition: Record<string, number> = {};
  nodes.forEach(n => {
    finalPartition[n.id] = labelRemap[communityMap[n.id]] ?? 0;
  });

  return finalPartition;
}

// Full execution pipeline to enrich graph nodes state
export function analyzeCascadeNetwork(nodes: NetworkNode[], links: NetworkLink[]): NetworkNode[] {
  const degrees = calculateDegreeCentrality(nodes, links);
  const pageranks = calculatePageRank(nodes, links);
  const betweennesses = calculateBetweennessCentrality(nodes, links);
  const communities = detectCommunitiesLabelPropagation(nodes, links);

  return nodes.map(node => {
    const deg = degrees[node.id] ?? 0;
    const pr = pageranks[node.id] ?? 0;
    const bet = betweennesses[node.id] ?? 0;
    const comm = communities[node.id] ?? 0;

    // High followers and central network positioning increases the influenceScore
    const followScore = node.followers / 200000; // max score of around 0.5 for 100k followers
    const influence = parseFloat(((pr * 8) + (deg * 1.5) + (bet * 0.5) + followScore).toFixed(4));

    return {
      ...node,
      degreeCentrality: parseFloat(deg.toFixed(4)),
      pageRank: parseFloat(pr.toFixed(4)),
      betweennessCentrality: parseFloat(bet.toFixed(4)),
      community: comm,
      influenceScore: influence
    };
  });
}
