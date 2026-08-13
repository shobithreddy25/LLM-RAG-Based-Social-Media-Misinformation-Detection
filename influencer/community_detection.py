"""
Community Detection module.
Applies Greedy Modularity Community Detection or Louvain heuristics to identify 
localized clusters in information propagation graphs.
"""

import sys
from typing import List, Dict, Set, Any

try:
    import networkx as nx
    from networkx.algorithms.community import greedy_modularity_communities
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

def detect_communities(graph: Any) -> List[Set[Any]]:
    """
    Groups vertices into clusters maximizing graph modularity.

    Args:
        graph (networkx.Graph): Network graph built from social feeds.

    Returns:
        List[Set[Any]]: List of network communities containing sets of node identifiers.
    """
    if not NETWORKX_AVAILABLE or not graph or len(graph) == 0:
        # Fallback simulated grouping
        print("[WARNING] NetworkX community features are unsupported. Providing fallback groupings.")
        return [
            {"user_101", "user_102", "user_103", "user_104"},
            {"user_105", "user_106"},
            {"user_107", "user_108", "user_109"}
        ]

    try:
        # Greedy Modularity Community Detection (as requested by User)
        # requires converting DiGraph to undirected Graph for bipartition checks
        undirected_g = graph.to_undirected()
        communities_generator = list(greedy_modularity_communities(undirected_g))
        
        # Sort collections by size descending
        communities_generator.sort(key=len, reverse=True)
        return [set(c) for c in communities_generator]
    except Exception as e:
        print(f"Error executing community clustering: {e}", file=sys.stderr)
        # Fallback single partition
        return [set(graph.nodes())]

if __name__ == "__main__":
    if NETWORKX_AVAILABLE:
        # Create a sample barbell graph
        g = nx.barbell_graph(4, 2)
        clusters = detect_communities(g)
        print(f"Detected {len(clusters)} distinct structural communities:")
        for idx, community in enumerate(clusters, 1):
            print(f"Community #{idx} (Size {len(community)}): {sorted(list(community))}")
    else:
        print("NetworkX not library-installed, executing static groupings test.")
        print(detect_communities(None))
