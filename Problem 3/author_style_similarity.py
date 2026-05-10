import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

def load_and_prepare_data(quotes_file='Quotes.csv', min_quotes_per_author=3):
    """
    Load quotes data and generate TF-IDF features directly.
    
    Parameters:
    - quotes_file: Path to the CSV file containing quotes data
    - min_quotes_per_author: Minimum number of quotes required per author
    
    Returns:
    - author_tfidf_vectors: Dictionary mapping authors to their aggregated TF-IDF vectors
    - feature_names: Names of the TF-IDF features
    - valid_authors: List of authors included in the analysis
    """
    print("Loading quotes data...")
    
    try:
        # Load the quotes dataset
        df = pd.read_csv(quotes_file)
        print(f"Loaded {len(df)} quotes from {quotes_file}")
    except Exception as e:
        print(f"Error loading quotes file: {e}")
        return None, None, None
    
    # Check if required columns exist
    if 'Quote' not in df.columns or 'Tacgia' not in df.columns:
        print("Error: CSV file must contain 'Quote' and 'Tacgia' columns")
        return None, None, None
    
    # Remove rows with missing text or author
    df = df.dropna(subset=['Quote', 'Tacgia'])
    print(f"After removing missing data: {len(df)} quotes")
    
    # Filter out authors with too few quotes
    author_counts = df['Tacgia'].value_counts()
    valid_authors = author_counts[author_counts >= min_quotes_per_author].index.tolist()
    df_filtered = df[df['Tacgia'].isin(valid_authors)]
    
    print(f"Found {len(valid_authors)} authors with at least {min_quotes_per_author} quotes each")
    print(f"Total quotes for analysis: {len(df_filtered)}")
    
    if len(valid_authors) < 2:
        print("Error: Need at least 2 authors for similarity analysis")
        return None, None, None
    
    # Generate TF-IDF features
    print("Generating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),  # Consider unigrams and bigrams
        min_df=2,           # Ignore terms that appear in less than 2 documents
        max_df=0.95,        # Ignore terms that appear in more than 95% of documents
        max_features=3000,  # Limit to top 3000 features
        sublinear_tf=True,  # Apply sublinear TF scaling
        lowercase=True
    )
    
    try:
        # Fit and transform the text data
        X_tfidf = vectorizer.fit_transform(df_filtered['Quote'])
        feature_names = vectorizer.get_feature_names_out().tolist()
        print(f"Generated {len(feature_names)} TF-IDF features")
    except Exception as e:
        print(f"Error generating TF-IDF features: {e}")
        return None, None, None
    
    # Aggregate TF-IDF vectors by author (average of all quotes by the same author)
    author_tfidf_vectors = {}
    
    for author in valid_authors:
        # Get indices of quotes by this author
        author_indices = df_filtered[df_filtered['Tacgia'] == author].index
        original_indices = [df_filtered.index.get_loc(idx) for idx in author_indices]
        
        # Get TF-IDF vectors for this author's quotes
        author_tfidf_matrix = X_tfidf[original_indices]
        
        # Calculate the average TF-IDF vector for this author
        author_vector = np.array(author_tfidf_matrix.mean(axis=0)).flatten()
        author_tfidf_vectors[author] = author_vector
        
        print(f"Processed {len(original_indices)} quotes for {author}")
    
    return author_tfidf_vectors, feature_names, valid_authors

def calculate_author_similarities(author_vectors):
    """
    Calculate pairwise cosine similarities between author vectors.
    
    Parameters:
    - author_vectors: Dictionary mapping authors to their TF-IDF vectors
    
    Returns:
    - similarity_df: DataFrame containing pairwise similarities
    """
    authors = list(author_vectors.keys())
    n_authors = len(authors)
    
    print(f"Calculating similarities between {n_authors} authors...")
    
    # Create a matrix of author vectors
    vector_length = len(next(iter(author_vectors.values())))
    author_matrix = np.zeros((n_authors, vector_length))
    
    for i, author in enumerate(authors):
        author_matrix[i] = author_vectors[author]
    
    # Calculate cosine similarity between all pairs of authors
    similarity_matrix = cosine_similarity(author_matrix)
    
    # Convert to DataFrame for better readability
    similarity_df = pd.DataFrame(similarity_matrix, index=authors, columns=authors)
    
    return similarity_df

def find_most_similar_authors(similarity_df, top_n=10):
    """
    Find the most similar pairs of authors.
    
    Parameters:
    - similarity_df: DataFrame containing pairwise similarities
    - top_n: Number of top similar pairs to return
    
    Returns:
    - top_pairs: List of tuples (author1, author2, similarity)
    """
    pairs = []
    authors = similarity_df.index.tolist()
    
    for i in range(len(authors)):
        for j in range(i + 1, len(authors)):
            author1, author2 = authors[i], authors[j]
            similarity = similarity_df.loc[author1, author2]
            pairs.append((author1, author2, similarity))
    
    # Sort by similarity (descending)
    pairs.sort(key=lambda x: x[2], reverse=True)
    
    return pairs[:top_n]

def find_author_clusters(similarity_df, similarity_threshold=0.7):
    """
    Group authors into clusters based on similarity threshold.
    
    Parameters:
    - similarity_df: DataFrame containing pairwise similarities
    - similarity_threshold: Minimum similarity to consider authors as similar
    
    Returns:
    - clusters: List of author clusters
    """
    authors = similarity_df.index.tolist()
    
    # Create adjacency list for authors above similarity threshold
    graph = defaultdict(set)
    for i, author1 in enumerate(authors):
        for j, author2 in enumerate(authors):
            if i != j and similarity_df.loc[author1, author2] >= similarity_threshold:
                graph[author1].add(author2)
                graph[author2].add(author1)
    
    # Find connected components using DFS
    visited = set()
    clusters = []
    
    for author in authors:
        if author not in visited:
            cluster = []
            stack = [author]
            
            while stack:
                current = stack.pop()
                if current not in visited:
                    visited.add(current)
                    cluster.append(current)
                    
                    # Add unvisited neighbors to stack
                    for neighbor in graph[current]:
                        if neighbor not in visited:
                            stack.append(neighbor)
            
            if len(cluster) > 1:  # Only include clusters with multiple authors
                clusters.append(cluster)
    
    return clusters

def visualize_similarity_matrix(similarity_df, output_file='author_similarity_heatmap.png'):
    """
    Create a heatmap visualization of author similarities.
    
    Parameters:
    - similarity_df: DataFrame containing pairwise similarities
    - output_file: Path to save the visualization
    """
    # Calculate dynamic figure size based on number of authors
    n_authors = len(similarity_df)
    fig_width = max(10, n_authors * 0.8)  # Increased base size and scaling
    fig_height = max(8, n_authors * 0.6)  # Better aspect ratio
    
    plt.figure(figsize=(fig_width, fig_height))
    
    # Create a mask for the upper triangle (to avoid redundancy)
    mask = np.triu(np.ones_like(similarity_df, dtype=bool))
    
    # Calculate better color scale limits based on actual data
    similarities = similarity_df.values[~mask]  # Get lower triangle values
    vmin = max(0, np.percentile(similarities, 5))  # Use 5th percentile as minimum
    vmax = min(1, np.percentile(similarities, 95))  # Use 95th percentile as maximum
    
    # Create the heatmap with improved settings
    sns.heatmap(similarity_df, 
                mask=mask, 
                cmap='RdYlBu_r',  # Better color scheme (red-yellow-blue reversed)
                vmin=vmin, 
                vmax=vmax, 
                annot=True, 
                fmt='.3f',
                annot_kws={'size': max(8, 12 - n_authors//5)},  # Dynamic annotation size
                linewidths=0.5, 
                cbar_kws={"shrink": .8, "label": "Cosine Similarity"},
                square=True)  # Make cells square for better appearance
    
    plt.title('Author Style Similarity Matrix', fontsize=max(14, 18 - n_authors//10), pad=20)
    plt.xlabel('Authors', fontsize=max(10, 14 - n_authors//15))
    plt.ylabel('Authors', fontsize=max(10, 14 - n_authors//15))
    
    # Improve label rotation and alignment
    plt.xticks(rotation=45, ha='right', fontsize=max(8, 12 - n_authors//8))
    plt.yticks(rotation=0, fontsize=max(8, 12 - n_authors//8))
    
    plt.tight_layout()
    
    try:
        # Save the figure with higher DPI for better quality
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Similarity heatmap saved to {output_file}")
    except Exception as e:
        print(f"Could not save heatmap: {e}")
    
    # Show the plot
    plt.show()

def create_similarity_network_graph(similarity_df, threshold=0.0, output_file='author_similarity_network.png'):
    """
    Create a network graph visualization of author similarities above a threshold.
    Authors with higher similarity scores are positioned closer together.
    
    Parameters:
    - similarity_df: DataFrame with author similarities
    - threshold: Minimum similarity score to include in the graph
    - output_file: Output file name for the graph
    """
    try:
        import networkx as nx
    except ImportError:
        print("NetworkX is required for network graph visualization. Install with: pip install networkx")
        return
    
    # Create a new graph
    G = nx.Graph()
    
    # Add nodes (authors)
    authors = similarity_df.index.tolist()
    G.add_nodes_from(authors)
    
    # Add edges for similarities above threshold with enhanced distance-based weights
    edges_added = 0
    edge_weights = []
    
    for i, author1 in enumerate(authors):
        for j, author2 in enumerate(authors):
            if i < j:  # Avoid duplicate edges
                similarity = similarity_df.loc[author1, author2]
                if similarity >= threshold:
                    # Enhanced distance calculation for better clustering
                    # Use exponential transformation to emphasize high similarities
                    distance = (1 - similarity) ** 2  # Quadratic transformation
                    # Alternative: distance = np.exp(-similarity * 5)  # Exponential decay
                    
                    G.add_edge(author1, author2, weight=similarity, distance=distance)
                    edge_weights.append(similarity)
                    edges_added += 1
    
    print(f"Created network with {len(authors)} nodes and {edges_added} edges")
    
    if edges_added == 0:
        print(f"No connections found with similarity >= {threshold}")
        return
    
    # Set up the plot
    plt.figure(figsize=(16, 14))
    
    # Enhanced multi-step positioning for optimal clustering
    # Step 1: Initial positioning with strong distance weighting
    pos_initial = nx.spring_layout(G, 
                                  k=1.5,  # Reduced for tighter clustering
                                  iterations=200,  # More iterations
                                  weight='distance',
                                  scale=4)
    
    # Step 2: Refine positioning with force-directed algorithm
    # Use Fruchterman-Reingold with custom distance matrix
    try:
        # Create comprehensive distance matrix
        distance_dict = {}
        for node1 in G.nodes():
            for node2 in G.nodes():
                if node1 != node2:
                    if G.has_edge(node1, node2):
                        # Direct connection - use actual distance
                        distance_dict[(node1, node2)] = G[node1][node2]['distance']
                    else:
                        # No direct connection - use similarity-based distance
                        sim = similarity_df.loc[node1, node2]
                        distance_dict[(node1, node2)] = (1 - sim) ** 2
        
        # Apply additional force-directed refinement
        pos = nx.spring_layout(G,
                              pos=pos_initial,  # Start from initial positions
                              k=1.0,  # Optimal distance
                              iterations=150,
                              weight='distance',
                              scale=3.5)
        
    except Exception as e:
        print(f"Using fallback positioning: {e}")
        pos = pos_initial
    
    # Calculate node colors based on average similarity with all other nodes
    node_avg_similarities = []
    for author in authors:
        other_similarities = [similarity_df.loc[author, other] for other in authors if other != author]
        avg_sim = np.mean(other_similarities)
        node_avg_similarities.append(avg_sim)
    
    # Normalize node colors
    norm = plt.Normalize(vmin=min(node_avg_similarities), vmax=max(node_avg_similarities))
    node_colors = plt.cm.viridis(norm(node_avg_similarities))
    
    # Calculate edge colors and widths based on similarity
    edge_colors = []
    edge_widths = []
    for u, v, d in G.edges(data=True):
        similarity = d['weight']
        edge_colors.append(similarity)
        # Enhanced width scaling for better visibility
        edge_widths.append(max(0.5, similarity * 8))  # Increased multiplier
    
    # Draw the network with enhanced visual properties
    # Draw edges first
    edges = nx.draw_networkx_edges(G, pos,
                                  edge_color=edge_colors,
                                  edge_cmap=plt.cm.Reds,
                                  width=edge_widths,
                                  alpha=0.7,
                                  edge_vmin=min(edge_colors),
                                  edge_vmax=max(edge_colors))
    
    # Draw nodes with enhanced sizing
    node_sizes = [300 + avg_sim * 1000 for avg_sim in node_avg_similarities]  # Size based on avg similarity
    nodes = nx.draw_networkx_nodes(G, pos,
                                  node_color=node_colors,
                                  node_size=node_sizes,
                                  alpha=0.8,
                                  edgecolors='black',
                                  linewidths=1.5)
    
    # Draw labels with improved positioning
    nx.draw_networkx_labels(G, pos, 
                           font_size=8, 
                           font_weight='bold',
                           font_color='white',
                           bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.8))
    
    # Add edge labels for very high similarities only
    high_sim_edges = {(u, v): f"{d['weight']:.3f}" 
                     for u, v, d in G.edges(data=True) 
                     if d['weight'] >= np.percentile(edge_weights, 80)}  # Top 20% similarities
    
    if high_sim_edges:
        nx.draw_networkx_edge_labels(G, pos, high_sim_edges, 
                                    font_size=6, 
                                    bbox=dict(boxstyle='round,pad=0.1', facecolor='yellow', alpha=0.7))
    
    # Enhanced title and layout
    plt.title(f'Author Similarity Network (Top 20 Authors)\nCloser Positioning = Higher Similarity', 
              fontsize=18, pad=25, fontweight='bold')
    
    # Add color bars for better interpretation
    # Node color bar
    sm_nodes = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=norm)
    sm_nodes.set_array([])
    cbar_nodes = plt.colorbar(sm_nodes, ax=plt.gca(), shrink=0.8, pad=0.02)
    cbar_nodes.set_label('Average Similarity Score', rotation=270, labelpad=20)
    
    plt.axis('off')
    plt.tight_layout()
    
    try:
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Enhanced network graph saved to {output_file}")
    except Exception as e:
        print(f"Could not save network graph: {e}")
    
    plt.show()
    
    # Enhanced network statistics
    print(f"\n=== Enhanced Network Statistics ===")
    print(f"Number of nodes: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"Average clustering coefficient: {nx.average_clustering(G):.4f}")
    
    # Distance and similarity statistics
    distances = [d['distance'] for u, v, d in G.edges(data=True)]
    similarities = [d['weight'] for u, v, d in G.edges(data=True)]
    
    if distances and similarities:
        print(f"Average edge distance: {np.mean(distances):.4f}")
        print(f"Average edge similarity: {np.mean(similarities):.4f}")
        print(f"Highest similarity: {np.max(similarities):.4f}")
        print(f"Lowest similarity: {np.min(similarities):.4f}")
    
    # Connectivity analysis
    if nx.is_connected(G):
        print(f"Graph is fully connected")
        print(f"Average shortest path length: {nx.average_shortest_path_length(G, weight='distance'):.4f}")
    else:
        print(f"Graph is not connected")
        components = list(nx.connected_components(G))
        print(f"Graph has {len(components)} connected components")
        for i, component in enumerate(components, 1):
            print(f"  Component {i}: {len(component)} authors")

def analyze_author_characteristics(author_vectors, feature_names, top_features=10):
    """
    Analyze the most characteristic features for each author.
    
    Parameters:
    - author_vectors: Dictionary mapping authors to their TF-IDF vectors
    - feature_names: List of feature names
    - top_features: Number of top features to show per author
    
    Returns:
    - author_characteristics: Dictionary mapping authors to their top features
    """
    author_characteristics = {}
    
    for author, vector in author_vectors.items():
        # Get indices of top features for this author
        top_indices = np.argsort(vector)[-top_features:][::-1]
        top_feature_scores = [(feature_names[i], vector[i]) for i in top_indices if vector[i] > 0]
        author_characteristics[author] = top_feature_scores
    
    return author_characteristics

# Add this new function after the analyze_author_characteristics function

def get_top_authors_by_similarity(similarity_df, top_n=20):
    """
    Get the top N authors based on their average similarity scores with other authors.
    
    Parameters:
    - similarity_df: DataFrame containing pairwise similarities
    - top_n: Number of top authors to return
    
    Returns:
    - top_authors: List of top N authors
    """
    # Calculate average similarity for each author (excluding self-similarity)
    author_avg_similarities = {}
    
    for author in similarity_df.index:
        # Get similarities with other authors (excluding self)
        other_similarities = similarity_df.loc[author].drop(author)
        avg_similarity = other_similarities.mean()
        author_avg_similarities[author] = avg_similarity
    
    # Sort authors by average similarity (descending)
    sorted_authors = sorted(author_avg_similarities.items(), key=lambda x: x[1], reverse=True)
    
    # Return top N authors
    top_authors = [author for author, _ in sorted_authors[:top_n]]
    
    print(f"\n=== Top {top_n} Authors by Average Similarity ===")
    for i, (author, avg_sim) in enumerate(sorted_authors[:top_n], 1):
        print(f"{i:2d}. {author:<25}: {avg_sim:.4f}")
    
    return top_authors

def main():
    print("=== Author Style Similarity Analysis ===")
    
    # Load data and compute author vectors
    author_vectors, feature_names, valid_authors = load_and_prepare_data(
        quotes_file='Quotes.csv',
        min_quotes_per_author=1
    )
    
    if author_vectors is None:
        print("Failed to process data. Exiting.")
        return
    
    print(f"\nAnalyzing {len(valid_authors)} authors...")
    
    # Calculate similarities between authors
    similarity_df = calculate_author_similarities(author_vectors)
    
    # Get top 20 authors with highest average similarity scores
    top_20_authors = get_top_authors_by_similarity(similarity_df, top_n=20)
    
    # Filter similarity matrix to only include top 20 authors
    filtered_similarity_df = similarity_df.loc[top_20_authors, top_20_authors]
    
    print(f"\nFiltered to top 20 authors with highest similarity scores")
    
    # Remove the similarity threshold - show all connections between top 20 authors
    # Set a very low threshold to include all connections
    similarity_threshold = 0.0  # Changed from 0.2 to 0.0
    
    # Find most similar author pairs (from top 20 authors)
    top_similar_pairs = find_most_similar_authors(filtered_similarity_df, top_n=10)
    
    print(f"\n=== Top 10 Most Similar Author Pairs (from top 20 authors) ===")
    for i, (author1, author2, similarity) in enumerate(top_similar_pairs, 1):
        print(f"{i:2d}. {author1:<20} and {author2:<20}: {similarity:.4f}")
    
    # Create network graph visualization for top 20 authors (all connections)
    print(f"\n=== Creating Network Graph (Top 20 Authors, all connections) ===")
    try:
        create_similarity_network_graph(filtered_similarity_df, threshold=similarity_threshold)
    except Exception as e:
        print(f"Could not create network graph: {e}")
    
    # Create traditional heatmap for top 20 authors
    print("\n=== Creating Similarity Heatmap (Top 20 Authors) ===")
    try:
        visualize_similarity_matrix(filtered_similarity_df, output_file='top20_author_similarity_heatmap.png')
    except Exception as e:
        print(f"Could not create heatmap: {e}")
    
    # Summary statistics for top 20 authors
    print(f"\n=== Summary Statistics (Top 20 Authors) ===")
    similarities = []
    for i in range(len(filtered_similarity_df)):
        for j in range(i + 1, len(filtered_similarity_df)):
            sim_value = filtered_similarity_df.iloc[i, j]
            similarities.append(sim_value)
    
    if similarities:
        print(f"Number of author pairs: {len(similarities)}")
        print(f"Average similarity: {np.mean(similarities):.4f}")
        print(f"Median similarity: {np.median(similarities):.4f}")
        print(f"Max similarity: {np.max(similarities):.4f}")
        print(f"Min similarity: {np.min(similarities):.4f}")
        
        # Show all connections since threshold is 0.0
        above_threshold = [s for s in similarities if s >= similarity_threshold]
        print(f"Total connections displayed: {len(above_threshold)}")
    else:
        print("No similarities calculated")

if __name__ == '__main__':
    main()