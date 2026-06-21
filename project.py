import os
import ast
import json
import math
import zipfile
import tempfile
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import io
import base64
import traceback
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024




def parse_python_file(filepath):
    """Extract features from a single Python file via AST."""
    result = {
        'filepath': filepath,
        'filename': os.path.basename(filepath),
        'classes': [],
        'functions': [],
        'imports': [],
        'calls': [],
        'docstrings': [],
        'lines': 0,
        'complexity': 0,
    }
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
        result['lines'] = source.count('\n')
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                result['classes'].append(node.name)
                ds = ast.get_docstring(node)
                if ds:
                    result['docstrings'].append(ds)

            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result['functions'].append(node.name)
                ds = ast.get_docstring(node)
                if ds:
                    result['docstrings'].append(ds)
                # count branches for complexity
                for n in ast.walk(node):
                    if isinstance(n, (ast.If, ast.For, ast.While, ast.Try,
                                      ast.ExceptHandler, ast.With)):
                        result['complexity'] += 1

            elif isinstance(node, ast.Import):
                for alias in node.names:
                    result['imports'].append(alias.name.split('.')[0])

            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    result['imports'].append(node.module.split('.')[0])

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    result['calls'].append(node.func.attr)
                elif isinstance(node.func, ast.Name):
                    result['calls'].append(node.func.id)

    except Exception:
        pass
    return result


def scan_directory(path):
    """Recursively scan a directory for Python files."""
    py_files = []
    skip_dirs = {'venv', '.venv', '__pycache__', '.git', 'node_modules',
                 'dist', 'build', '.tox', 'eggs', '.eggs', 'site-packages'}
    skip_files = {'__init__.py', 'setup.py', 'conftest.py'}

    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith('.')]
        for f in files:
            if f.endswith('.py') and f not in skip_files:
                full = os.path.join(root, f)
                py_files.append(full)

    return py_files




def build_feature_matrix(parsed_files):
    """Build TF-IDF + structural feature matrix from parsed files."""
    n = len(parsed_files)
    if n == 0:
        return None, []

    labels = [p['filename'].replace('.py', '') for p in parsed_files]

    # Text corpus: function names + class names + docstrings + imports
    corpus = []
    for p in parsed_files:
        tokens = (
            p['functions'] + p['classes'] +
            p['imports'] + p['calls'][:30] +
            [w for ds in p['docstrings'] for w in ds.split()]
        )
        corpus.append(' '.join(tokens) if tokens else 'unknown')

    # TF-IDF on token corpus
    tfidf = TfidfVectorizer(
        max_features=200,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )
    try:
        tfidf_matrix = tfidf.fit_transform(corpus).toarray()
    except Exception:
        tfidf_matrix = np.zeros((n, 10))

    # Structural features
    struct = np.zeros((n, 5))
    for i, p in enumerate(parsed_files):
        struct[i, 0] = len(p['functions'])
        struct[i, 1] = len(p['classes'])
        struct[i, 2] = len(set(p['imports']))
        struct[i, 3] = p['lines']
        struct[i, 4] = p['complexity']

   
    if tfidf_matrix.shape[1] > 0:
        tfidf_norm = normalize(tfidf_matrix)
    else:
        tfidf_norm = tfidf_matrix

    struct_max = struct.max(axis=0, keepdims=True)
    struct_max[struct_max == 0] = 1
    struct_norm = struct / struct_max

    
    combined = np.hstack([tfidf_norm * 0.7, struct_norm * 0.3])
    return combined, labels


def build_dependency_matrix(parsed_files):
    """Build an adjacency matrix of import/call dependencies."""
    n = len(parsed_files)
    names = [os.path.splitext(p['filename'])[0] for p in parsed_files]
    matrix = np.zeros((n, n))

    for i, src in enumerate(parsed_files):
        for j, tgt in enumerate(parsed_files):
            if i == j:
                continue
            tgt_name = names[j]
            # Direct import
            if tgt_name in src['imports']:
                matrix[i][j] += 2
            # Call-based coupling
            overlap = set(src['calls']) & set(tgt['functions'] + tgt['classes'])
            matrix[i][j] += len(overlap)

    return matrix, names


def compute_coupling_scores(matrix, names):
    """Compute coupling metrics per module."""
    n = len(names)
    rows = []
    for i in range(n):
        afferent = matrix[:, i].sum()   # others depend on me
        efferent = matrix[i, :].sum()   # I depend on others
        total = afferent + efferent
        instability = efferent / total if total > 0 else 0
        rows.append({
            'Module': names[i],
            'Afferent (dependents)': int(afferent),
            'Efferent (dependencies)': int(efferent),
            'Total Coupling': int(total),
            'Instability': round(instability, 3),
        })
    df = pd.DataFrame(rows).sort_values('Total Coupling', ascending=False)
    return df




def run_clustering(feature_matrix, n_clusters=None):
    """Run K-Means + PCA. Auto-select k via elbow if not provided."""
    n = feature_matrix.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int), feature_matrix[:, :2] if feature_matrix.shape[1] >= 2 else np.zeros((n, 2))

    max_k = min(8, n - 1)
    if n_clusters is None or n_clusters < 2:
        # Elbow method
        inertias = []
        ks = list(range(2, max_k + 1))
        for k in ks:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(feature_matrix)
            inertias.append(km.inertia_)
        # Pick elbow
        if len(inertias) >= 3:
            diffs = np.diff(inertias)
            diffs2 = np.diff(diffs)
            n_clusters = ks[int(np.argmax(diffs2)) + 1]
        else:
            n_clusters = ks[0]

    n_clusters = max(2, min(n_clusters, max_k))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(feature_matrix)

    
    n_components = min(2, feature_matrix.shape[1], n)
    pca = PCA(n_components=n_components, random_state=42)
    coords_2d = pca.fit_transform(feature_matrix)
    if coords_2d.shape[1] < 2:
        coords_2d = np.hstack([coords_2d, np.zeros((n, 2 - coords_2d.shape[1]))])

    return labels, coords_2d


def name_clusters(parsed_files, labels):
    """Heuristically name clusters based on content."""
    cluster_names = {}
    keyword_map = {
        'model':   ['model', 'schema', 'entity', 'orm', 'table', 'database', 'db'],
        'view':    ['view', 'template', 'render', 'html', 'page', 'frontend'],
        'controller': ['route', 'controller', 'handler', 'endpoint', 'api', 'request'],
        'util':    ['util', 'helper', 'common', 'base', 'mixin', 'decorator'],
        'service': ['service', 'manager', 'client', 'connector', 'interface'],
        'test':    ['test', 'spec', 'mock', 'fixture', 'assert'],
        'config':  ['config', 'setting', 'env', 'constant', 'setup'],
        'data':    ['data', 'pipeline', 'transform', 'process', 'parse', 'load'],
    }

    unique_labels = sorted(set(labels))
    for lbl in unique_labels:
        idxs = [i for i, l in enumerate(labels) if l == lbl]
        all_tokens = []
        for i in idxs:
            p = parsed_files[i]
            all_tokens += [t.lower() for t in
                           p['functions'] + p['classes'] + p['imports'] +
                           [p['filename'].replace('.py', '').replace('_', ' ')]]

        scores = {name: 0 for name in keyword_map}
        for token in all_tokens:
            for name, kws in keyword_map.items():
                for kw in kws:
                    if kw in token:
                        scores[name] += 1

        best = max(scores, key=scores.get)
        if scores[best] == 0:
            best = f'module_{lbl}'
        else:
            # Add number suffix if already taken
            count = sum(1 for v in cluster_names.values() if v.startswith(best))
            if count > 0:
                best = f'{best}_{count}'

        cluster_names[lbl] = best.replace('_', ' ').title()

    return cluster_names


PALETTE = [
    '#00F5D4', '#FF6B6B', '#4ECDC4', '#FFE66D', '#A78BFA',
    '#F97316', '#22D3EE', '#FB7185', '#84CC16', '#F59E0B',
]

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def plot_cluster_scatter(coords_2d, labels, names, cluster_names):
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('#0D1117')
    ax.set_facecolor('#0D1117')
    ax.grid(color='#21262D', linewidth=0.5, zorder=0)
    ax.tick_params(colors='#8B949E')
    for spine in ax.spines.values():
        spine.set_color('#21262D')

    unique_labels = sorted(set(labels))
    legend_patches = []

    for lbl in unique_labels:
        idxs = [i for i, l in enumerate(labels) if l == lbl]
        color = PALETTE[lbl % len(PALETTE)]
        xs = coords_2d[idxs, 0]
        ys = coords_2d[idxs, 1]
        ax.scatter(xs, ys, c=color, s=180, alpha=0.85,
                   edgecolors='white', linewidths=0.5, zorder=3)

        for i in idxs:
            ax.annotate(
                names[i],
                (coords_2d[i, 0], coords_2d[i, 1]),
                textcoords='offset points', xytext=(8, 4),
                fontsize=7, color='#E6EDF3', alpha=0.9,
                fontfamily='monospace'
            )

        cname = cluster_names.get(lbl, f'Cluster {lbl}')
        legend_patches.append(mpatches.Patch(color=color, label=cname))

    ax.legend(handles=legend_patches, loc='upper left',
              facecolor='#161B22', edgecolor='#30363D',
              labelcolor='#E6EDF3', fontsize=9)
    ax.set_title('Code Architecture — Cluster Map (PCA 2D)',
                 color='#E6EDF3', fontsize=14, pad=15, fontweight='bold')
    ax.set_xlabel('PCA Component 1', color='#8B949E', fontsize=9)
    ax.set_ylabel('PCA Component 2', color='#8B949E', fontsize=9)

    return fig_to_base64(fig), plt.close(fig) or True


def plot_dependency_heatmap(dep_matrix, names):
    if len(names) > 30:
        names = names[:30]
        dep_matrix = dep_matrix[:30, :30]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.5), max(6, len(names) * 0.4)))
    fig.patch.set_facecolor('#0D1117')
    ax.set_facecolor('#0D1117')

    im = ax.imshow(dep_matrix, cmap='YlOrRd', aspect='auto')
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color='#8B949E')
    cbar.outline.set_edgecolor('#30363D')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#8B949E')
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=7,
                       color='#E6EDF3', fontfamily='monospace')
    ax.set_yticklabels(names, fontsize=7, color='#E6EDF3', fontfamily='monospace')
    ax.set_title('Module Dependency Heatmap', color='#E6EDF3',
                 fontsize=13, pad=12, fontweight='bold')

    for spine in ax.spines.values():
        spine.set_color('#21262D')

    return fig_to_base64(fig), plt.close(fig) or True


def plot_network_graph(dep_matrix, names, labels):
    G = nx.DiGraph()
    for name in names:
        G.add_node(name)

    threshold = max(1, dep_matrix.max() * 0.1)
    for i in range(len(names)):
        for j in range(len(names)):
            if dep_matrix[i][j] >= threshold:
                G.add_edge(names[i], names[j], weight=dep_matrix[i][j])

    if G.number_of_edges() == 0:
        # add at least some edges for visual
        for i in range(len(names)):
            for j in range(len(names)):
                if dep_matrix[i][j] > 0:
                    G.add_edge(names[i], names[j], weight=dep_matrix[i][j])

    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor('#0D1117')
    ax.set_facecolor('#0D1117')

    node_colors = [PALETTE[labels[i] % len(PALETTE)] for i in range(len(names))]
    degrees = dict(G.degree())
    node_sizes = [300 + degrees.get(n, 0) * 80 for n in G.nodes()]

    try:
        pos = nx.spring_layout(G, seed=42, k=2.5)
    except Exception:
        pos = nx.circular_layout(G)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color='#E6EDF3',
                            font_family='monospace', ax=ax)
    edges = G.edges()
    if edges:
        nx.draw_networkx_edges(G, pos, edge_color='#30363D',
                               arrows=True, arrowsize=12,
                               width=1, alpha=0.6, ax=ax,
                               connectionstyle='arc3,rad=0.1')

    ax.set_title('Module Dependency Network', color='#E6EDF3',
                 fontsize=13, pad=12, fontweight='bold')
    ax.axis('off')

    return fig_to_base64(fig), plt.close(fig) or True




@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
@app.route('/api/analyze', methods=['POST'])
def analyze():
    print("API HIT HOI HAI 🔥")
    try:
        data = request.get_json()
        if not data:  
            return jsonify({'error': 'Invalid JSON input'}), 400
        path = data.get('path', '').strip()
        n_clusters = int(data.get('n_clusters', 0))

        if not path:
            return jsonify({'error': 'No path provided'}), 400
        if not os.path.isdir(path):
            return jsonify({'error': f'Directory not found: {path}'}), 400

       
        py_files = scan_directory(path)
        if len(py_files) == 0:
            return jsonify({'error': 'No Python files found in this directory.'}), 400

        parsed = [parse_python_file(f) for f in py_files]

        
        feat_matrix, names = build_feature_matrix(parsed)
        dep_matrix, dep_names = build_dependency_matrix(parsed)

        if feat_matrix is None:
            return jsonify({'error': 'Feature extraction failed.'}), 500

        
        labels, coords_2d = run_clustering(feat_matrix, n_clusters)
        cluster_names = name_clusters(parsed, labels)

        
        coupling_df = compute_coupling_scores(dep_matrix, dep_names)
        coupling_records = coupling_df.head(50).to_dict('records')

      
        scatter_b64, _ = plot_cluster_scatter(coords_2d, labels, names, cluster_names)
        heatmap_b64, _ = plot_dependency_heatmap(dep_matrix, dep_names)
        network_b64, _ = plot_network_graph(dep_matrix, dep_names, labels)

      
        n_clusters_found = len(set(labels))
        total_coupling = int(dep_matrix.sum())
        avg_complexity = round(np.mean([p['complexity'] for p in parsed]), 2)
        total_functions = sum(len(p['functions']) for p in parsed)
        total_classes = sum(len(p['classes']) for p in parsed)

        
        file_details = []
        for i, p in enumerate(parsed):
            rel = os.path.relpath(p['filepath'], path)
            file_details.append({
                'file': rel,
                'cluster': cluster_names.get(int(labels[i]), f'Cluster {labels[i]}'),
                'cluster_id': int(labels[i]),
                'functions': len(p['functions']),
                'classes': len(p['classes']),
                'imports': len(set(p['imports'])),
                'lines': p['lines'],
                'complexity': p['complexity'],
            })

        return jsonify({
            'success': True,
            'stats': {
                'total_files': len(py_files),
                'n_clusters': n_clusters_found,
                'total_coupling': total_coupling,
                'avg_complexity': avg_complexity,
                'total_functions': total_functions,
                'total_classes': total_classes,
            },
            'cluster_names': {str(k): v for k, v in cluster_names.items()},
            'plots': {
                'scatter': scatter_b64,
                'heatmap': heatmap_b64,
                'network': network_b64,
            },
            'coupling': coupling_records,
            'files': file_details,
        })

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/export-csv', methods=['POST'])
def export_csv():
    try:
        data = request.get_json()
        path = data.get('path', '').strip()
        if not path or not os.path.isdir(path):
            return jsonify({'error': 'Invalid path'}), 400

        py_files = scan_directory(path)
        parsed = [parse_python_file(f) for f in py_files]
        _, dep_names = build_dependency_matrix(parsed)
        dep_matrix, _ = build_dependency_matrix(parsed)
        coupling_df = compute_coupling_scores(dep_matrix, dep_names)

        buf = io.StringIO()
        coupling_df.to_csv(buf, index=False)
        buf.seek(0)

        return send_file(
            io.BytesIO(buf.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name='coupling_report.csv'
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/upload', methods=['POST'])
def upload_analyze():
    """Handle uploaded .py / .zip files, save to a temp dir, then run full pipeline."""
    tmp_dir = None
    try:
        uploaded = request.files.getlist('files')
        n_clusters = int(request.form.get('n_clusters', 0) or 0)

        if not uploaded:
            return jsonify({'error': 'No files received. Please attach at least one .py or .zip file.'}), 400

       
        tmp_dir = tempfile.mkdtemp(prefix='codelens_upload_')

        for f in uploaded:
            fname = f.filename or 'unnamed.py'

            if fname.endswith('.zip'):
                zip_path = os.path.join(tmp_dir, fname)
                f.save(zip_path)
                try:
                    with zipfile.ZipFile(zip_path, 'r') as zf:
                        for member in zf.namelist():
                            
                            if member.endswith('.py'):
                                skip_parts = {'__pycache__', 'venv', '.venv',
                                              'node_modules', '.git', 'dist', 'build'}
                                parts = set(member.replace('\\', '/').split('/'))
                                if not (parts & skip_parts):
                                    zf.extract(member, tmp_dir)
                except zipfile.BadZipFile:
                    return jsonify({'error': f'"{fname}" is not a valid zip file.'}), 400

            elif fname.endswith('.py'):
                
                safe_name = fname.replace('\\', '/').lstrip('/')
                dest = os.path.join(tmp_dir, safe_name)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                f.save(dest)

            else:
                # Skip unsupported file types silently ..........
                continue

        
        py_files = scan_directory(tmp_dir)
        if len(py_files) == 0:
            return jsonify({'error': 'No Python (.py) files found in the uploaded files.'}), 400

        parsed = [parse_python_file(fp) for fp in py_files]

        feat_matrix, names = build_feature_matrix(parsed)
        dep_matrix, dep_names = build_dependency_matrix(parsed)

        if feat_matrix is None:
            return jsonify({'error': 'Feature extraction failed.'}), 500

        labels, coords_2d = run_clustering(feat_matrix, n_clusters)
        cluster_names = name_clusters(parsed, labels)

        coupling_df = compute_coupling_scores(dep_matrix, dep_names)
        coupling_records = coupling_df.head(50).to_dict('records')

        scatter_b64, _ = plot_cluster_scatter(coords_2d, labels, names, cluster_names)
        heatmap_b64, _ = plot_dependency_heatmap(dep_matrix, dep_names)
        network_b64, _ = plot_network_graph(dep_matrix, dep_names, labels)

        n_clusters_found = len(set(labels))
        total_coupling = int(dep_matrix.sum())
        avg_complexity = round(np.mean([p['complexity'] for p in parsed]), 2)
        total_functions = sum(len(p['functions']) for p in parsed)
        total_classes = sum(len(p['classes']) for p in parsed)

        file_details = []
        for i, p in enumerate(parsed):
            rel = os.path.relpath(p['filepath'], tmp_dir)
            file_details.append({
                'file': rel,
                'cluster': cluster_names.get(int(labels[i]), f'Cluster {labels[i]}'),
                'cluster_id': int(labels[i]),
                'functions': len(p['functions']),
                'classes': len(p['classes']),
                'imports': len(set(p['imports'])),
                'lines': p['lines'],
                'complexity': p['complexity'],
            })

        return jsonify({
            'success': True,
            'stats': {
                'total_files': len(py_files),
                'n_clusters': n_clusters_found,
                'total_coupling': total_coupling,
                'avg_complexity': avg_complexity,
                'total_functions': total_functions,
                'total_classes': total_classes,
            },
            'cluster_names': {str(k): v for k, v in cluster_names.items()},
            'plots': {
                'scatter': scatter_b64,
                'heatmap': heatmap_b64,
                'network': network_b64,
            },
            'coupling': coupling_records,
            'files': file_details,
        })

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

    finally:
        # Always clean up the temp dir
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    app.run(debug=True, port=5000)