import os
from flask import Flask, render_template, jsonify, request, Response
from data_loader import list_queries, load_query_geojson, BASE_DIR

app = Flask(__name__)

# Root of the project – images must live inside this tree
LANG2IMG_DIR = os.path.normpath(os.path.join(BASE_DIR, '..'))


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/queries')
def api_queries():
    queries = list_queries()
    return jsonify(queries)


@app.route('/api/data')
def api_data():
    query_id = request.args.get('query_id', '')
    if not query_id:
        return jsonify({'error': 'query_id required'}), 400
    geojson = load_query_geojson(query_id)
    if geojson is None:
        return jsonify({'error': f'No CSV found for query {query_id}'}), 404
    return jsonify(geojson)


@app.route('/image')
def serve_image():
    """Serve a local image file by absolute path (restricted to project root)."""
    path = request.args.get('path', '')
    if not path:
        return '', 400

    abs_path = os.path.normpath(os.path.abspath(path))

    # Security: only serve files inside the lang2img project directory
    if not abs_path.startswith(LANG2IMG_DIR):
        return '', 403

    if not os.path.isfile(abs_path):
        return '', 404

    ext = os.path.splitext(abs_path)[1].lower()
    mime = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'png': 'image/png',
            'webp': 'image/webp'}.get(ext.lstrip('.'), 'image/jpeg')

    with open(abs_path, 'rb') as f:
        data = f.read()
    return Response(data, mimetype=mime)


if __name__ == '__main__':
    print(f'Starting lang2img Map Viewer at http://127.0.0.1:5050')
    app.run(debug=True, port=5050)
