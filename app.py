from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image
import numpy as np
import io
import base64
import os
from sklearn.cluster import KMeans
from collections import Counter

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def extract_colors(image_data, num_colors=8):
    """Extract dominant colors from image using KMeans clustering."""
    img = Image.open(io.BytesIO(image_data)).convert('RGB')
    img_small = img.resize((150, 150))  # Downsample for speed
    pixels = np.array(img_small).reshape(-1, 3)

    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)

    labels = kmeans.labels_
    label_counts = Counter(labels)
    total = sum(label_counts.values())

    colors = []
    for idx, count in label_counts.most_common():
        color = kmeans.cluster_centers_[idx].astype(int).tolist()
        percentage = round(count / total * 100, 1)
        colors.append({
            'rgb': color,
            'hex': '#{:02x}{:02x}{:02x}'.format(*color),
            'percentage': percentage
        })

    return colors, img.size


def create_color_mask(image_data, target_color, tolerance=40):
    """Create a mask for pixels matching a target color within tolerance."""
    img = Image.open(io.BytesIO(image_data)).convert('RGB')
    pixels = np.array(img)

    target = np.array(target_color)
    diff = np.abs(pixels.astype(int) - target)
    mask = np.all(diff <= tolerance, axis=2)

    return mask


def create_color_layer(image_data, target_color, tolerance=40):
    """Create a layer showing only the target color region (white bg, colored region)."""
    img = Image.open(io.BytesIO(image_data)).convert('RGB')
    pixels = np.array(img)

    target = np.array(target_color)
    diff = np.abs(pixels.astype(int) - target)
    mask = np.all(diff <= tolerance, axis=2)

    # Create output: white bg, black for the color region
    output = np.ones_like(pixels) * 255
    output[mask] = [0, 0, 0]  # Black outline for coloring

    return Image.fromarray(output)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/extract-colors', methods=['POST'])
def api_extract_colors():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    image_data = file.read()

    num_colors = int(request.form.get('num_colors', 8))
    colors, size = extract_colors(image_data, num_colors)

    # Save image temporarily
    img_path = os.path.join(UPLOAD_FOLDER, 'current.png')
    with open(img_path, 'wb') as f:
        f.write(image_data)

    return jsonify({
        'colors': colors,
        'width': size[0],
        'height': size[1]
    })


@app.route('/api/get-layer', methods=['POST'])
def api_get_layer():
    """Get a coloring layer for a specific color."""
    data = request.json
    target_color = data['color']  # [r, g, b]
    tolerance = data.get('tolerance', 40)

    img_path = os.path.join(UPLOAD_FOLDER, 'current.png')
    if not os.path.exists(img_path):
        return jsonify({'error': 'No image loaded'}), 400

    with open(img_path, 'rb') as f:
        image_data = f.read()

    layer = create_color_layer(image_data, target_color, tolerance)

    # Convert to base64
    buffer = io.BytesIO()
    layer.save(buffer, format='PNG')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.getvalue()).decode()

    return jsonify({'layer': f'data:image/png;base64,{img_base64}'})


@app.route('/api/get-original', methods=['GET'])
def api_get_original():
    """Get the original image as base64."""
    img_path = os.path.join(UPLOAD_FOLDER, 'current.png')
    if not os.path.exists(img_path):
        return jsonify({'error': 'No image loaded'}), 400

    with open(img_path, 'rb') as f:
        image_data = f.read()

    img_base64 = base64.b64encode(image_data).decode()
    return jsonify({'image': f'data:image/png;base64,{img_base64}'})


@app.route('/api/save', methods=['POST'])
def api_save():
    """Save the colored result."""
    data = request.json
    img_data = data['image'].split(',')[1]  # Remove data:image/png;base64,
    img_bytes = base64.b64decode(img_data)

    output_path = os.path.join(UPLOAD_FOLDER, 'result.png')
    with open(output_path, 'wb') as f:
        f.write(img_bytes)

    return jsonify({'success': True, 'path': '/static/uploads/result.png'})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
