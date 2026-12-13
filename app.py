
import os
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Lokasi folder proyek
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Memuat model Machine Learning
model_path = os.path.join(BASE_DIR, 'model_voting.pkl')
model = joblib.load(model_path)


@app.route('/', methods=['GET', 'POST'])
def index():
    hasil = None

    if request.method == 'POST':
        try:
            data = [[
                float(request.form['sl']),
                float(request.form['sw']),
                float(request.form['pl']),
                float(request.form['pw']),
            ]]

            hasil = model.predict(data)[0]

        except ValueError:
            hasil = 'Input tidak valid'

    return render_template('index.html', hasil=hasil)


if __name__ == '__main__':
    app.run(debug=False)
