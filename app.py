import os
import joblib
from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Lokasi folder proyek
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Memuat model Machine Learning
model_path = os.path.join(BASE_DIR, 'model_voting.pkl')
model = joblib.load(model_path)


def fix_lr_multi_class(estimator):
    if isinstance(estimator, LogisticRegression) and not hasattr(estimator, 'multi_class'):
        estimator.multi_class = 'auto'
    if hasattr(estimator, 'named_steps'):
        for step in estimator.named_steps.values():
            fix_lr_multi_class(step)
    if hasattr(estimator, 'estimators_'):
        for sub in estimator.estimators_:
            if isinstance(sub, tuple):
                fix_lr_multi_class(sub[1])
            else:
                fix_lr_multi_class(sub)
    if hasattr(estimator, 'estimators'):
        for sub in estimator.estimators:
            if isinstance(sub, tuple):
                fix_lr_multi_class(sub[1])
            else:
                fix_lr_multi_class(sub)


fix_lr_multi_class(model)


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

            fix_lr_multi_class(model)
            hasil = model.predict(data)[0]

        except ValueError:
            hasil = 'Input tidak valid'

    return render_template('index.html', hasil=hasil)


if __name__ == '__main__':
    app.run(debug=False)