import os
import joblib
from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def fix_lr_multi_class(estimator):
    if isinstance(estimator, LogisticRegression) and not hasattr(estimator, 'multi_class'):
        estimator.multi_class = 'auto'
    if hasattr(estimator, 'named_steps'):
        for step in estimator.named_steps.values():
            fix_lr_multi_class(step)
    if hasattr(estimator, 'estimators_'):
        for sub in estimator.estimators_:
            fix_lr_multi_class(sub[1] if isinstance(sub, tuple) else sub)
    if hasattr(estimator, 'estimators'):
        for sub in estimator.estimators:
            fix_lr_multi_class(sub[1] if isinstance(sub, tuple) else sub)


model_iris = joblib.load(os.path.join(BASE_DIR, 'model_voting.pkl'))
fix_lr_multi_class(model_iris)

balance_path = os.path.join(BASE_DIR, 'model_balance_voting.pkl')
model_balance = joblib.load(balance_path) if os.path.exists(balance_path) else None
if model_balance is not None:
    fix_lr_multi_class(model_balance)


@app.route('/', methods=['GET', 'POST'])
def index():
    hasil = None
    model_pilihan = 'iris'

    if request.method == 'POST':
        model_pilihan = request.form.get('model_type', 'iris')

        try:
            if model_pilihan == 'iris':
                data = [[
                    float(request.form['sl']),
                    float(request.form['sw']),
                    float(request.form['pl']),
                    float(request.form['pw']),
                ]]
                fix_lr_multi_class(model_iris)
                hasil = model_iris.predict(data)[0]

            elif model_pilihan == 'balance':
                if model_balance is None:
                    hasil = 'Model Balance Scale belum tersedia'
                else:
                    data = [[
                        float(request.form['lw']),
                        float(request.form['ld']),
                        float(request.form['rw']),
                        float(request.form['rd']),
                    ]]
                    fix_lr_multi_class(model_balance)
                    hasil = model_balance.predict(data)[0]

            else:
                hasil = 'Model tidak dikenali'

        except (ValueError, KeyError):
            hasil = 'Input tidak valid'

    return render_template('index.html', hasil=hasil, model_pilihan=model_pilihan)


if __name__ == '__main__':
    app.run(debug=False)