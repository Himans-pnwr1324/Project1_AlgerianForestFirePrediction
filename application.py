import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from flask import Flask, request, jsonify, render_template


application = Flask(__name__)
app = application


## import ridgre model and standard scaler pickle
ridge_model = pickle.load(open('models/ridge.pkl','rb'))
standard_scaler= pickle.load(open('models/scaler.pkl','rb'))

@app.route('/')
def index():
    return render_template('index.html')

# w.r.t prediction
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        #Wrap inputs in a DataFrame with column names to prevent the UserWarning
        input_df = pd.DataFrame(
            [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]],
            columns=['Temperature', 'RH', 'Ws', 'Rain', 'FFMC', 'DMC', 'ISI', 'Classes', 'Region']
        )

        new_data_scaled = standard_scaler.transform(input_df)
        result = ridge_model.predict(new_data_scaled)

        prediction = max(0.0, float(result[0]))
        return render_template('home.html', result=round(prediction, 2))
    else:
        return render_template('home.html')

        
if __name__ == "__main__":
    app.run(host = "0.0.0.0")