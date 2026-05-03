import os
import sys
import warnings

import numpy as np
import pandas as pd
import pickle
import streamlit as st

BASE_DIR = os.path.dirname(__file__)

# Forward compatibility patch for loading a model saved with scikit-learn 1.5.1
# while running under scikit-learn 1.8.0.
try:
    import sklearn
    import sklearn._loss._loss as _skloss
    from sklearn.exceptions import InconsistentVersionWarning

    warnings.filterwarnings('ignore', category=InconsistentVersionWarning)

    if not hasattr(_skloss, '__pyx_unpickle_CyHalfSquaredError'):
        _skloss.__pyx_unpickle_CyHalfSquaredError = (
            lambda __pyx_type, __pyx_checksum, __pyx_state: __pyx_type()
        )
except Exception:
    pass

try:
    pipe = pickle.load(open(os.path.join(BASE_DIR, 'pipe.pkl'), 'rb'))
    df = pickle.load(open(os.path.join(BASE_DIR, 'df.pkl'), 'rb'))
except Exception as error:
    st.title("💻 Laptop Price Predictor")
    st.error("Model load failed due to an incompatible or broken scikit-learn installation.")
    st.write(
        "Please reinstall scikit-learn with a compatible wheel, for example:"
    )
    st.code("python -m pip install --force-reinstall scikit-learn==1.8.0")
    st.write("If the problem persists, recreate `pipe.pkl` using a matching scikit-learn version.")
    st.write("Running Python executable:")
    st.code(sys.executable)
    st.write("Error details:")
    st.code(str(error))
    st.stop()

st.title("💻 Laptop Price Predictor")

company = st.selectbox('Brand', df['Company'].unique())
type_name = st.selectbox('Type', df['TypeName'].unique())
ram = st.selectbox('RAM (in GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])
weight = st.number_input('Weight of the Laptop (kg)', min_value=0.1, value=1.5, step=0.1)

touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])
ips = st.selectbox('IPS', ['No', 'Yes'])

screen_size = st.number_input('Screen Size (inches)', min_value=1.0, value=13.3, step=0.1)

resolution = st.selectbox(
    'Screen Resolution',
    ['1920x1080', '1366x768', '1600x900', '3840x2160',
     '3200x1800', '2880x1800', '2560x1600',
     '2560x1440', '2304x1440']
)

cpu = st.selectbox('CPU', df['Cpu brand'].unique())
hdd = st.selectbox('HDD (in GB)', [0, 128, 256, 512, 1024, 2048])
ssd = st.selectbox('SSD (in GB)', [0, 8, 128, 512, 1024, 2048])
gpu = st.selectbox('GPU', df['Gpu brand'].unique())
os_name = st.selectbox('OS', df['os'].unique())

if st.button('Predict Price'):
    touchscreen_value = 1 if touchscreen == 'Yes' else 0
    ips_value = 1 if ips == 'Yes' else 0

    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2 + Y_res**2) ** 0.5) / screen_size

    query = pd.DataFrame({
        'Company': [company],
        'TypeName': [type_name],
        'Ram': [ram],
        'Weight': [weight],
        'Touchscreen': [touchscreen_value],
        'Ips': [ips_value],
        'ppi': [ppi],
        'Cpu brand': [cpu],
        'HDD': [hdd],
        'SSD': [ssd],
        'Gpu brand': [gpu],
        'os': [os_name],
    })

    try:
        prediction = pipe.predict(query)[0]
        price = int(np.exp(prediction))
        st.success(f"💰 Estimated Price: ₹{price}")
    except Exception as error:
        st.error(f"Prediction failed: {error}")
