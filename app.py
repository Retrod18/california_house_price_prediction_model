import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

# Title

col = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']

st.title('California Housing Price Prediction')

st.image('https://nycdsa-blog-files.s3.us-east-2.amazonaws.com/2021/03/chaitali-majumder/house-price-497112-KhCJQICS.jpg')



st.header('Model of housing prices to predict median house values in California ',divider=True)



st.sidebar.title('Select House Features 🏠')

st.sidebar.image('https://png.pngtree.com/thumb_back/fh260/background/20230804/pngtree-an-upside-graph-showing-prices-and-houses-in-the-market-image_13000262.jpg')


# read_data
temp_df = pd.read_csv('california.csv')

all_values = []

for i in col:
    # The 1st to 99th percentile keeps a few extreme districts from stretching the sliders
    low, high = temp_df[i].quantile([0.01, 0.99])
    all_values.append(st.sidebar.slider(f'Select {i} value', float(low), float(high), float(temp_df[i].median())))


ss = StandardScaler()
ss.fit(temp_df[col])
final_value = ss.transform(pd.DataFrame([all_values], columns=col))


with open('house_price_pred_ridge_model.pkl', 'rb') as f:
    model = pickle.load(f)


# MedHouseVal is recorded in units of $100,000
price = model.predict(final_value)[0] * 100_000
st.write(pd.DataFrame(dict(zip(col, all_values)), index=[1]))

if price > 0:
    st.success(f'Predicted median house value: ${price:,.0f}')
else:
    st.warning('The model has no sensible estimate for this mix of values.')
